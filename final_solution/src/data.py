"""Prepare the CS4487 WebP/RLE package and load a fixed validation split."""

import argparse
import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def read_csv(path):
    # Some of the official RLE annotations exceed the csv module's default.
    csv.field_size_limit(32 * 1024 * 1024)
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def decode_rle(annotation, height, width):
    values = np.fromstring(annotation, dtype=np.int64, sep=" ")
    if values.size % 2:
        raise ValueError("RLE must consist of start/length pairs")
    starts = values[::2] - 1
    lengths = values[1::2]
    ends = starts + lengths
    if np.any(starts < 0) or np.any(lengths <= 0) or np.any(ends > height * width):
        raise ValueError("RLE run is outside the image")
    if np.any(starts[1:] < ends[:-1]):
        raise ValueError("RLE runs overlap or are out of order")
    transitions = np.zeros(height * width + 1, dtype=np.int8)
    np.add.at(transitions, starts, 1)
    np.add.at(transitions, ends, -1)
    flat = np.cumsum(transitions[:-1], dtype=np.uint8)
    return flat.reshape((height, width), order="F")


def encode_rle(mask):
    flat = np.asarray(mask, dtype=np.int8).ravel(order="F")
    changes = np.flatnonzero(np.diff(flat, prepend=0, append=0))
    changes[1::2] -= changes[::2]
    changes[::2] += 1
    return " ".join(map(str, changes))


def read_rgb(path, size, expected_size=None):
    with Image.open(path) as image:
        if expected_size is not None and image.size != expected_size:
            raise ValueError(f"{path}: image size {image.size} differs from {expected_size}")
        resized = image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
        return np.asarray(resized, dtype=np.uint8)


@lru_cache(maxsize=64)
def nearest_groups(size, length):
    """Group native pixels by the input pixel used by Pillow nearest resize."""
    line = Image.fromarray(np.arange(size, dtype=np.int32)[None, :])
    indices = np.asarray(line.resize((length, 1), Image.Resampling.NEAREST))[0]
    bins, starts, counts = np.unique(indices, return_index=True, return_counts=True)
    return bins, starts, counts.astype(np.uint32)


def native_coverage(mask, size):
    """Each input pixel stores native foreground count and total pixel count."""
    height, width = mask.shape
    ys, y_starts, y_counts = nearest_groups(size, height)
    xs, x_starts, x_counts = nearest_groups(size, width)
    horizontal = np.add.reduceat(mask, x_starts, axis=1, dtype=np.uint32)
    foreground = np.add.reduceat(horizontal, y_starts, axis=0, dtype=np.uint32)
    result = np.zeros((2, size, size), dtype=np.uint32)
    result[0][np.ix_(ys, xs)] = foreground
    result[1][np.ix_(ys, xs)] = y_counts[:, None] * x_counts[None, :]
    return result


def prepare_cache(root, destination, size, seed, expected_count, val_count, workers):
    labels = root / "train.csv"
    rows = sorted(read_csv(labels), key=lambda row: row["ID"])
    ids = [row["ID"] for row in rows]
    if len(rows) != expected_count or len(set(ids)) != expected_count:
        raise ValueError(f"Expected {expected_count} unique IDs in {labels}")
    if not 0 < val_count < len(rows):
        raise ValueError("Validation count must be between zero and dataset size")
    permutation = np.random.default_rng(seed).permutation(len(rows))
    train_indices = np.sort(permutation[val_count:]).tolist()
    val_indices = np.sort(permutation[:val_count]).tolist()
    metadata = {
        "version": 1,
        "csv_sha256": hashlib.sha256(labels.read_bytes()).hexdigest(),
        "size": size,
        "seed": seed,
        "train": [ids[index] for index in train_indices],
        "val": [ids[index] for index in val_indices],
    }
    if destination.exists():
        existing = json.loads((destination / "split.json").read_text(encoding="utf-8"))
        if existing != metadata:
            raise ValueError(f"{destination} contains a cache for different settings")
        print(f"Using existing cache {destination}", flush=True)
        return

    files = {
        file.stem: file for file in (root / "train" / "images").iterdir()
        if file.suffix.lower() == ".webp"
    }
    if set(files) != set(ids):
        raise ValueError(f"WebP files and CSV IDs differ in {root}")
    validation = set(val_indices)

    def load_example(index):
        row = rows[index]
        height, width = int(row["height"]), int(row["width"])
        image = read_rgb(files[row["ID"]], size, (width, height))
        mask = decode_rle(row["annotation"], height, width)
        coverage = native_coverage(mask, size) if index in validation else None
        resized = Image.fromarray(mask).resize((size, size), Image.Resampling.NEAREST)
        return image, np.asarray(resized), coverage

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".prepare-", dir=destination.parent) as staging:
        cache = Path(staging) / "cache"
        cache.mkdir()
        images = np.lib.format.open_memmap(
            cache / "images.npy", mode="w+", dtype=np.uint8, shape=(len(rows), size, size, 3)
        )
        masks = np.lib.format.open_memmap(
            cache / "masks.npy", mode="w+", dtype=np.uint8, shape=(len(rows), size, size)
        )
        coverage = np.lib.format.open_memmap(
            cache / "val_coverage.npy", mode="w+", dtype=np.uint32,
            shape=(val_count, 2, size, size),
        )
        val_position = 0
        ordered = train_indices + val_indices
        with ThreadPoolExecutor(max_workers=workers) as executor:
            # Bound the pending buffers while decoding multi-megapixel files.
            for start in range(0, len(ordered), 64):
                results = executor.map(load_example, ordered[start:start + 64])
                for position, (image, mask, native) in enumerate(results, start):
                    images[position], masks[position] = image, mask
                    if native is not None:
                        coverage[val_position] = native
                        val_position += 1
                if position % 256 == 255 or position + 1 == len(ordered):
                    print(f"Prepared {position + 1}/{len(ordered)} images", flush=True)
        for array in (images, masks, coverage):
            array.flush()
        del array, images, masks, coverage
        (cache / "split.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        cache.rename(destination)


class CachedDataset(Dataset):
    def __init__(self, cache, training, feature_path=None, feature_channels=0):
        self.cache = cache
        self.training = training
        self.feature_path = feature_path
        self.feature_channels = feature_channels
        metadata = json.loads((cache / "split.json").read_text(encoding="utf-8"))
        self.size = metadata["size"]
        self.length = len(metadata["train" if training else "val"])
        self.offset = 0 if training else len(metadata["train"])
        self.images = self.masks = self.coverage = self.features = None

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        if self.images is None:
            self.images = np.load(self.cache / "images.npy", mmap_mode="r")
            self.masks = np.load(self.cache / "masks.npy", mmap_mode="r")
            if not self.training:
                self.coverage = np.load(self.cache / "val_coverage.npy", mmap_mode="r")
            if self.feature_path is not None:
                self.features = np.load(self.feature_path, mmap_mode="r")
        position = self.offset + index
        image = torch.from_numpy(self.images[position].copy()).permute(2, 0, 1)
        mask = torch.from_numpy(self.masks[position].copy())[None]
        if self.features is not None:
            # Carry RGB and maps together through the existing spatial augmentation.
            maps = torch.from_numpy(self.features[position, :self.feature_channels].copy()).float()
            maps = torch.nn.functional.interpolate(
                maps[None], size=(self.size, self.size), mode="bilinear", align_corners=False
            )[0]
            image = torch.cat((image.float().div_(255), maps), dim=0)
        if self.training:
            if torch.rand(()).item() < 0.5:
                image, mask = image.flip(-1), mask.flip(-1)
            return image, mask
        return image, mask, torch.from_numpy(self.coverage[index].astype(np.int32))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=4487)
    parser.add_argument("--expected-count", type=int, default=5000)
    parser.add_argument("--val-count", type=int, default=500)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    prepare_cache(args.data, args.cache, args.size, args.seed, args.expected_count,
                  args.val_count, args.workers)
