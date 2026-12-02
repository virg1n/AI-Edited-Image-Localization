"""Train on native-pixel crops and reconstruct full-resolution validation masks."""

import hashlib
import json

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

from data import decode_rle, read_csv


def native_examples(root, split_path):
    split = json.loads(split_path.read_text(encoding="utf-8"))
    labels = root / "train.csv"
    if hashlib.sha256(labels.read_bytes()).hexdigest() != split["csv_sha256"]:
        raise ValueError("Native labels do not match the saved split")
    rows = {row["ID"]: row for row in read_csv(labels)}
    images = {path.stem: path for path in (root / "train" / "images").iterdir()
              if path.suffix.lower() == ".webp"}
    return tuple([
        (images[image_id], int(rows[image_id]["height"]), int(rows[image_id]["width"]),
         rows[image_id]["annotation"])
        for image_id in split[key]
    ] for key in ("train", "val"))


def pad_tile(tile, size, mode="constant"):
    return F.pad(tile, (0, max(0, size - tile.shape[-1]), 0, max(0, size - tile.shape[-2])),
                 mode=mode)


def scene_thumbnail(image, size):
    """Whole image resized to a square thumbnail, uint8 CHW."""
    thumbnail = image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    return torch.from_numpy(np.array(thumbnail)).permute(2, 0, 1)


def tile_box(x, y, size, height, width, scene_size):
    """Tile extent (x0, y0, x1, y1) in thumbnail pixels; padded tiles may extend past it."""
    sx, sy = scene_size / width, scene_size / height
    return torch.tensor((x * sx, y * sy, (x + size) * sx, (y + size) * sy), dtype=torch.float32)


def open_image(path):
    """A PIL image. path may also be ("synth", original.jpg, edited.webp, paste RLE): a synthetic Step1X example
    composed on the fly (edited pixels inside the paste mask, original JPEG pixels outside), so no extra disk."""
    if not isinstance(path, tuple):
        return Image.open(path)
    _, original_path, edited_path, paste = path
    original = Image.open(original_path).convert("RGB")
    width, height = original.size
    edited = Image.open(edited_path).convert("RGB")
    if edited.size != (width, height):
        edited = edited.resize((width, height), Image.LANCZOS)
    inside = decode_rle(paste, height, width).astype(bool)
    return Image.fromarray(np.where(inside[..., None], np.asarray(edited), np.asarray(original)))


class NativeTiles(Dataset):
    def __init__(self, examples, size, training, scene_size=0, jpeg_dir=None, vae_dir=None):
        self.jpeg_dir = jpeg_dir
        self.vae_dir = vae_dir
        self.examples = examples
        self.size = size
        self.training = training
        self.scene_size = scene_size

    def __len__(self):
        return len(self.examples)

    def _jpeg(self, path, y0, y1, x0, x1):
        from jpeg_maps import load, pixel_maps
        cached = load(self.jpeg_dir, path.stem)
        if cached is None:
            raise FileNotFoundError(f"No current JPEG maps for {path.stem} in {self.jpeg_dir}")
        blocks, oy, ox = cached
        return torch.from_numpy(pixel_maps(blocks, oy, ox, y0, y1, x0, x1))

    def _vae(self, path, height, width, y0, y1, x0, x1):
        from native_vae import load_map, map_pixels
        image = load_map(self.vae_dir, path.stem, height, width)
        return torch.from_numpy(map_pixels(image, y0, y1, x0, x1))[None]

    def __getitem__(self, index):
        path, height, width, annotation = self.examples[index]
        dense = not isinstance(annotation, str)  # pseudo mask PNG with 0 / 1 / 255 (ignore)
        if dense:
            with Image.open(annotation) as label:
                mask = np.array(label)
            if mask.shape != (height, width):
                raise ValueError(f"Pseudo mask {annotation} has shape {mask.shape}")
        else:
            mask = decode_rle(annotation, height, width)
        scene = None
        with open_image(path) as image:
            if image.size != (width, height):
                raise ValueError(f"Unexpected image dimensions in {path}")
            if self.scene_size:
                scene = scene_thumbnail(image, self.scene_size)
            if not self.training:
                rgb = torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1)
                if self.jpeg_dir is not None:
                    rgb = torch.cat((rgb, self._jpeg(path, 0, height, 0, width)))
                if self.vae_dir is not None:
                    rgb = torch.cat((rgb, self._vae(path, height, width, 0, height, 0, width)))
                target = torch.from_numpy(mask.copy())
                sample = (rgb, target[None], torch.stack((target, torch.ones_like(target))))
                return sample + (scene,) if scene is not None else sample

            max_y, max_x = max(0, height - self.size), max(0, width - self.size)
            y = torch.randint(max_y + 1, ()).item()
            x = torch.randint(max_x + 1, ()).item()
            if dense and torch.rand(()).item() < 0.65:
                positives = np.flatnonzero(mask.ravel() == 1)
                if len(positives):
                    py, px = divmod(int(positives[torch.randint(len(positives), ()).item()]), width)
                    y = min(max_y, max(0, py - torch.randint(self.size, ()).item()))
                    x = min(max_x, max(0, px - torch.randint(self.size, ()).item()))
            elif not dense and annotation and torch.rand(()).item() < 0.65:
                # Pick a labeled pixel without materializing the foreground coordinates.
                runs = np.fromstring(annotation, sep=" ", dtype=np.int64).reshape(-1, 2)
                ends = runs[:, 1].cumsum()
                pick = torch.randint(int(ends[-1]), ()).item()
                run = np.searchsorted(ends, pick, side="right")
                offset = pick - (ends[run - 1] if run else 0)
                px, py = divmod(int(runs[run, 0] - 1 + offset), height)
                y = min(max_y, max(0, py - torch.randint(self.size, ()).item()))
                x = min(max_x, max(0, px - torch.randint(self.size, ()).item()))
            bottom, right = min(y + self.size, height), min(x + self.size, width)
            rgb = torch.from_numpy(np.array(image.crop((x, y, right, bottom)).convert("RGB")))
            rgb = rgb.permute(2, 0, 1)
            if self.jpeg_dir is not None:
                rgb = torch.cat((rgb, self._jpeg(path, y, bottom, x, right)))
            if self.vae_dir is not None:
                rgb = torch.cat((rgb, self._vae(path, height, width, y, bottom, x, right)))
            rgb = pad_tile(rgb, self.size, mode="replicate")
        target = pad_tile(torch.from_numpy(mask[y:bottom, x:right].copy())[None], self.size)
        flip = torch.rand(()).item() < 0.5
        if flip:
            rgb, target = rgb.flip(-1), target.flip(-1)
        if scene is None:
            return rgb, target
        box = tile_box(x, y, self.size, height, width, self.scene_size)
        if flip:
            # Mirror the whole frame, so the tile's right edge becomes its left edge.
            scene = scene.flip(-1)
            box = torch.stack((self.scene_size - box[2], box[1], self.scene_size - box[0], box[3]))
        return rgb, target, scene, box


def tile_starts(length, size, overlap):
    last = max(0, length - size)
    return sorted(set(range(0, last, size - overlap)) | {last})


def tiled_logits(model, images, size, overlap, batch_size, scene=None):
    """Stitch tile logits for one image. With `scene`, the model also gets scene context."""
    _, _, height, width = images.shape
    canvas = pad_tile(images, size, mode="replicate")
    positions = [(y, x) for y in tile_starts(height, size, overlap)
                 for x in tile_starts(width, size, overlap)]
    taper = torch.hann_window(size, periodic=False, device=images.device).clamp_min(0.05)
    weights = taper[:, None] * taper[None, :]
    logits = images.new_zeros(canvas.shape[-2:], dtype=torch.float32)
    normalizer = torch.zeros_like(logits)
    scene_features = None if scene is None else model.encode_context(scene)
    for start in range(0, len(positions), batch_size):
        batch = positions[start:start + batch_size]
        pixels = torch.cat([canvas[:, :, y:y + size, x:x + size] for y, x in batch])
        if scene_features is None:
            outputs = model(pixels)
        else:
            boxes = torch.stack([tile_box(x, y, size, height, width, scene.shape[-1])
                                 for y, x in batch]).to(images.device)
            outputs = model(pixels, boxes=boxes,
                            scene_features=scene_features.expand(len(batch), -1, -1, -1))
        for (y, x), tile in zip(batch, outputs[:, 0].float()):
            logits[y:y + size, x:x + size] += tile * weights
            normalizer[y:y + size, x:x + size] += weights
    return (logits[:height, :width] / normalizer[:height, :width])[None, None]
