"""Train a native-resolution residual mask corrector against a frozen SegFormer."""
import argparse
import json
import os
import time
from pathlib import Path
from tempfile import mkstemp

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch import distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from data import decode_rle
from diffusion_maps import split_hash
from model import BinarySegFormer
from native_tiles import native_examples, tiled_logits
from train import save_checkpoint


THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8)


def conv(source, target, stride=1):
    return nn.Sequential(nn.Conv2d(source, target, 3, stride, 1),
                         nn.GroupNorm(4, target), nn.SiLU())


class MaskCorrector(nn.Module):
    def __init__(self):
        super().__init__()
        self.scene = nn.Sequential(conv(4, 16, 2), conv(16, 24, 2),
                                   nn.AdaptiveAvgPool2d(1))
        self.stem = conv(4, 16)
        self.down = conv(16, 32, 2)
        self.bottom = nn.Sequential(conv(32, 48, 2), conv(48, 48))
        self.context = nn.Conv2d(24, 48, 1)
        self.up = conv(80, 32)
        self.detail = conv(48, 16)
        self.delta = nn.Conv2d(16, 1, 1)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)

    def forward(self, pixels, scene):
        fine = self.stem(pixels)
        middle = self.down(fine)
        coarse = self.bottom(middle) + self.context(self.scene(scene))
        up = self.up(torch.cat((middle, F.interpolate(
            coarse, size=middle.shape[-2:], mode="bilinear", align_corners=False)), dim=1))
        edge = self.detail(torch.cat((fine, F.interpolate(
            up, size=fine.shape[-2:], mode="bilinear", align_corners=False)), dim=1))
        return pixels[:, 3:4].float() * 8 + self.delta(edge).float()


def read_image(example):
    path, height, width, _ = example
    with Image.open(path) as image:
        if image.size != (width, height):
            raise ValueError(f"Image size differs from CSV: {path}")
        return np.array(image.convert("RGB"))


def pack_pixels(rgb, logits):
    return torch.cat((rgb.float().div(255), logits.float().div(8)), dim=0)


def crop_centers(mask, logits, threshold):
    # Inspect full-resolution errors, one stratum at a time.
    foreground = logits >= np.log(threshold / (1 - threshold))
    pools = (mask & ~foreground, ~mask & foreground, mask & foreground)
    centers = []
    for pool in pools:
        indices = np.flatnonzero(pool)
        if len(indices):
            centers.append(divmod(int(np.random.choice(indices)), mask.shape[1]))
    return centers


class CorrectionData(Dataset):
    def __init__(self, examples, cache, crop, threshold, training):
        self.examples = examples
        self.cache = cache
        self.crop = crop
        self.threshold = threshold
        self.training = training

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        example = self.examples[index]
        path, height, width, annotation = example
        rgb = read_image(example)
        mask = decode_rle(annotation, height, width).astype(bool)
        # The context image encodes the complete scene even when a local crop
        # contains only a patch of background.
        with np.load(self.cache / f"{path.stem}.npz") as cached:
            logits, scene = cached["logits"], cached["scene"]
        scene = torch.from_numpy(scene)
        if not self.training:
            return torch.from_numpy(rgb).permute(2, 0, 1), torch.from_numpy(logits)[None], torch.from_numpy(mask), scene

        centers = crop_centers(mask, logits, self.threshold)
        while len(centers) < 4:
            centers.append((np.random.randint(height), np.random.randint(width)))
        crops, targets, valid = [], [], []
        size = self.crop
        for cy, cx in centers:
            y = min(max(0, cy - np.random.randint(size // 4, 3 * size // 4)), max(0, height - size))
            x = min(max(0, cx - np.random.randint(size // 4, 3 * size // 4)), max(0, width - size))
            region = np.s_[y:y + size, x:x + size]
            image = torch.from_numpy(rgb[region]).permute(2, 0, 1)
            local = pack_pixels(image, torch.from_numpy(logits[region])[None])
            target = torch.from_numpy(mask[region])[None]
            pad = (0, size - local.shape[-1], 0, size - local.shape[-2])
            crops.append(F.pad(local, pad, mode="replicate"))
            targets.append(F.pad(target, pad))
            valid.append(F.pad(torch.ones_like(target), pad))
        return torch.stack(crops), scene.expand(4, -1, -1, -1), torch.stack(targets), torch.stack(valid)


@torch.inference_mode()
def cache_predictions(base, examples, cache, rank, world, device, tiles, *, compress=False):
    save_array = np.savez_compressed if compress else np.savez
    for index, example in enumerate(examples[rank::world], 1):
        path = cache / f"{example[0].stem}.npz"
        if path.exists():
            continue
        rgb = torch.from_numpy(read_image(example)).permute(2, 0, 1).to(device)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = tiled_logits(base, rgb[None], tiles["size"], tiles["overlap"], 4)[0]
        logits = logits.half()
        scene = F.adaptive_avg_pool2d(pack_pixels(rgb, logits), (96, 96)).half()
        fd, temp_name = mkstemp(dir=cache, prefix=f".{path.stem}-", suffix=".tmp")
        temp = Path(temp_name)
        try:
            with os.fdopen(fd, "wb") as file:
                save_array(file, logits=logits[0].cpu().numpy(), scene=scene.cpu().numpy())
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
        if index % 50 == 0:
            print(f"cache rank={rank} images={index}", flush=True)


def correction_loss(prediction, target, valid):
    target = target.float()
    bce = F.binary_cross_entropy_with_logits(prediction, target, reduction="none")
    pixels = (bce * valid).sum(dim=(1, 2, 3)) / valid.sum(dim=(1, 2, 3))
    probs = prediction.sigmoid() * valid
    tp = (probs * target).sum(dim=(1, 2, 3))
    size = probs.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    return (pixels + 1 - (2 * tp + 1) / (size + 1)).mean()


@torch.inference_mode()
def evaluate(model, loader, device, crop, thresholds):
    # Each row stores sums of imagewise IoU, recall, small-mask score and counts.
    sums = torch.zeros(len(thresholds), 5, dtype=torch.float64, device=device)
    for rgb, logits, target, scene in loader:
        logits, target = logits.to(device).float(), target.to(device)
        if model is not None:
            scene = scene.to(device)
            pixels = pack_pixels(rgb[0].to(device), logits[0])[None]

            def correct(tiles):
                return model(tiles, scene.expand(tiles.shape[0], -1, -1, -1))

            with torch.autocast("cuda", dtype=torch.float16):
                logits = tiled_logits(correct, pixels, crop, crop // 4, 4)
        probability = logits.reshape_as(target).sigmoid()
        area = target.count_nonzero()
        small = (area > 0) & (area <= 0.01 * target.numel())
        for i, threshold in enumerate(thresholds):
            predicted = probability >= threshold
            tp = (predicted & target).count_nonzero()
            union = predicted.count_nonzero() + area - tp
            iou = torch.where(union > 0, tp / union.clamp_min(1), 1.)
            recall = torch.where(area > 0, tp / area.clamp_min(1), (union == 0).float())
            sums[i] += torch.stack((iou, recall, small * (.7 * iou + .3 * recall),
                                    small.float(), torch.ones_like(iou)))
    cpu = sums.cpu()
    dist.all_reduce(cpu)
    return [
        dict(threshold=t, miou=iou / n, mrecall=recall / n,
             score=(.7 * iou + .3 * recall) / n,
             small_score=small_total / small_n if small_n else None,
             small_count=int(small_n), count=int(n))
        for t, (iou, recall, small_total, small_n, n) in zip(thresholds, cpu.tolist())
    ]


def run(args, rank, world, device):
    torch.set_num_threads(2)
    torch.manual_seed(args.seed + rank)
    args.output.mkdir(parents=True, exist_ok=True)
    cache = args.output / "logits"
    cache.mkdir(exist_ok=True)
    state = torch.load(args.base, map_location="cpu", weights_only=True)
    config = state["config"]
    if (config["variant"] != "segformer-ma" or not config.get("native_tiles")
            or config.get("forensic", False)
            or config["split_sha256"] != split_hash(args.split.parent)):
        raise ValueError("Use a native SegFormer + Ma checkpoint and its original split")
    tiles = config["native_tiles"]
    _, examples = native_examples(args.data, args.split)
    order = np.random.default_rng(args.seed).permutation(len(examples))
    train_ids, calibration_ids, test_ids = np.split(order, [len(order) * 64 // 100, len(order) * 80 // 100])
    groups = [[examples[i] for i in ids] for ids in (train_ids, calibration_ids, test_ids)]
    base_stat = args.base.stat()
    metadata = {
        "base": str(args.base.resolve()), "base_bytes": base_stat.st_size,
        "base_mtime_ns": base_stat.st_mtime_ns, "base_epoch": state["epoch"],
        "base_tiles": tiles, "crop": args.crop, "seed": args.seed,
        "base_split_hash": config["split_sha256"],
        **{name: [example[0].stem for example in group]
           for name, group in zip(("train", "calibration", "test"), groups)},
    }
    if rank == 0:
        manifest = args.output / "split.json"
        if manifest.exists() and json.loads(manifest.read_text()) != metadata:
            raise ValueError("Output directory already contains an incompatible prediction cache")
        if (args.output / "corrector.pth").exists():
            raise ValueError("Use a fresh output directory for a new training run")
        manifest.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    dist.barrier()
    base = BinarySegFormer(0, config=state["architecture"], use_ma=True)
    base.load_state_dict(state["model"])
    base.to(device, memory_format=torch.channels_last).eval()
    del state
    print(f"rank={rank} base={args.base} device={torch.cuda.get_device_name(device)}", flush=True)
    cache_predictions(base, examples, cache, rank, world, device, tiles)
    del base
    dist.barrier()

    def validation(group):
        return DataLoader(CorrectionData(group[rank::world], cache, args.crop, .5, False),
                          batch_size=1, num_workers=1, pin_memory=True)

    calibration, test = map(validation, groups[1:])
    baseline = max(evaluate(None, calibration, device, args.crop, THRESHOLDS), key=lambda m: m["score"])
    if rank == 0:
        print(json.dumps({"baseline_calibration": baseline}), flush=True)
    dataset = CorrectionData(groups[0], cache, args.crop, baseline["threshold"], True)
    sampler = DistributedSampler(dataset, seed=args.seed)
    loader = DataLoader(dataset, batch_size=2, sampler=sampler, num_workers=3,
                        persistent_workers=True, pin_memory=True)
    model = MaskCorrector().to(device)
    training_model = DistributedDataParallel(model, device_ids=[device.index])
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    scaler = torch.amp.GradScaler("cuda")
    best = -1
    history = []
    for epoch in range(1, args.epochs + 1):
        start = time.monotonic()
        sampler.set_epoch(epoch)
        model.train()
        losses = torch.zeros((), device=device)
        for pixels, scene, target, valid in loader:
            inputs = [tensor.flatten(0, 1).to(device, non_blocking=True)
                      for tensor in (pixels, scene, target, valid)]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                prediction = training_model(inputs[0], inputs[1])
            loss = correction_loss(prediction, inputs[2], inputs[3])
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses += loss.detach()
        mean_loss = losses.cpu() / len(loader)
        dist.all_reduce(mean_loss)
        result = max(evaluate(model.eval(), calibration, device, args.crop, THRESHOLDS),
                     key=lambda m: m["score"])
        row = dict(epoch=epoch, loss=mean_loss.item() / world,
                   seconds=round(time.monotonic() - start, 2), **result)
        history.append(row)
        if rank == 0:
            print(json.dumps(row), flush=True)
            if result["score"] > best:
                save_checkpoint(args.output / "corrector.pth",
                                dict(model=model.state_dict(), metadata=metadata, metrics=row))
        best = max(best, result["score"])

    dist.barrier()
    chosen = torch.load(args.output / "corrector.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(chosen["model"])
    before, = evaluate(None, test, device, args.crop, [baseline["threshold"]])
    after, = evaluate(model.eval(), test, device, args.crop, [chosen["metrics"]["threshold"]])
    report = dict(baseline=before, corrected=after, delta=after["score"] - before["score"],
                  selected_epoch=chosen["metrics"]["epoch"], history=history)
    if rank == 0:
        (args.output / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps({key: value for key, value in report.items() if key != "history"}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("base", "data", "split", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--crop", type=int, default=512)
    parser.add_argument("--seed", type=int, default=4523)
    args = parser.parse_args()
    if args.crop < 32 or args.crop % 4 or args.epochs < 1 or args.split.name != "split.json":
        parser.error("Use a crop >=32 divisible by four, positive epochs and the original split.json")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("gloo")
    try:
        run(args, dist.get_rank(), dist.get_world_size(), torch.device("cuda", local_rank))
    finally:
        dist.destroy_process_group()

