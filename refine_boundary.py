"""Second-stage native-resolution mask refiner trained on out-of-fold base predictions.

Training: native windows are sampled like the base model's training tiles. For each
window the frozen fold model that did NOT see the image predicts logits, so the refiner
learns the base model's real held-out errors. No logits are stored on disk.

The refiner is a U-Net with an ImageNet ResNet-34 encoder at native resolution. Its input
is RGB plus the base logit and probability; it predicts a correction added to the base
logit. The last layer starts at zero, so the untrained refiner reproduces the base.

Evaluation: the base model (trained on all non-validation images) gives stitched logits
for each validation image; the refiner runs over the image in overlapping windows.
The threshold is chosen on the first half of the validation images, reported on the second.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet34_Weights, resnet34

from data import decode_rle
from native_tiles import NativeTiles, native_examples, pad_tile, tile_starts, tiled_logits
from sam_snap import load_model
from train import THRESHOLDS, image_metrics, save_checkpoint, segmentation_loss
from model import DecodeBlock, RGB_MEAN, RGB_STD, conv_block


class Refiner(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.encoder = resnet34(weights=ResNet34_Weights.DEFAULT if pretrained else None)
        del self.encoder.fc, self.encoder.avgpool
        rgb = self.encoder.conv1
        self.encoder.conv1 = nn.Conv2d(5, 64, 7, stride=2, padding=3, bias=False)
        with torch.no_grad():
            self.encoder.conv1.weight.zero_()
            self.encoder.conv1.weight[:, :3] = rgb.weight
        self.decode4 = DecodeBlock(512, 256, 256)
        self.decode3 = DecodeBlock(256, 128, 128)
        self.decode2 = DecodeBlock(128, 64, 64)
        self.decode1 = DecodeBlock(64, 64, 32)
        self.full = DecodeBlock(32, 5, 16)
        self.delta = nn.Conv2d(16, 1, 1)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)
        self.register_buffer("mean", torch.tensor(RGB_MEAN)[None, :, None, None])
        self.register_buffer("std", torch.tensor(RGB_STD)[None, :, None, None])

    def forward(self, rgb_uint8, base_logits):
        rgb = (rgb_uint8.float() / 255 - self.mean) / self.std
        base = base_logits.float().clamp(-20, 20)
        x = torch.cat((rgb, base / 10, base.sigmoid() * 2 - 1), dim=1)
        e = self.encoder
        level1 = e.relu(e.bn1(e.conv1(x)))
        level2 = e.layer1(e.maxpool(level1))
        level3 = e.layer2(level2)
        level4 = e.layer3(level3)
        bottom = e.layer4(level4)
        d = self.decode4(bottom, level4)
        d = self.decode3(d, level3)
        d = self.decode2(d, level2)
        d = self.decode1(d, level1)
        d = self.full(d, x)
        return base + self.delta(d).float()


class FoldWindows(Dataset):
    """Native training windows tagged with the fold whose model did not see the image."""

    def __init__(self, folds, size):
        self.items = [(example, fold) for fold, examples in enumerate(folds) for example in examples]
        self.tiles = NativeTiles([example for example, _ in self.items], size, True)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        rgb, mask = self.tiles[index]
        return rgb, mask, self.items[index][1]


def refined_logits(refiner, rgb, base, size, overlap, batch_size):
    _, _, height, width = rgb.shape
    canvas = pad_tile(rgb, size, mode="replicate")
    base_canvas = pad_tile(base, size, mode="replicate")
    positions = [(y, x) for y in tile_starts(height, size, overlap)
                 for x in tile_starts(width, size, overlap)]
    taper = torch.hann_window(size, periodic=False, device=rgb.device).clamp_min(0.05)
    weights = taper[:, None] * taper[None, :]
    out = torch.zeros(canvas.shape[-2:], device=rgb.device)
    norm = torch.zeros_like(out)
    for start in range(0, len(positions), batch_size):
        batch = positions[start:start + batch_size]
        pixels = torch.cat([canvas[:, :, y:y + size, x:x + size] for y, x in batch])
        logits = torch.cat([base_canvas[:, :, y:y + size, x:x + size] for y, x in batch])
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            refined = refiner(pixels, logits)[:, 0].float()
        for (y, x), tile in zip(batch, refined):
            out[y:y + size, x:x + size] += tile * weights
            norm[y:y + size, x:x + size] += weights
    return (out[:height, :width] / norm[:height, :width])[None, None]


BASE_CACHE = {}


@torch.inference_mode()
def evaluate(refiner, base_model, base_config, examples, size, overlap, device, limit=0):
    refiner.eval()
    tiles = base_config["native_tiles"]
    rows = []  # per image: counts for base and refined at each threshold
    for path, height, width, annotation in examples[:limit or None]:
        target = torch.from_numpy(decode_rle(annotation, height, width).copy()).to(device)
        coverage = torch.stack((target, torch.ones_like(target)))[None]
        with Image.open(path) as image:
            rgb = torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1)[None].to(device)
        if path not in BASE_CACHE:  # the frozen base gives the same logits every epoch
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = tiled_logits(base_model, rgb, tiles["size"], tiles["overlap"], 3)
            BASE_CACHE[path] = logits.half().cpu()
        base = BASE_CACHE[path].to(device).float()
        refined = refined_logits(refiner, rgb, base, size, overlap, 3)
        per = []
        for logits in (base, refined):
            probabilities = logits[:, 0].sigmoid()
            per.append(torch.stack([image_metrics(probabilities >= t, coverage)[:, 0]
                                    for t in THRESHOLDS]).cpu().numpy())
        small = 0 < target.sum().item() * 100 <= height * width
        rows.append((np.stack(per), small))
    refiner.train()
    metrics = np.stack([r[0] for r in rows])          # images x {base, refined} x thresholds x {iou, recall}
    small = np.array([r[1] for r in rows])
    score = 0.7 * metrics[..., 0] + 0.3 * metrics[..., 1]
    half = len(score) // 2
    report = {"images": len(score), "small": int(small.sum())}
    for k, name in enumerate(("base", "refined")):
        t = int(score[:half, k].mean(0).argmax())
        report[name] = {"threshold": THRESHOLDS[t], "tune": float(score[:half, k, t].mean()),
                        "test": float(score[half:, k, t].mean()),
                        "all": float(score[:, k, t].mean()),
                        "small": float(score[small, k, t].mean()) if small.any() else None}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--folds", type=Path, nargs=2, required=True,
                        help="Fold run dirs with model.pth; their cache split.json lists 'oof'")
    parser.add_argument("--fold-splits", type=Path, nargs=2, required=True)
    parser.add_argument("--val-split", type=Path, required=True, help="Cache dir of the holdout split")
    parser.add_argument("--base", type=Path, required=True, help="Base model for validation")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--overlap", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--eval-limit", type=int, default=0, help="Validation images per epoch (0 = all)")
    parser.add_argument("--seed", type=int, default=4487)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    args.output.mkdir(parents=True, exist_ok=True)
    fold_models = [load_model(run / "model.pth", device)[0] for run in args.folds]
    # Fold f's model was trained without the images listed in its split's "oof".
    oof = [json.loads((split / "split.json").read_text())["oof"] for split in args.fold_splits]
    all_train, _ = native_examples(args.data, args.val_split / "split.json")
    lookup = {path.stem: (path, h, w, a) for path, h, w, a in all_train}
    folds = [[lookup[i] for i in ids] for ids in oof]
    assert not set(oof[0]) & set(oof[1]), "OOF sets must be disjoint"
    base_model, base_config = load_model(args.base, device)
    _, val = native_examples(args.data, args.val_split / "split.json")

    refiner = Refiner().to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(refiner.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda")
    dataset = FoldWindows(folds, args.size)
    history = []
    print(f"refiner: train windows from {len(dataset)} OOF images, val {len(val)}", flush=True)
    for epoch in range(1, args.epochs + 1):
        start = time.monotonic()
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                            pin_memory=True, drop_last=True,
                            generator=torch.Generator().manual_seed(args.seed + epoch))
        running = 0.0
        for step, (rgb, mask, fold) in enumerate(loader, start=1):
            rgb = rgb.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
                base = torch.empty(mask.shape, device=device)
                for f, model in enumerate(fold_models):
                    chosen = fold == f
                    if chosen.any():
                        base[chosen.to(device)] = model(rgb[chosen.to(device)]).float()
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = refiner(rgb, base)
            loss = segmentation_loss(logits, mask)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(refiner.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            running += loss.item()
            if step % 200 == 0 or step == 1:
                print(f"epoch={epoch} step={step}/{len(loader)} loss={loss.item():.5f}", flush=True)
        scheduler.step()
        report = evaluate(refiner, base_model, base_config, val, args.size, args.overlap, device,
                          args.eval_limit)
        row = {"epoch": epoch, "train_loss": running / len(loader),
               "seconds": round(time.monotonic() - start, 1), **report}
        history.append(row)
        save_checkpoint(args.output / f"refiner-e{epoch}.pth",
                        {"model": refiner.state_dict(), "epoch": epoch, "report": report,
                         "size": args.size, "overlap": args.overlap})
        (args.output / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(json.dumps(row), flush=True)
        for old in args.output.glob("refiner-e*.pth"):
            if old.name != f"refiner-e{epoch}.pth":
                old.unlink()
    print("Finished refiner", flush=True)


if __name__ == "__main__":
    main()
