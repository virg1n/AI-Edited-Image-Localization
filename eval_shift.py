"""Tile-origin TTA and metric-aware thresholding on the validation split.

For each val image the model gives stitched probabilities from the normal tile grid and from
grids whose origin is shifted by half a tile stride. Variants (single grid, 2 grids, 4 grids)
are scored over a fine threshold sweep, plus a small-mask rule: when the predicted area is
under 1% of the image, use a lower threshold. Choices are tuned on the first half of the
validation images and reported on the second half.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from data import decode_rle
from native_tiles import native_examples, tiled_logits
from sam_snap import load_model

THRESHOLDS = np.round(np.arange(0.10, 0.551, 0.025), 3)
SMALL_DROPS = (0.0, 0.05, 0.10, 0.15)


def shifted_probabilities(model, rgb, size, overlap, dy, dx):
    padded = F.pad(rgb.float(), (dx, 0, dy, 0), mode="replicate").to(rgb.dtype)
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        logits = tiled_logits(model, padded, size, overlap, 3)
    return logits[0, 0, dy:, dx:].float().sigmoid()


def counts(probabilities, target, thresholds):
    """(thresholds, 3): predicted, true positive, actual."""
    rows = []
    actual = target.sum()
    for t in thresholds:
        pred = probabilities >= t
        rows.append(torch.stack((pred.sum(), (pred & target).sum(), actual)))
    return torch.stack(rows).cpu().numpy().astype(np.int64)


def score(c):
    pred, tp, actual = c[..., 0], c[..., 1], c[..., 2]
    union = pred + actual - tp
    iou = np.where(union > 0, tp / np.maximum(union, 1), 1.0)
    recall = np.where(actual > 0, tp / np.maximum(actual, 1), pred == 0)
    return 0.7 * iou + 0.3 * recall


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cuda")
    model, config = load_model(args.checkpoint, device)
    size, overlap = config["native_tiles"]["size"], config["native_tiles"]["overlap"]
    half = (size - overlap) // 2
    shifts = [(0, 0), (half, half), (half, 0), (0, half)]
    variants = {"grid1": [0], "grid2": [0, 1], "grid4": [0, 1, 2, 3]}
    _, examples = native_examples(args.data, args.split / "split.json")
    stats = {name: [] for name in variants}  # per image: (thresholds, 3)
    areas = {name: [] for name in variants}  # predicted area fraction at 0.3
    for index, (path, height, width, annotation) in enumerate(examples, start=1):
        target = torch.from_numpy(decode_rle(annotation, height, width).copy()).to(device).bool()
        with Image.open(path) as image:
            rgb = torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1)[None].to(device)
        probs = [shifted_probabilities(model, rgb, size, overlap, dy, dx) for dy, dx in shifts]
        for name, members in variants.items():
            p = torch.stack([probs[m] for m in members]).mean(0)
            stats[name].append(counts(p, target, THRESHOLDS))
            areas[name].append(float((p >= 0.3).float().mean()))
        if index % 50 == 0:
            print(f"{index}/{len(examples)}", flush=True)

    n = len(examples)
    tune, test = slice(0, n // 2), slice(n // 2, n)
    report = {}
    for name in variants:
        s = score(np.stack(stats[name]))  # images x thresholds
        t = int(s[tune].mean(0).argmax())
        best = {"threshold": float(THRESHOLDS[t]), "tune": float(s[tune, t].mean()),
                "test": float(s[test, t].mean()), "all": float(s[:, t].mean()),
                "at_0.3_test": float(s[test, list(THRESHOLDS).index(0.3)].mean())}
        # Small-mask rule: images whose predicted area < 1% use threshold - drop.
        small = np.array(areas[name]) < 0.01
        rules = []
        for drop in SMALL_DROPS:
            t_small = int(np.abs(THRESHOLDS - (THRESHOLDS[t] - drop)).argmin())
            per = np.where(small, s[:, t_small], s[:, t])
            rules.append({"drop": drop, "tune": float(per[tune].mean()), "test": float(per[test].mean())})
        chosen = max(rules, key=lambda r: r["tune"])
        report[name] = {**best, "small_images": int(small.sum()), "small_rule": chosen, "rules": rules,
                        "sweep_all": {float(th): float(v) for th, v in zip(THRESHOLDS, s.mean(0))}}
        print(name, json.dumps({k: v for k, v in report[name].items() if k not in ("rules", "sweep_all")}),
              flush=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
