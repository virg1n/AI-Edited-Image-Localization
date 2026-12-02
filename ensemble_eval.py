"""Evaluate ensembles of native-tile models with optional horizontal-flip TTA.

Each model is tiled with its own training geometry. For every validation image and
every combination (non-empty subset of models x flip on/off), logits are averaged
and per-threshold counts are stored. `--merge` scores every combination: the
threshold is chosen on the first half of the validation images and reported on the
second half, and also over all images.

Run one shard per GPU, then merge:
    python ensemble_eval.py --shard 0 --num-shards 4 ... ;  python ensemble_eval.py --merge ...
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from data import decode_rle
from native_tiles import native_examples, scene_thumbnail, tiled_logits
from sam_snap import load_model

THRESHOLDS = (0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7)


def model_logits(model, config, image, rgb, flip):
    tiles = config["native_tiles"]
    batch = 3 if tiles["size"] > 768 else 4
    pixels = rgb.flip(-1) if flip else rgb
    scene = None
    if config.get("context_size"):
        thumbnail = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if flip else image
        scene = scene_thumbnail(thumbnail, config["context_size"])[None].to(rgb.device)
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        logits = tiled_logits(model, pixels, tiles["size"], tiles["overlap"], batch, scene=scene)
    logits = logits[0, 0].float()
    return logits.flip(-1) if flip else logits


def combinations(count):
    subsets = [s for r in range(1, count + 1) for s in itertools.combinations(range(count), r)]
    return [(subset, flip) for subset in subsets for flip in (False, True)]


@torch.inference_mode()
def collect(args):
    device = torch.device("cuda")
    models = [load_model(path, device) for path in args.checkpoints]
    _, examples = native_examples(args.data, args.split / "split.json")
    indices = list(range(args.shard, len(examples), args.num_shards))
    combos = combinations(len(models))
    thresholds = torch.tensor(THRESHOLDS, device=device)
    stats = np.zeros((len(indices), len(combos), len(THRESHOLDS), 3), dtype=np.int64)
    small = np.zeros(len(indices), dtype=bool)
    for row, index in enumerate(indices):
        path, height, width, annotation = examples[index]
        target = torch.from_numpy(decode_rle(annotation, height, width).copy()).to(device).bool()
        with Image.open(path) as opened:
            image = opened.convert("RGB")
        rgb = torch.from_numpy(np.array(image)).permute(2, 0, 1)[None].to(device)
        passes = {(m, flip): model_logits(model, config, image, rgb, flip)
                  for m, (model, config) in enumerate(models) for flip in (False, True)}
        actual = target.sum()
        small[row] = 0 < actual.item() * 100 <= height * width
        for c, (subset, flip) in enumerate(combos):
            members = [passes[(m, f)] for m in subset for f in ((False, True) if flip else (False,))]
            probabilities = torch.stack(members).mean(0).sigmoid()
            for t, threshold in enumerate(thresholds):
                predicted = probabilities >= threshold
                stats[row, c, t] = (predicted.sum().item(), (predicted & target).sum().item(),
                                    actual.item())
        if (row + 1) % 10 == 0:
            print(f"shard {args.shard}: {row + 1}/{len(indices)}", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez(args.output / f"shard-{args.shard}.npz", stats=stats, small=small,
             indices=np.array(indices))
    print(f"shard {args.shard} done", flush=True)


def scores(stats):
    """Mean IoU, recall and course score over images for counts (..., [pred, tp, actual])."""
    pred, tp, actual = (stats[..., i].astype(np.float64) for i in range(3))
    union = pred + actual - tp
    iou = np.where(union > 0, tp / np.maximum(union, 1), 1.0)
    recall = np.where(actual > 0, tp / np.maximum(actual, 1), (pred == 0).astype(float))
    miou, mrecall = iou.mean(0), recall.mean(0)
    return 0.7 * miou + 0.3 * mrecall, miou, mrecall


def merge(args):
    shards = [np.load(path) for path in sorted(args.output.glob("shard-*.npz"))]
    order = np.argsort(np.concatenate([s["indices"] for s in shards]))
    stats = np.concatenate([s["stats"] for s in shards])[order]
    small = np.concatenate([s["small"] for s in shards])[order]
    names = [Path(p).parent.name for p in args.checkpoints]
    half = len(stats) // 2
    rows = []
    for c, (subset, flip) in enumerate(combinations(len(names))):
        tune, _, _ = scores(stats[:half, c])
        t = int(np.argmax(tune))
        test, test_iou, test_recall = scores(stats[half:, c])
        overall, _, _ = scores(stats[:, c])
        small_score, _, _ = scores(stats[small, c])
        rows.append({"models": [names[m] for m in subset], "flip": flip,
                     "threshold": THRESHOLDS[t], "tune": float(tune[t]),
                     "test": float(test[t]), "test_miou": float(test_iou[t]),
                     "test_recall": float(test_recall[t]), "all": float(overall[t]),
                     "all_best_threshold": float(overall.max()),
                     "small": float(small_score[t]), "small_count": int(small.sum())})
    rows.sort(key=lambda row: -row["test"])
    (args.output / "results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"{len(stats)} images (tune {half}, test {len(stats) - half}), "
          f"{int(small.sum())} small edits")
    for row in rows:
        print(f"test {row['test']:.5f} all {row['all']:.5f} small {row['small']:.5f} "
              f"thr {row['threshold']:.2f} flip={row['flip']!s:5} {'+'.join(row['models'])}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", nargs="+", type=Path, required=True)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--split", type=Path, help="Cache dir with split.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--merge", action="store_true")
    arguments = parser.parse_args()
    merge(arguments) if arguments.merge else collect(arguments)
