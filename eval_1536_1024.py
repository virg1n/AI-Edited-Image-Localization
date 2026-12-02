"""Compare native 1536 and 1024 checkpoints and their 2:1 logit ensemble."""

import argparse
import json
from pathlib import Path

import numpy as np

THRESHOLDS = np.array([.10, .15, .20, .225, .25, .275, .30, .325,
                       .35, .40, .45, .50, .55, .60, .70])
METHODS = ("1536", "1024", "1536+1024 (2:1)")


def collect(args):
    import torch
    from PIL import Image

    from data import decode_rle
    from ensemble_eval import model_logits
    from native_tiles import native_examples
    from sam_snap import load_model

    torch.set_num_threads(2)
    device = torch.device("cuda")
    models = [load_model(path, device) for path in args.checkpoints]
    if [cfg["native_tiles"]["size"] for _, cfg in models] != [1536, 1024]:
        raise ValueError("Expected the 1536 checkpoint followed by the 1024 checkpoint")
    split = json.loads(args.split.read_text())
    if len(split["train"]) != 4500 or len(split["val"]) != 500:
        raise ValueError("Expected the original 4500/500 split")
    if set(split["train"]) & set(split["val"]):
        raise ValueError("Training and validation IDs overlap")
    _, cases = native_examples(args.data, args.split)
    indices = np.arange(args.shard, len(cases), args.shards)
    stats = np.empty((len(indices), len(METHODS), len(THRESHOLDS), 3), dtype=np.int64)
    area = np.empty(len(indices))
    cuts = torch.tensor(THRESHOLDS, device=device, dtype=torch.float32).logit()
    with torch.inference_mode():
        for row, index in enumerate(indices):
            path, height, width, annotation = cases[index]
            with Image.open(path) as opened:
                image = opened.convert("RGB")
            rgb = torch.from_numpy(np.array(image)).permute(2, 0, 1)[None].to(device)
            gt = torch.from_numpy(decode_rle(annotation, height, width).copy()).to(device).bool()
            actual = int(gt.sum())
            if actual == 0:
                raise ValueError(f"Expected a positive example: {path.stem}")
            area[row] = actual / (height * width)
            large, small = [model_logits(model, config, image, rgb, False)
                            for model, config in models]
            for method, logits in enumerate((large, small, (2 * large + small) / 3)):
                flat = logits.flatten()
                bins = torch.bucketize(flat, cuts, right=True)
                predicted = torch.bincount(bins, minlength=len(cuts) + 1)
                matched = torch.bincount(bins[gt.flatten()], minlength=len(cuts) + 1)
                counts = torch.stack((predicted, matched))[:, 1:].flip(1).cumsum(1).flip(1)
                stats[row, method, :, :2] = counts.T.cpu().numpy()
                stats[row, method, :, 2] = actual
            if (row + 1) % 10 == 0:
                print(f"{row + 1}/{len(indices)}", flush=True)
    np.savez(args.output / f"shard-{args.shard}.npz", indices=indices, stats=stats, area=area)


def merge(args):
    paths = sorted(args.output.glob("shard-*.npz"))
    if len(paths) != args.shards:
        raise ValueError(f"Expected {args.shards} shards, found {len(paths)}")
    shards = [np.load(path) for path in paths]
    indices = np.concatenate([shard["indices"] for shard in shards])
    order = np.argsort(indices)
    if not np.array_equal(indices[order], np.arange(500)):
        raise ValueError("Each of the 500 validation indices must occur once")
    all_counts = np.concatenate([shard["stats"] for shard in shards])[order]
    area = np.concatenate([shard["area"] for shard in shards])[order]
    predicted, tp, actual = np.moveaxis(all_counts.astype(float), -1, 0)
    iou = tp / (predicted + actual - tp)
    recall = tp / actual
    score = .7 * iou + .3 * recall
    tune, test = slice(0, 250), slice(250, 500)
    selected = score[tune].mean(0).argmax(axis=1)
    fixed = int(np.flatnonzero(THRESHOLDS == .30)[0])
    summary = {}
    for method, (name, t) in enumerate(zip(METHODS, selected)):
        small = area[test] <= .01
        summary[name] = dict(
            threshold=float(THRESHOLDS[t]), tune=float(score[tune, method, t].mean()),
            test=float(score[test, method, t].mean()), all=float(score[:, method, t].mean()),
            test_iou=float(iou[test, method, t].mean()),
            test_recall=float(recall[test, method, t].mean()),
            test_small=float(score[test, method, t][small].mean()),
            test_at_03=float(score[test, method, fixed].mean()),
        )
    delta = score[test, 2, selected[2]] - score[test, 0, selected[0]]
    rng = np.random.default_rng(4487)
    samples = rng.integers(len(delta), size=(10000, len(delta)))
    result = dict(
        methods=summary, test_small_count=int((area[test] <= .01).sum()),
        delta=float(delta.mean()), ci95=np.quantile(delta[samples].mean(1), [.025, .975]).tolist(),
        wins=int((delta > 0).sum()), ties=int((delta == 0).sum()), losses=int((delta < 0).sum()),
    )
    output = json.dumps(result, indent=2)
    (args.output / "results.json").write_text(output + "\n")
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", nargs=2, type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--split", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--shards", type=int, default=4)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args()
    merge(args) if args.merge else collect(args)
