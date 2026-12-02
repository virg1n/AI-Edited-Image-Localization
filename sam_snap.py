"""Test snapping a segmentation model's masks to SAM2 automatic segments.

For each validation image the base model gives native-resolution probabilities and
SAM2 gives a label map (each pixel belongs to the smallest segment covering it).
Per segment we store pixel, predicted, edited and true-positive counts for several
thresholds. Any rule of the form

    fraction predicted >= high  -> fill the whole segment
    fraction predicted <= low   -> clear the whole segment
    otherwise                   -> keep the model prediction

is then scored exactly from those counts. Rules are tuned on the first half of the
validation images and reported on the second half. An oracle that fills segments
whose majority is edited and clears the rest shows the ceiling of the approach.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from data import decode_rle
from model import BinarySegFormer
from native_tiles import native_examples, scene_thumbnail, tiled_logits

THRESHOLDS = (0.2, 0.3, 0.4, 0.5)
LOWS = (-1.0, 0.02, 0.05, 0.1, 0.2, 0.3)
HIGHS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 2.0)


def load_model(path, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    config = state["config"]
    model = BinarySegFormer(0, config=state["architecture"], use_ma=True,
                            detail_head=config.get("detail_head", False),
                            context_size=config.get("context_size", 0),
                            foundation=config.get("foundation"),
                            fuse_scale=config.get("fuse_scale", 1.0),
                            detail_head_wide=config.get("detail_head_wide", False),
                            jpeg=bool(config.get("jpeg_maps")),
                            vae=bool(config.get("vae_maps")))
    model.load_state_dict(state["model"])
    return model.to(device, memory_format=torch.channels_last).eval(), config


def sam_labels(generator, image, long_side):
    small = image.copy()
    small.thumbnail((long_side, long_side), Image.Resampling.BILINEAR)
    segments = generator.generate(np.array(small))
    labels = np.zeros(small.size[::-1], dtype=np.int32)
    # Paint large segments first so the smallest covering segment wins.
    for index, segment in enumerate(sorted(segments, key=lambda s: -s["area"]), start=1):
        labels[segment["segmentation"]] = index
    return labels, len(segments)


def segment_stats(labels, probabilities, target):
    """Rows: segments (0 = uncovered). Columns: pixels, edited, then (predicted, tp) per threshold."""
    count = int(labels.max()) + 1
    flat = labels.flatten()
    edited = target.flatten().float()
    columns = [torch.bincount(flat, minlength=count).float(),
               torch.bincount(flat, weights=edited, minlength=count)]
    for threshold in THRESHOLDS:
        predicted = (probabilities.flatten() >= threshold).float()
        columns.append(torch.bincount(flat, weights=predicted, minlength=count))
        columns.append(torch.bincount(flat, weights=predicted * edited, minlength=count))
    return torch.stack(columns, dim=1).cpu().numpy()


def image_score(pred, tp, actual):
    union = pred + actual - tp
    iou = tp / union if union > 0 else 1.0
    recall = tp / actual if actual > 0 else float(pred == 0)
    return np.array((iou, recall))


def rule_scores(stats, threshold_index, low, high):
    pixels, edited = stats[:, 0], stats[:, 1]
    predicted, tp = stats[:, 2 + 2 * threshold_index], stats[:, 3 + 2 * threshold_index]
    fraction = np.where(pixels > 0, predicted / np.maximum(pixels, 1), 0)
    covered = np.arange(len(stats)) > 0
    fill = covered & (fraction >= high)
    clear = covered & ~fill & (fraction <= low)
    keep = ~(fill | clear)
    pred = predicted[keep].sum() + pixels[fill].sum()
    true_positive = tp[keep].sum() + edited[fill].sum()
    return image_score(pred, true_positive, edited.sum())


def oracle_scores(stats, threshold_index):
    pixels, edited = stats[:, 0], stats[:, 1]
    predicted, tp = stats[:, 2 + 2 * threshold_index], stats[:, 3 + 2 * threshold_index]
    covered = np.arange(len(stats)) > 0
    fill = covered & (edited * 2 > pixels)
    # Uncovered pixels keep the model prediction; covered pixels follow the majority.
    pred = predicted[0] + pixels[fill].sum()
    true_positive = tp[0] + edited[fill].sum()
    return image_score(pred, true_positive, edited.sum())


def summarize(per_image, indices, small):
    def score(rows):
        rows = np.asarray(rows)
        return float(0.7 * rows[:, 0].mean() + 0.3 * rows[:, 1].mean()) if len(rows) else None
    return {"score": score([per_image[i] for i in indices]),
            "small_score": score([per_image[i] for i in indices if small[i]])}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True, help="Cache dir with split.json")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sam-checkpoint", type=Path, required=True)
    parser.add_argument("--sam-config", default="configs/sam2.1/sam2.1_hiera_b+.yaml")
    parser.add_argument("--sam-long-side", type=int, default=1024)
    parser.add_argument("--points-per-side", type=int, default=32)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    from sam2.build_sam import build_sam2

    device = torch.device("cuda")
    args.output.mkdir(parents=True, exist_ok=True)
    model, config = load_model(args.checkpoint, device)
    tiles = config["native_tiles"]
    sam = build_sam2(args.sam_config, str(args.sam_checkpoint), device=device)
    generator = SAM2AutomaticMaskGenerator(sam, points_per_side=args.points_per_side,
                                           pred_iou_thresh=0.7, stability_score_thresh=0.85)
    _, examples = native_examples(args.data, args.split / "split.json")
    if args.limit:
        examples = examples[:args.limit]

    stats, small, segment_counts = [], [], []
    start = time.monotonic()
    for index, (path, height, width, annotation) in enumerate(examples, start=1):
        target = torch.from_numpy(decode_rle(annotation, height, width).copy()).to(device)
        with Image.open(path) as opened:
            image = opened.convert("RGB")
        rgb = torch.from_numpy(np.array(image)).permute(2, 0, 1)[None].to(device)
        scene = None
        if config.get("context_size"):
            scene = scene_thumbnail(image, config["context_size"])[None].to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            logits = tiled_logits(model, rgb, tiles["size"], tiles["overlap"], 4, scene=scene)
        probabilities = logits[0, 0].float().sigmoid()
        labels, segments = sam_labels(generator, image, args.sam_long_side)
        labels = F.interpolate(torch.from_numpy(labels)[None, None].float().to(device),
                               size=(height, width), mode="nearest")[0, 0].long()
        stats.append(segment_stats(labels, probabilities, target))
        small.append(0 < target.sum().item() * 100 <= height * width)
        segment_counts.append(segments)
        if index % 25 == 0 or index == len(examples):
            print(f"{index}/{len(examples)} images, {time.monotonic() - start:.0f}s", flush=True)

    np.savez_compressed(args.output / "segment-stats.npz", *stats)
    half = len(stats) // 2
    tune, test = range(half), range(half, len(stats))
    results = {"images": len(stats), "tune": half, "test": len(stats) - half,
               "mean_segments": float(np.mean(segment_counts)),
               "mean_uncovered": float(np.mean([s[0, 0] / s[:, 0].sum() for s in stats]))}

    for t, threshold in enumerate(THRESHOLDS):
        base = [rule_scores(s, t, -1.0, 2.0) for s in stats]
        oracle = [oracle_scores(s, t) for s in stats]
        results[f"base@{threshold}"] = {"tune": summarize(base, tune, small),
                                        "test": summarize(base, test, small),
                                        "all": summarize(base, range(len(stats)), small)}
        results[f"oracle@{threshold}"] = {"test": summarize(oracle, test, small),
                                          "all": summarize(oracle, range(len(stats)), small)}

    grid = []
    for t, threshold in enumerate(THRESHOLDS):
        for low in LOWS:
            for high in HIGHS:
                per_image = [rule_scores(s, t, low, high) for s in stats]
                grid.append({"threshold": threshold, "low": low, "high": high,
                             "tune": summarize(per_image, tune, small),
                             "test": summarize(per_image, test, small)})
    best_base = max(THRESHOLDS, key=lambda th: results[f"base@{th}"]["tune"]["score"])
    best_rule = max(grid, key=lambda row: row["tune"]["score"])
    results["chosen_base"] = {"threshold": best_base, **results[f"base@{best_base}"]}
    results["chosen_rule"] = best_rule
    results["test_gain"] = best_rule["test"]["score"] - results[f"base@{best_base}"]["test"]["score"]
    (args.output / "grid.json").write_text(json.dumps(grid, indent=1), encoding="utf-8")
    (args.output / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps({key: results[key] for key in
                      ("images", "mean_segments", "mean_uncovered", "chosen_base",
                       "chosen_rule", "test_gain")}, indent=2), flush=True)
    for threshold in THRESHOLDS:
        print(f"oracle@{threshold}", json.dumps(results[f"oracle@{threshold}"]), flush=True)


if __name__ == "__main__":
    main()
