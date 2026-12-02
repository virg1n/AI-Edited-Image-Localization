"""Evaluate tiled inference variants and diagnose errors in the correction pilot."""
import argparse
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch import distributed as dist
from torch.nn import functional as F

from correct_masks import MaskCorrector, pack_pixels, read_image
from data import decode_rle
from diffusion_maps import split_hash
from model import BinarySegFormer
from native_tiles import native_examples, tiled_logits


THRESHOLDS = tuple(round(t / 100, 2) for t in range(30, 81, 5))
VIEWS = ("original", "shifted", "flip", "mean")
WEIGHTS = (0., .5, 1.)
CONFIGS = [(view, weight, threshold) for view in VIEWS
           for weight in WEIGHTS for threshold in THRESHOLDS]
BASELINE = ("original", 0., .6)
PILOT = ("original", 1., .5)


def predictions(rgb, cached, base, corrector, tiles, crop, views=VIEWS):
    size, overlap = tiles["size"], tiles["overlap"]
    shift = (size - overlap) // 2
    original = cached
    with torch.autocast("cuda", dtype=torch.float16):
        padded = F.pad(rgb, (shift, 0, shift, 0), mode="replicate")
        shifted = tiled_logits(base, padded, size, overlap, 4)[:, :, shift:, shift:]
        flipped = tiled_logits(base, rgb.flip(-1), size, overlap, 4).flip(-1)
    mean = (original + shifted + flipped) / 3
    for view, logits in zip(VIEWS, (original, shifted, flipped, mean)):
        if view not in views:
            continue
        # Match the pilot's half-precision logit cache and context input.
        logits = logits.half().float()
        pixels = pack_pixels(rgb[0], logits[0])[None]
        scene = F.adaptive_avg_pool2d(pixels, (96, 96)).half()

        def correct(patches):
            return corrector(patches, scene.expand(len(patches), -1, -1, -1))

        with torch.autocast("cuda", dtype=torch.float16):
            corrected = tiled_logits(correct, pixels, crop, crop // 4, 4)
        yield view, logits, corrected


def score_thresholds(logits, target, cuts):
    # A joint histogram counts both foreground and background across all
    # thresholds in one pass. right=True corresponds to probability >= cut.
    bins = cuts.numel() + 1
    indices = torch.bucketize(logits.flatten(), cuts, right=True)
    indices += target.flatten().long() * bins
    counts = torch.bincount(indices, minlength=2 * bins).reshape(2, bins)
    predicted = counts.flip(1).cumsum(1).flip(1)[:, 1:]
    tp = predicted[1]
    area = counts[1].sum()
    union = area + predicted[0]
    iou = torch.where(union > 0, tp / union.clamp_min(1), 1.)
    recall = torch.where(area > 0, tp / area.clamp_min(1), (union == 0).float())
    return torch.stack((.7 * iou + .3 * recall, iou, recall), 1)


def load_case(example, cache, device):
    path, height, width, annotation = example
    rgb = torch.from_numpy(read_image(example)).permute(2, 0, 1)[None].to(device)
    target = torch.from_numpy(decode_rle(annotation, height, width)).bool().to(device)
    with np.load(cache / f"{path.stem}.npz") as entry:
        cached = torch.from_numpy(entry["logits"])[None, None].to(device).float()
    return rgb, target, cached


def gather(local, rank, world):
    parts = [None] * world if rank == 0 else None
    dist.gather_object(local, parts, dst=0)
    return [item for part in parts for item in part] if rank == 0 else None


def summarize(rows, index):
    values = np.array([r["metrics"][index] for r in rows])
    small = np.array([r["area"] <= .01 for r in rows])
    means = values.mean(0)
    return dict(zip(("score", "miou", "mrecall"), means.tolist()),
                small_score=float(values[small, 0].mean()) if small.any() else None,
                small_count=int(small.sum()), count=len(rows))


def boundary_band(target, radius=8):
    mask = target[None, None].float()

    def dilate(x):
        horizontal = F.max_pool2d(x, (1, 2 * radius + 1), stride=1, padding=(0, radius))
        return F.max_pool2d(horizontal, (2 * radius + 1, 1), stride=1, padding=(radius, 0))

    return (dilate(mask) + dilate(1 - mask) > 1)[0, 0]


def diagnose(rgb, target, predicted, output, label):
    fp, fn = predicted & ~target, target & ~predicted
    errors = fp | fn
    band = boundary_band(target)
    fp_count, fn_count, boundary = [int(mask.count_nonzero()) for mask in (fp, fn, errors & band)]
    total = fp_count + fn_count
    outside_fp = int((fp & ~band).count_nonzero())
    outside_fn = int((fn & ~band).count_nonzero())
    fraction = boundary / max(1, total)
    if total == 0:
        category = "no_error"
    elif fraction >= .6:
        category = "boundary"
    elif outside_fn >= 1.5 * outside_fp:
        category = "missed_area"
    elif outside_fp >= 1.5 * outside_fn:
        category = "extra_area"
    else:
        category = "mixed"

    photo = Image.fromarray(rgb[0].permute(1, 2, 0).cpu().numpy())
    photo.thumbnail((416, 280))
    base_image = photo.convert("RGB")
    output_image = Image.new("RGB", (3 * 432, 312), (24, 24, 28))
    draw = ImageDraw.Draw(output_image)

    def overlay(mask, color, current):
        alpha = Image.fromarray(mask.cpu().numpy().astype(np.uint8) * 155)
        alpha = alpha.resize(photo.size, Image.Resampling.NEAREST)
        return Image.composite(Image.new("RGB", photo.size, color), current, alpha)

    panels = (overlay(target, "#20dd8a", base_image),
              overlay(predicted, "#5fafff", base_image),
              overlay(fn, "#ffd34e", overlay(fp, "#ff455f", base_image)))
    for i, (image, title) in enumerate(zip(panels, ("Ground truth", "Prediction", "FP red / FN yellow"))):
        output_image.paste(image, (i * 432 + 8, 27))
        draw.text((i * 432 + 8, 8), f"{label}  |  {title}", fill="white")
    output_image.save(output)
    return dict(category=category, false_positive_pixels=fp_count,
                false_negative_pixels=fn_count, error_fraction_within_8px=fraction)


@torch.inference_mode()
def run(args, rank, world, device):
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    state = torch.load(args.base, map_location="cpu", weights_only=True)
    correction = torch.load(args.pilot / "corrector.pth", map_location="cpu", weights_only=True)
    metadata = json.loads((args.pilot / "split.json").read_text(encoding="utf-8"))
    base_stat = args.base.stat()
    if (correction["metadata"] != metadata
            or base_stat.st_mtime_ns != metadata["base_mtime_ns"]
            or base_stat.st_size != metadata["base_bytes"]
            or state["config"]["split_sha256"] != split_hash(args.split.parent)):
        raise ValueError("Base checkpoint, split or correction pilot does not match")
    base = BinarySegFormer(0, config=state["architecture"], use_ma=True)
    base.load_state_dict(state["model"])
    base.to(device, memory_format=torch.channels_last).eval()
    corrector = MaskCorrector().to(device).eval()
    corrector.load_state_dict(correction["model"])
    tiles = metadata["base_tiles"]
    crop = metadata["crop"]
    cache = args.pilot / "logits"
    _, examples = native_examples(args.data, args.split)
    by_id = {example[0].stem: example for example in examples}
    cuts = torch.tensor(THRESHOLDS, device=device).logit()
    print(f"rank={rank} GPU={torch.cuda.get_device_name(device)}", flush=True)

    def collect(group, selected=None):
        rows = []
        for index, image_id in enumerate(metadata[group][rank::world], 1):
            rgb, target, cached = load_case(by_id[image_id], cache, device)
            metrics = {}
            for view, coarse, refined in predictions(rgb, cached, base, corrector, tiles, crop):
                for weight in WEIGHTS:
                    wanted = THRESHOLDS if selected is None else sorted({
                        t for v, w, t in selected if v == view and w == weight})
                    if not wanted:
                        continue
                    logits = coarse.lerp(refined, weight)
                    boundaries = cuts if selected is None else torch.tensor(wanted, device=device).logit()
                    values = score_thresholds(logits, target, boundaries).cpu().tolist()
                    metrics.update({(view, weight, t): value for t, value in zip(wanted, values)})
            rows.append(dict(id=image_id, area=target.float().mean().item(),
                             metrics=[metrics[key] for key in (CONFIGS if selected is None else selected)]))
            if index % 10 == 0:
                print(f"{group} rank={rank}: {index} frames", flush=True)
        return gather(rows, rank, world)

    calibration = collect("calibration")
    choice = [None]
    if rank == 0:
        table = [dict(view=view, weight=weight, threshold=threshold, **summarize(calibration, i))
                 for i, (view, weight, threshold) in enumerate(CONFIGS)]
        best_index = max(range(len(table)), key=lambda i: table[i]["score"])
        choice[0] = CONFIGS[best_index]
        oracle = float(np.mean([max(values[0] for values in r["metrics"]) for r in calibration]))
        print(json.dumps(dict(calibration_best=table[best_index], calibration_oracle=oracle)), flush=True)
    dist.broadcast_object_list(choice, src=0)
    selected = [BASELINE, PILOT, choice[0]]
    test = collect("test", selected)
    if rank != 0:
        return

    # Qualitative inspection uses calibration images so the final evaluation
    # stays separate from the diagnoses that could guide future changes.
    worst_dir = args.output / "worst-calibration"
    worst_dir.mkdir(exist_ok=True)
    lowest = sorted(calibration, key=lambda r: r["metrics"][best_index][0])[:18]
    diagnoses = []
    for position, row in enumerate(lowest, 1):
        image_id = row["id"]
        rgb, target, cached = load_case(by_id[image_id], cache, device)
        view, weight, threshold = choice[0]
        coarse, refined = next((coarse, refined) for name, coarse, refined in predictions(
            rgb, cached, base, corrector, tiles, crop) if name == view)
        prediction = coarse.lerp(refined, weight)[0, 0] >= torch.tensor(threshold, device=device).logit()
        score = row["metrics"][best_index][0]
        detail = diagnose(rgb, target, prediction, worst_dir / f"{position:02d}-{image_id}.png",
                          f"{image_id}  Score {score:.3f}")
        diagnoses.append(dict(id=image_id, score=score, mask_fraction=row["area"], **detail))

    stats = {
        "calibration_baseline": table[CONFIGS.index(BASELINE)],
        "calibration_pilot": table[CONFIGS.index(PILOT)],
        "calibration_best": table[best_index],
        "calibration_oracle": oracle,
        "oracle_gain_over_best": oracle - table[best_index]["score"],
        "test": {
            name: dict(view=view, weight=weight, threshold=threshold, **summarize(test, i))
            for i, (name, (view, weight, threshold)) in enumerate(zip(("baseline", "pilot", "selected"), selected))
        },
        "worst_categories": dict(Counter(row["category"] for row in diagnoses)),
        "worst_calibration": diagnoses,
        "calibration_sweep": sorted(table, key=lambda entry: -entry["score"]),
        "test_by_image": sorted(test, key=lambda row: row["id"]),
    }
    temporary = args.output / "results.tmp"
    temporary.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    temporary.replace(args.output / "results.json")
    print(json.dumps({key: value for key, value in stats.items()
                      if key not in ("calibration_sweep", "test_by_image", "worst_calibration")}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("base", "pilot", "data", "split", "output"):
        parser.add_argument(f"--{option}", required=True, type=Path)
    args = parser.parse_args()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("gloo")
    try:
        run(args, dist.get_rank(), dist.get_world_size(), torch.device("cuda", local_rank))
    finally:
        dist.destroy_process_group()


