#!/usr/bin/env python3
"""Wide parameter sweep (band, mix, ref_threshold) for EdgeNetV4 with configurable TTA."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from data import decode_rle, read_csv
from edge_refiner_v2b import _score_counts, edge_distance
from edge_refiner_v4 import load_refiner, refine_probability_v4
from ycbcr_lut import get_or_build_lut

BANDS = (16, 24, 32, 48)
MIXES = (0.75, 1.0)
REF_THRS = (0.42, 0.45, 0.48, 0.50, 0.52, 0.55, 0.60)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--maps", type=Path, required=True)
    parser.add_argument("--lut-cache", type=Path, required=True)
    parser.add_argument("--probs", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.3)
    parser.add_argument("--tta", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output-json", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda")
    model = load_refiner(args.checkpoint, device)
    lut_lj = get_or_build_lut(args.lut_cache / "lut_libjpeg.npy", "libjpeg")
    lut_fl = get_or_build_lut(args.lut_cache / "lut_bt601.npy", "bt601")

    rows = {r["ID"]: r for r in read_csv(args.data / "train.csv")}
    ids = sorted(p.stem for p in args.probs.glob("*.png") if ".tmp" not in p.name)
    if args.limit:
        ids = ids[: args.limit]

    results = []
    start = time.monotonic()
    max_band = max(BANDS)

    for n, image_id in enumerate(ids, 1):
        r = rows[image_id]
        h, w = int(r["height"]), int(r["width"])
        gt = decode_rle(r["annotation"], h, w).astype(bool)
        base_p = (
            cv2.imread(str(args.probs / f"{image_id}.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32)
            / 255.0
        )
        dist = edge_distance(base_p >= args.threshold)
        with Image.open(args.data / "train" / "images" / f"{image_id}.webp") as image:
            rgb = np.asarray(image.convert("RGB"))
        ref_p = refine_probability_v4(
            model, rgb, args.maps, lut_lj, lut_fl, image_id, dist <= max_band, device, tta=args.tta
        )

        gt_sum = int(gt.sum())
        bm = base_p >= args.threshold
        base_sc = (
            _score_counts(int((bm & gt).sum()), int(bm.sum()), gt_sum)
            if bm.any()
            else 0.7 * (gt_sum / (h * w)) + 0.3
        )
        row: dict[str, object] = {"id": image_id, "base": base_sc}

        roi = (dist <= max_band) & ~np.isnan(ref_p)
        out_roi = ~roi
        om = base_p[out_roi] >= args.threshold
        out_tp, out_pr = int((om & gt[out_roi]).sum()), int(om.sum())
        gt_roi, bp_roi, rp_roi, d_roi = gt[roi], base_p[roi], ref_p[roi], dist[roi]

        for band in BANDS:
            bmask = d_roi <= band
            not_b = ~bmask
            nb_m = bp_roi[not_b] >= args.threshold
            nb_tp, nb_pr = int((nb_m & gt_roi[not_b]).sum()), int(nb_m.sum())
            bp_b, rp_b, gt_b = bp_roi[bmask], rp_roi[bmask], gt_roi[bmask]
            for mix in MIXES:
                blend = (1.0 - mix) * bp_b + mix * rp_b
                for rthr in REF_THRS:
                    sel = blend >= rthr
                    tp = out_tp + nb_tp + int((sel & gt_b).sum())
                    pr = out_pr + nb_pr + int(sel.sum())
                    row[f"b{band}_m{mix}_t{rthr}"] = (
                        _score_counts(tp, pr, gt_sum) if pr else 0.7 * (gt_sum / (h * w)) + 0.3
                    )

        results.append(row)
        if n % 50 == 0 or n == len(ids):
            print(
                f"{n}/{len(ids)} {time.monotonic() - start:.0f}s base={np.mean([x['base'] for x in results]):.5f}",
                flush=True,
            )

    half = len(results) // 2
    keys = [k for k in results[0] if k not in ("id", "base")]
    first = {k: float(np.mean([x[k] for x in results[:half]])) for k in keys}
    best = max(first, key=first.get)

    # Parse winning key b{band}_m{mix}_t{rthr}
    b_s, m_s, t_s = best.split("_")
    best_params = {
        "band": int(b_s[1:]),
        "mix": float(m_s[1:]),
        "ref_threshold": float(t_s[1:]),
    }

    second_base = float(np.mean([x["base"] for x in results[half:]]))
    second_best = float(np.mean([x[best] for x in results[half:]]))
    all_base = float(np.mean([x["base"] for x in results]))
    all_best = float(np.mean([x[best] for x in results]))

    print(f"all ({len(results)}): base={all_base:.5f} -> {best} = {all_best:.5f} ({all_best - all_base:+.5f})")
    print(f"h1 ({half}): {first[best]:.5f}; h2 ({len(results) - half}): base={second_base:.5f} -> {second_best:.5f} ({second_best - second_base:+.5f})")
    for k, v in sorted(first.items(), key=lambda kv: -kv[1])[:10]:
        h2_v = float(np.mean([x[k] for x in results[half:]]))
        all_v = float(np.mean([x[k] for x in results]))
        print(f"  top: {k:18s} h1={v:.5f} h2={h2_v:.5f} all={all_v:.5f}")

    out_json = (
        args.output_json
        if args.output_json is not None
        else args.checkpoint.parent / f"eval-{args.probs.name}-wide-tta{args.tta}.json"
    )
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(
            {
                "best": best,
                "best_params": best_params,
                "summary": {
                    "all_base": all_base,
                    "all_best": all_best,
                    "h1_best": first[best],
                    "h2_base": second_base,
                    "h2_best": second_best,
                    "tta": args.tta,
                },
                "results": results,
            }
        ),
        encoding="utf-8",
    )
    print(f"saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
