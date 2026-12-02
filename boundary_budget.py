"""Where does the remaining validation error live? (needs dump_probs.py probabilities)

For each image: score at --threshold, then "oracle" scores where prediction errors within
k pixels of the ground-truth boundary are corrected (k = 1, 3, 8, 16), where GT holes are
predicted exactly, and how much a 3x3 open/close changes the GT itself (label raggedness).
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from data import decode_rle, read_csv

BANDS = (1, 3, 8, 16)


def score(pred, gt):
    tp = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    actual = gt.sum()
    iou = tp / union if union else 1.0
    recall = tp / actual if actual else float(pred.sum() == 0)
    return 0.7 * iou + 0.3 * recall


def fill_holes(mask):
    h, w = mask.shape
    canvas = np.zeros((h + 2, w + 2), np.uint8)
    canvas[1:-1, 1:-1] = mask
    flood = canvas.copy()
    cv2.floodFill(flood, np.zeros((h + 4, w + 4), np.uint8), (0, 0), 1)
    return (canvas | (1 - flood))[1:-1, 1:-1].astype(bool)


def analyse(job):
    image_id, height, width, annotation, probs, threshold = job
    gt = decode_rle(annotation, height, width).astype(bool)
    p = cv2.imread(str(probs / f"{image_id}.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
    pred = p >= threshold
    result = {"id": image_id, "area": float(gt.mean()), "score": score(pred, gt)}
    g8 = gt.astype(np.uint8)
    edge = cv2.morphologyEx(g8, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)
    # distance of every pixel to the GT boundary
    dist = cv2.distanceTransform((~edge).astype(np.uint8), cv2.DIST_L2, 5)
    wrong = pred != gt
    result["err_px"] = int(wrong.sum())
    for k in BANDS:
        near = dist <= k
        fixed = np.where(near, gt, pred)
        result[f"oracle_{k}"] = score(fixed, gt)
        result[f"err_share_{k}"] = float((wrong & near).sum() / max(wrong.sum(), 1))
    filled = fill_holes(g8)
    holes = filled & ~gt
    result["hole_px_share"] = float(holes.sum() / max(gt.sum(), 1))
    result["oracle_holes"] = score(np.where(holes, False, pred), gt)
    result["pred_in_holes"] = float((pred & holes).sum() / max(holes.sum(), 1)) if holes.any() else None
    kernel = np.ones((3, 3), np.uint8)
    smooth = cv2.morphologyEx(cv2.morphologyEx(g8, cv2.MORPH_OPEN, kernel), cv2.MORPH_CLOSE, kernel)
    result["gt_vs_smooth3"] = score(smooth.astype(bool), gt)
    # bias: predicted area / true area
    result["area_ratio"] = float(pred.sum() / max(gt.sum(), 1))
    # saturated pixels: are GT=0 pixels inside the edit hull often clipped?
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probs", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True, help="train.csv")
    parser.add_argument("--threshold", type=float, default=0.3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = {r["ID"]: r for r in read_csv(args.labels)}
    ids = sorted(path.stem for path in args.probs.glob("*.png") if ".tmp" not in path.name)
    jobs = [(i, int(rows[i]["height"]), int(rows[i]["width"]), rows[i]["annotation"], args.probs,
             args.threshold) for i in ids]
    with Pool(16) as pool:
        results = pool.map(analyse, jobs, chunksize=4)
    args.output.write_text(json.dumps(results))
    mean = lambda key: np.mean([r[key] for r in results if r[key] is not None])
    base = mean("score")
    print(f"{len(results)} images, score {base:.4f}, deficit {1 - base:.4f}")
    for k in BANDS:
        print(f"fix errors within {k:2d}px of GT edge: {mean(f'oracle_{k}'):.4f} "
              f"(+{mean(f'oracle_{k}') - base:.4f}); share of error pixels there {mean(f'err_share_{k}'):.2f}")
    print(f"remove predictions inside GT holes: {mean('oracle_holes'):.4f} (+{mean('oracle_holes') - base:.4f}); "
          f"holes = {mean('hole_px_share'):.4f} of GT area; predicted inside holes {mean('pred_in_holes'):.2f}")
    print(f"GT vs its own 3x3 open/close: {mean('gt_vs_smooth3'):.4f} (label raggedness ceiling)")
    ratio = np.array([r["area_ratio"] for r in results])
    print(f"pred/true area ratio: median {np.median(ratio):.3f}, q10 {np.quantile(ratio, .1):.3f}, "
          f"q90 {np.quantile(ratio, .9):.3f}")
    for lo, hi in ((0, .01), (.01, .05), (.05, .2), (.2, 1.01)):
        sel = [r for r in results if lo <= r["area"] < hi]
        if sel:
            s = np.mean([r["score"] for r in sel]); o = np.mean([r["oracle_3"] for r in sel])
            print(f"area {lo:.0%}-{hi:.0%}: n={len(sel)} score {s:.4f} oracle3 {o:.4f}")


if __name__ == "__main__":
    main()
