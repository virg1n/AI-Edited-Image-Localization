"""Score predictions on a labelled set (synthetic Step1X benchmark, or any train.csv-style labels).

Predictions: a submission CSV (ID,Predicted RLE) and/or a probability-PNG dir (thresholded). Same metric as the
leaderboard: per image 0.7*IoU + 0.3*recall, averaged; an empty prediction becomes the full image, as in our
submissions. Also reports the score by edit-size tercile, since small edits dominate the error.
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

from data import decode_rle

csv.field_size_limit(sys.maxsize)


def score(pred, gt):
    tp = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    iou = tp / union if union else 1.0
    recall = tp / gt.sum() if gt.sum() else float(pred.sum() == 0)
    return iou, recall


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--submissions", type=Path, nargs="*", default=[])
    parser.add_argument("--probs", type=Path, nargs="*", default=[])
    parser.add_argument("--threshold", type=float, default=0.3)
    args = parser.parse_args()
    labels = {r["ID"]: r for r in csv.DictReader(args.labels.open())}
    sources = [(p.name, "csv", {r["ID"]: r["Predicted"] for r in csv.DictReader(p.open())}) for p in args.submissions]
    sources += [(p.name, "probs", p) for p in args.probs]
    for name, kind, source in sources:
        rows = []
        for image_id, r in labels.items():
            h, w = int(r["height"]), int(r["width"])
            if kind == "csv":
                if image_id not in source:
                    continue
                pred = decode_rle(source[image_id], h, w).astype(bool)
            else:
                path = source / f"{image_id}.png"
                if not path.exists():
                    continue
                pred = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255 >= args.threshold
            if not pred.any():
                pred[:] = True
            gt = decode_rle(r["annotation"], h, w).astype(bool)
            iou, recall = score(pred, gt)
            rows.append((gt.mean(), iou, recall))
        if not rows:
            print(f"{name}: no overlapping images")
            continue
        a = np.array(rows)
        s = 0.7 * a[:, 1] + 0.3 * a[:, 2]
        cuts = np.quantile(a[:, 0], [1 / 3, 2 / 3])
        bins = [s[a[:, 0] <= cuts[0]], s[(a[:, 0] > cuts[0]) & (a[:, 0] <= cuts[1])], s[a[:, 0] > cuts[1]]]
        print(f"{name}: n={len(a)} score {s.mean():.4f} (mIoU {a[:, 1].mean():.4f}, mRecall {a[:, 2].mean():.4f}) "
              f"| by size small/mid/large {bins[0].mean():.4f}/{bins[1].mean():.4f}/{bins[2].mean():.4f}", flush=True)


if __name__ == "__main__":
    main()
