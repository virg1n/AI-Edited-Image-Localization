"""Adversarial validation: how test-like is the 500-image val split, and what does a test-weighted val score say?

Fits a train-vs-public-test classifier on label-free per-image features (image size, mask geometry from the
train RLE / a test submission, JPEG-trace statistics), reports its cross-validated AUC and the most shifted
features, then re-weights the per-image val scores of `edge_refiner.py eval` by p(test)/p(train) so the val
number reflects the test mix. Test masks come from a submission, never from test labels (there are none).
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from data import decode_rle, read_csv

FEATURES = ["log_pixels", "aspect", "area", "log_area", "components", "largest_share", "holes",
            "compactness", "bbox_fill", "center_dist", "touches_border", "jpeg_reliability",
            "jpeg_inside", "jpeg_outside"]


def mask_features(mask):
    h, w = mask.shape
    small = cv2.resize(mask.astype(np.uint8), (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_NEAREST)
    area = float(mask.mean())
    out = {"log_pixels": np.log(h * w), "aspect": w / h, "area": area, "log_area": np.log(area + 1e-5)}
    n, labels, stats, cents = cv2.connectedComponentsWithStats(small, connectivity=8)
    sizes = stats[1:, cv2.CC_STAT_AREA]
    out["components"] = np.log1p((sizes >= 16).sum())
    out["largest_share"] = sizes.max() / sizes.sum() if len(sizes) else 0.0
    nh, _ = cv2.connectedComponents((1 - small).astype(np.uint8), connectivity=4)
    out["holes"] = np.log1p(max(0, nh - 2))
    contours, _ = cv2.findContours(small, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    perimeter = sum(cv2.arcLength(c, True) for c in contours)
    out["compactness"] = 4 * np.pi * small.sum() / (perimeter ** 2) if perimeter else 0.0
    if small.any():
        ys, xs = np.nonzero(small)
        box = (ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1)
        out["bbox_fill"] = small.sum() / box
        out["center_dist"] = np.hypot(ys.mean() / small.shape[0] - 0.5, xs.mean() / small.shape[1] - 0.5)
        out["touches_border"] = float(small[0].any() or small[-1].any() or small[:, 0].any() or small[:, -1].any())
    else:
        out.update(bbox_fill=0.0, center_dist=0.0, touches_border=0.0)
    return out


def jpeg_features(maps_dir, image_id, mask):
    path = maps_dir / f"{image_id}.npz"
    if not path.exists():
        return {"jpeg_reliability": 0.0, "jpeg_inside": 0.5, "jpeg_outside": 0.5}
    z = np.load(path)
    maps, oy, ox = z["maps"], int(z["oy"]), int(z["ox"])
    consistency = maps[..., 0].astype(np.float32) / 255
    nby, nbx = consistency.shape
    block = mask[oy:oy + nby * 8, ox:ox + nbx * 8]
    hb, wb = block.shape[0] // 8, block.shape[1] // 8
    frac = block[:hb * 8, :wb * 8].reshape(hb, 8, wb, 8).mean((1, 3))
    consistency = consistency[:hb, :wb]
    inside, outside = frac > 0.99, frac < 0.01
    return {"jpeg_reliability": float(maps[..., 2].mean()) / 255,
            "jpeg_inside": float(consistency[inside].mean()) if inside.any() else 0.5,
            "jpeg_outside": float(consistency[outside].mean()) if outside.any() else 0.5}


def logistic(x, y, l2=1.0, steps=3000, lr=0.5):
    w = np.zeros(x.shape[1])
    b = 0.0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(x @ w + b)))
        g = p - y
        w -= lr * (x.T @ g / len(y) + l2 * w / len(y))
        b -= lr * g.mean()
    return w, b


def auc(y, s):
    order = np.argsort(s)
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    pos = y == 1
    return (ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum())


def expand(x):
    """Standardized features plus squares and pairwise products (a cheap non-linear logistic model)."""
    cols = [x, x ** 2]
    for i in range(x.shape[1]):
        for j in range(i + 1, x.shape[1]):
            cols.append((x[:, i] * x[:, j])[:, None])
    return np.concatenate(cols, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--maps", type=Path, required=True)
    parser.add_argument("--test-submission", type=Path, required=True, help="CSV ID,Predicted used as test masks")
    parser.add_argument("--val-ids", type=Path, required=True)
    parser.add_argument("--val-scores", type=Path, nargs="+", help="edge_refiner eval-*.json files")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()

    rows = []
    for r in read_csv(args.data / "train.csv"):
        rows.append(("train", r["ID"], int(r["height"]), int(r["width"]), r["annotation"]))
    sizes = {r["ID"]: (int(r["height"]), int(r["width"])) for r in read_csv(args.data / "test.csv")}
    for r in read_csv(args.test_submission):
        h, w = sizes[r["ID"]]
        rows.append(("test", r["ID"], h, w, r["Predicted"]))
    table = []
    for n, (split, image_id, h, w, rle) in enumerate(rows, 1):
        mask = decode_rle(rle, h, w).astype(bool)
        f = mask_features(mask)
        f.update(jpeg_features(args.maps, image_id, mask))
        table.append({"split": split, "id": image_id, **f})
        if n % 500 == 0:
            print(f"features {n}/{len(rows)}", flush=True)
    x = np.array([[t[k] for k in FEATURES] for t in table], np.float64)
    y = np.array([t["split"] == "test" for t in table], np.float64)
    mu, sd = x.mean(0), x.std(0) + 1e-9
    z = (x - mu) / sd
    print("standardized mean shift (test - train), largest first:")
    shift = {k: float(z[y == 1, i].mean() - z[y == 0, i].mean()) for i, k in enumerate(FEATURES)}
    for k, v in sorted(shift.items(), key=lambda kv: -abs(kv[1])):
        print(f"  {k:18s} {v:+.3f}   train {x[y == 0, FEATURES.index(k)].mean():.4f}  "
              f"test {x[y == 1, FEATURES.index(k)].mean():.4f}")

    xe = expand(z)
    xe = (xe - xe.mean(0)) / (xe.std(0) + 1e-9)
    rng = np.random.default_rng(4487)
    fold = rng.integers(0, args.folds, len(y))
    oof = np.zeros(len(y))
    for k in range(args.folds):
        tr = fold != k
        w, b = logistic(xe[tr], y[tr], l2=10.0)
        oof[~tr] = 1 / (1 + np.exp(-(xe[~tr] @ w + b)))
    print(f"train-vs-test AUC (out of fold, {args.folds} folds): {auc(y, oof):.3f}  (0.5 = indistinguishable)")
    w_lin, _ = logistic(z, y, l2=10.0)
    print("linear coefficients:", ", ".join(f"{k} {v:+.2f}" for k, v in
                                            sorted(zip(FEATURES, w_lin), key=lambda kv: -abs(kv[1]))[:8]))

    val_ids = set(args.val_ids.read_text().split())
    ratio = (y == 0).sum() / (y == 1).sum()
    weight = {t["id"]: p / (1 - p) * ratio for t, p in zip(table, np.clip(oof, 1e-3, 1 - 1e-3))
              if t["split"] == "train" and t["id"] in val_ids}
    wv = np.array(list(weight.values()))
    print(f"val weights: n={len(wv)} effective n={wv.sum() ** 2 / (wv ** 2).sum():.0f} "
          f"max/mean={wv.max() / wv.mean():.1f}")
    report = {"auc": auc(y, oof), "shift": shift, "weights": weight}
    for path in args.val_scores or []:
        results = json.loads(path.read_text())
        keys = [k for k in results[0] if k != "id"]
        ws = np.array([weight.get(r["id"], 0.0) for r in results])
        print(f"== {path}")
        for k in keys:
            v = np.array([r[k] for r in results])
            print(f"  {k:10s} plain {v.mean():.4f}  test-weighted {(ws * v).sum() / ws.sum():.4f}")
        report[str(path)] = {k: [float(np.array([r[k] for r in results]).mean()),
                                 float((ws * np.array([r[k] for r in results])).sum() / ws.sum())] for k in keys}
    args.output.write_text(json.dumps(report, indent=1))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
