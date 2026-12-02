# Organiser labels = paste mask dilated by ~8 px  =>  every label is invariant under opening with that disk.
# Test: open(prediction, disk r) on val (real GT), for base probs and the refined CSV.
import csv, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, "/public/bsuvernev2/Alima_diffusion/jpeg-code")
from data import decode_rle
csv.field_size_limit(sys.maxsize)
P = Path("/public/bsuvernev2/Alima_diffusion")
gt_rows = {r["ID"]: r for r in csv.DictReader(open("/public/bsuvernev2/cs4487-unet-20261119/data/student_package_webp/train.csv"))}
ids = open(P / "probs/val500-ids.txt").read().split()
sources = {"base control1024": ("probs", P / "probs/val-control1024"),
           "control1024+edge48": ("csv", P / "logs/val-control1024-edge48.csv")}
radii = [0, 2, 4, 6, 8, 10]
# also check: are GT masks themselves invariant under opening (sanity of the hypothesis)?
inv = {r: [] for r in radii[1:]}
for i in ids[:200]:
    r = gt_rows[i]; gt = decode_rle(r["annotation"], int(r["height"]), int(r["width"])).astype(np.uint8)
    for k in radii[1:]:
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
        o = cv2.morphologyEx(gt, cv2.MORPH_OPEN, ker)
        inv[k].append((o != gt).sum() / max(gt.sum(), 1))
print("GT changed by opening (median / mean share of GT area):",
      {k: (round(float(np.median(v)), 4), round(float(np.mean(v)), 4)) for k, v in inv.items()}, flush=True)
for name, (kind, src) in sources.items():
    preds = {r["ID"]: r["Predicted"] for r in csv.DictReader(open(src))} if kind == "csv" else None
    scores = {k: [] for k in radii}
    for i in ids:
        r = gt_rows[i]; h, w = int(r["height"]), int(r["width"])
        gt = decode_rle(r["annotation"], h, w).astype(bool)
        if kind == "csv":
            pred = decode_rle(preds[i], h, w).astype(np.uint8)
        else:
            pred = (cv2.imread(str(src / f"{i}.png"), 0) >= 0.3 * 255).astype(np.uint8)
        for k in radii:
            p = pred
            if k:
                ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
                p = cv2.morphologyEx(pred, cv2.MORPH_OPEN, ker)
            p = p.astype(bool)
            if not p.any(): p = pred.astype(bool) if pred.any() else np.ones_like(gt)
            tp = (p & gt).sum()
            scores[k].append(0.7 * tp / max((p | gt).sum(), 1) + 0.3 * tp / max(gt.sum(), 1))
    print(name + ": " + "  ".join(f"open r{k}: {np.mean(v):.5f}" for k, v in scores.items()), flush=True)
    a = np.array([scores[k] for k in radii])
    best = a[0]
    for j, k in enumerate(radii[1:], 1):
        d = a[j] - best
        print(f"   r{k}: improved {int((d > 1e-4).sum())} images, worse {int((d < -1e-4).sum())}, "
              f"first-half delta {d[:250].mean():+.5f}, second-half {d[250:].mean():+.5f}", flush=True)
