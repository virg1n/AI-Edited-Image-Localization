import csv, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, "/public/bsuvernev2/Alima_diffusion/jpeg-code")
from data import decode_rle
csv.field_size_limit(sys.maxsize)
ROOT = Path("/public/bsuvernev2/Alima_diffusion/step1x/synth")
OUT = ROOT / "images-t24-b1-w512-c41-f"
probs = ROOT / "probs-control1024-c41f"
ids = set(open(ROOT / "eval-ids-c41f.txt").read().split())
bins = [0, 2, 5, 10, 20, 40, 1e9]; fpd = np.zeros(len(bins) - 1); res = []
for r in csv.DictReader((OUT / "labels.csv").open()):
    if r["ID"] not in ids: continue
    h, w = int(r["height"]), int(r["width"])
    gt = decode_rle(r["annotation"], h, w).astype(bool)
    pred = cv2.imread(str(probs / f"{r['ID']}.png"), 0) >= 0.3 * 255
    if not pred.any(): pred[:] = True
    d = cv2.distanceTransform((~gt).astype(np.uint8), cv2.DIST_L2, 3)
    fp = pred & ~gt
    fpd += np.histogram(d[fp], bins)[0]
    tp = (pred & gt).sum(); iou = tp / (pred | gt).sum()
    res.append((r["ID"], iou, pred.sum() / gt.sum(), gt.mean(), np.percentile(d[fp], 90) if fp.any() else 0, max(h, w)))
a = np.array([x[1:] for x in res], float)
print("IoU quantiles 10/25/50/75/90:", np.round(np.quantile(a[:, 0], [.1, .25, .5, .75, .9]), 3))
print("pred/gt area quantiles:", np.round(np.quantile(a[:, 1], [.1, .25, .5, .75, .9]), 2))
print("FP pixels by distance from GT (px):", {f"{bins[i]}-{bins[i+1]}": round(fpd[i] / fpd.sum(), 3) for i in range(len(fpd))})
print("90th pct FP distance per image, median:", np.median(a[:, 3]), " vs image long side median", np.median(a[:, 4]))
worst = sorted(res, key=lambda x: x[1])[:6]
print("worst:", [(x[0], round(x[1], 2), round(x[2], 1), round(x[3], 3)) for x in worst])
# quick check: score of the same predictions against GT dilated by k px (composites unchanged, so only indicative)
labels = [r for r in csv.DictReader((OUT / "labels.csv").open()) if r["ID"] in ids]
for k in (0, 3, 5, 7, 9, 12):
    s = []
    for r in labels:
        h, w = int(r["height"]), int(r["width"])
        gt = decode_rle(r["annotation"], h, w).astype(np.uint8)
        if k:
            gt = cv2.dilate(gt, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
        gt = gt.astype(bool)
        pred = cv2.imread(str(probs / f"{r['ID']}.png"), 0) >= 0.3 * 255
        if not pred.any(): pred[:] = True
        tp = (pred & gt).sum(); s.append(0.7 * tp / (pred | gt).sum() + 0.3 * tp / gt.sum())
    print(f"GT dilated {k}px: score {np.mean(s):.4f}", flush=True)
