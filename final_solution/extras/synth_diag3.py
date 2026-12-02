import csv, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, "/public/bsuvernev2/Alima_diffusion/jpeg-code")
from data import decode_rle
csv.field_size_limit(sys.maxsize)
ROOT = Path("/public/bsuvernev2/Alima_diffusion/step1x/synth")
OUT = ROOT / "images-t24-b8-w512-c41-f"
probs = ROOT / "probs-control1024-c41f"
ids = set(open(ROOT / "eval-ids-c41f.txt").read().split())
ks = list(range(2, 15))
res = []
for r in csv.DictReader((OUT / "labels.csv").open()):
    if r["ID"] not in ids: continue
    h, w = int(r["height"]), int(r["width"])
    gt = decode_rle(r["annotation"], h, w).astype(np.uint8)
    pred = cv2.imread(str(probs / f"{r['ID']}.png"), 0) >= 0.3 * 255
    d = cv2.distanceTransform(1 - gt, cv2.DIST_L2, 5)
    s = [((pred & (d <= k)).sum() / (pred | (d <= k)).sum()) for k in ks]
    res.append((max(h, w), (h * w) ** 0.5, ks[int(np.argmax(s))], gt.mean()))
a = np.array(res, float)
for lo, hi in ((0, 1200), (1200, 1700), (1700, 2200), (2200, 3000), (3000, 9999)):
    m = (a[:, 0] >= lo) & (a[:, 0] < hi)
    if m.sum():
        print(f"long side {lo}-{hi}: n={m.sum()} best dilation median {np.median(a[m, 2]):.0f} px "
              f"(= {np.median(a[m, 2] / a[m, 0] * 1024):.1f} px per 1024 long side)")
print("corr(best k, long side) =", np.corrcoef(a[:, 0], a[:, 2])[0, 1].round(2))
