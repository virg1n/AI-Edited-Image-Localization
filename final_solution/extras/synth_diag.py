# Where do false positives on the synthetic set come from? holes in GT vs a band around GT vs far away.
import csv, sys, random
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, "/public/bsuvernev2/Alima_diffusion/jpeg-code")
from data import decode_rle
csv.field_size_limit(sys.maxsize)
ROOT = Path("/public/bsuvernev2/Alima_diffusion/step1x/synth")
OUT = ROOT / "images-t24-b1-w512"
probs = ROOT / "probs-final1536pseudo"
def fill(m):
    c, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    f = np.zeros(m.shape, np.uint8); cv2.drawContours(f, c, -1, 1, -1); return f.astype(bool)
def stats(gt):
    f = fill(gt); hole = (f & ~gt).sum() / max(f.sum(), 1)
    n = cv2.connectedComponents(gt.astype(np.uint8))[0] - 1
    per = cv2.Canny(gt.astype(np.uint8) * 255, 1, 1).astype(bool).sum() / max(np.sqrt(gt.sum()), 1)
    return hole, n, per
rows = list(csv.DictReader((OUT / "labels.csv").open()))
ids = set(open(ROOT / "eval-ids.txt").read().split())
r_area, r_hole, r_band, r_far, S, Sf = [], [], [], [], [], []
syn = []
for r in rows:
    if r["ID"] not in ids: continue
    h, w = int(r["height"]), int(r["width"])
    gt = decode_rle(r["annotation"], h, w).astype(bool)
    pred = cv2.imread(str(probs / f"{r['ID']}.png"), 0) >= 0.3 * 255
    if not pred.any(): pred[:] = True
    f = fill(gt)
    fp = pred & ~gt
    band = cv2.dilate(f.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    r_area.append(pred.sum() / gt.sum())
    r_hole.append((fp & f).sum() / max(fp.sum(), 1)); r_band.append((fp & band & ~f).sum() / max(fp.sum(), 1))
    r_far.append((fp & ~band).sum() / max(fp.sum(), 1))
    def sc(g):
        tp = (pred & g).sum(); return 0.7 * tp / (pred | g).sum() + 0.3 * tp / g.sum()
    S.append(sc(gt)); Sf.append(sc(f)); syn.append(stats(gt))
print(f"pred/gt area median {np.median(r_area):.2f}; FP share: in GT holes {np.mean(r_hole):.2f}, "
      f"<=7px band {np.mean(r_band):.2f}, far {np.mean(r_far):.2f}")
print(f"score vs GT {np.mean(S):.4f}; vs hole-filled GT {np.mean(Sf):.4f}")
syn = np.array(syn)
tr = list(csv.DictReader(open("/public/bsuvernev2/cs4487-unet-20261119/data/student_package_webp/train.csv")))
random.Random(0).shuffle(tr)
real = []
key = [k for k in tr[0] if k.lower() not in ("id", "height", "width")][0]
for r in tr[:400]:
    gt = decode_rle(r[key], int(r["height"]), int(r["width"])).astype(bool)
    if gt.any(): real.append(stats(gt))
real = np.array(real)
for name, a in (("synth", syn), ("train", real)):
    print(f"{name}: hole frac median {np.median(a[:,0]):.3f} mean {a[:,0].mean():.3f}; components median {np.median(a[:,1]):.0f}"
          f" mean {a[:,1].mean():.1f}; perimeter/sqrt(area) median {np.median(a[:,2]):.1f}")
