# Which diff-mask recipe gives masks shaped like the organisers' (train) masks?
import sys, random
from pathlib import Path
import cv2, numpy as np
from PIL import Image
sys.path.insert(0, "/public/bsuvernev2/Alima_diffusion/jpeg-code")
from synth_edits import diff_mask, lowpass_reference
ROOT = Path("/public/bsuvernev2/Alima_diffusion/step1x/synth")
def fill(m):
    c, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    f = np.zeros(m.shape, np.uint8); cv2.drawContours(f, c, -1, 1, -1); return f.astype(bool)
def stats(gt):
    f = fill(gt); hole = (f & ~gt).sum() / max(f.sum(), 1)
    n = cv2.connectedComponents(gt.astype(np.uint8))[0] - 1
    per = cv2.Canny(gt.astype(np.uint8) * 255, 1, 1).astype(bool).sum() / max(np.sqrt(gt.sum()), 1)
    return hole, n, per, gt.mean()
ids = sorted(p.stem for p in (ROOT / "images-t24-b1-w512").glob("*.webp"))
random.Random(1).shuffle(ids); ids = ids[:120]
pairs = []
for i in ids:
    o = np.asarray(Image.open(ROOT / "originals" / f"{i}.jpg").convert("RGB"))
    e = Image.open(next((ROOT / "edited").glob(f"{i}.*"))).convert("RGB")
    if e.size != (o.shape[1], o.shape[0]): e = e.resize((o.shape[1], o.shape[0]), Image.LANCZOS)
    pairs.append((o, np.asarray(e), lowpass_reference(o, 512)))
def post(m, close, do_fill):
    if close:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close, close))
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, k).astype(bool)
    return fill(m) if do_fill else m
print("train target: hole med 0.000 mean 0.007 | comps med 1 mean 3.5 | per/sqrt med 5.6")
for thr in (16, 24):
    for blur in (1, 4, 8):
        for close in (0, 15, 41):
            for do_fill in (False, True):
                if not close and do_fill and blur == 1: pass
                a = []
                for o, e, ref in pairs:
                    m = diff_mask(o, e, thr, blur, 64, ref, 0.05 if (close or do_fill) else 0.01)
                    a.append(stats(post(m, close, do_fill)))
                a = np.array(a)
                print(f"t{thr} b{blur} close{close} fill{int(do_fill)}: hole {np.median(a[:,0]):.3f}/{a[:,0].mean():.3f} "
                      f"comps {np.median(a[:,1]):.0f}/{a[:,1].mean():.1f} per {np.median(a[:,2]):.1f} area {np.median(a[:,3]):.3f}", flush=True)
