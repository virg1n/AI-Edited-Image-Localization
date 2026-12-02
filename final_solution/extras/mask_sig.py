# Signatures of how the organisers built train masks: (1) were they made at a lower resolution and upscaled
# (boundary aligned to a coarse grid)? (2) smoothness at several scales (vs our recipes).
import csv, sys, random
import cv2, numpy as np
sys.path.insert(0, "/public/bsuvernev2/Alima_diffusion/jpeg-code")
from data import decode_rle
csv.field_size_limit(sys.maxsize)
tr = list(csv.DictReader(open("/public/bsuvernev2/cs4487-unet-20261119/data/student_package_webp/train.csv")))
random.Random(0).shuffle(tr)
res = []
for r in tr[:300]:
    h, w = int(r["height"]), int(r["width"])
    m = decode_rle(r["annotation"], h, w).astype(np.uint8)
    if m.sum() < 500: continue
    # horizontal / vertical transitions positions
    dx = np.nonzero(np.diff(m, axis=1))[1] + 1
    dy = np.nonzero(np.diff(m, axis=0))[0] + 1
    # scale of a 1024/512-long-side or ~1MP working grid
    s1024 = max(h, w) / 1024; s512 = max(h, w) / 512; smp = (h * w / 1024 ** 2) ** 0.5
    # boundary jaggedness: share of boundary pixels removed by an opening+closing with 3x3
    k = np.ones((3, 3), np.uint8)
    sm = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
    edge = cv2.Canny(m * 255, 1, 1) > 0
    jag = (sm != m).sum() / max(edge.sum(), 1)
    # run lengths along rows on the boundary: minimal horizontal segment length
    runs = np.diff(np.nonzero(np.diff(np.concatenate([[0], m.reshape(-1), [0]])))[0])
    res.append((h, w, s1024, smp, jag, np.median(runs), (runs == 1).mean(), len(dx), len(dy)))
a = np.array(res)
print("n", len(a), "image long side median", np.median(np.maximum(a[:, 0], a[:, 1])))
print(f"jag (3x3 open/close changes per boundary px) median {np.median(a[:,4]):.3f}; runs of length 1 share {np.median(a[:,6]):.3f}")
# grid alignment test: does mask equal nearest-upscale of itself from a coarse grid? check factor detectability via
# autocorrelation of transition positions modulo candidate periods
for r in tr[:8]:
    h, w = int(r["height"]), int(r["width"])
    m = decode_rle(r["annotation"], h, w).astype(np.uint8)
    if m.sum() < 500: continue
    best = []
    for tw in (256, 384, 512, 640, 768, 1024, 1280, 1536):
        small = cv2.resize(m, (tw, max(1, round(h * tw / w))), interpolation=cv2.INTER_AREA)
        for interp in (cv2.INTER_NEAREST, cv2.INTER_LINEAR):
            up = cv2.resize(small.astype(np.float32), (w, h), interpolation=interp) >= 0.5
            best.append(((up != m).mean() / max(m.mean(), 1e-6), tw, "near" if interp == 0 else "lin"))
    best.sort()
    print(f"{r['ID']} {w}x{h} area {m.mean():.3f}: lowest round-trip error", [f"{e:.4f}@{t}{i}" for e, t, i in best[:3]])
