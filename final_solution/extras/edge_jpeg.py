# Are the pixels just INSIDE the GT edge original (JPEG-consistent)? -> label = paste mask + margin.
import csv, sys, glob
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, "/public/bsuvernev2/Alima_diffusion/jpeg-code")
from data import decode_rle
csv.field_size_limit(sys.maxsize)
P = Path("/public/bsuvernev2/Alima_diffusion")
def run(name, labels, maps_dir, limit=400):
    edges = [-40, -24, -16, -12, -8, -4, 0, 4, 8, 12, 16, 24, 40, 1e9]
    cons = np.zeros(len(edges) - 1); tot = np.zeros(len(edges) - 1); n = 0
    for r in labels:
        f = Path(maps_dir) / f"{r['ID']}.npz"
        if not f.exists(): continue
        z = np.load(f); m = z["maps"]
        if m[0, 0, 2] / 255 < 0.5: continue
        h, w = int(r["height"]), int(r["width"])
        gt = decode_rle(r["annotation"], h, w).astype(np.uint8)
        if gt.sum() < 2000: continue
        sd = cv2.distanceTransform(gt, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - gt, cv2.DIST_L2, 5)  # + inside
        oy, ox = int(z["oy"]), int(z["ox"])
        by, bx = m.shape[:2]
        cy = oy + 8 * np.arange(by) + 4; cx = ox + 8 * np.arange(bx) + 4
        ok = (cy[:, None] < h) & (cx[None, :] < w)
        d = sd[np.minimum(cy, h - 1)][:, np.minimum(cx, w - 1)]
        textured = (m[..., 0] != 128) & (m[..., 1] >= 4) & ok
        c = m[..., 0] > 191
        idx = np.digitize(d[textured], edges) - 1
        valid = (idx >= 0) & (idx < len(tot))
        np.add.at(tot, idx[valid], 1); np.add.at(cons, idx[valid], c[textured][valid])
        n += 1
        if n >= limit: break
    print(f"{name}: {n} strong-trace images. JPEG-consistent share of blocks by signed distance to label edge (+ = inside):")
    print("   " + "  ".join(f"[{edges[i]:g},{edges[i+1]:g}):{cons[i]/max(tot[i],1):.2f}" for i in range(len(tot))))
tr = list(csv.DictReader(open("/public/bsuvernev2/cs4487-unet-20261119/data/student_package_webp/train.csv")))
cands = [d for d in glob.glob(str(P / "jpegmaps-v2*")) + glob.glob(str(P / "*" / "jpegmaps-v2*"))]
print("maps dirs", cands)
run("TRAIN (organiser GT)", tr, cands[0])
S = P / "step1x/synth"
run("SYNTH c41f (paste = label)", list(csv.DictReader(open(S / "images-t24-b8-w512-c41-f/labels.csv"))), S / "jpegmaps-c41f")
