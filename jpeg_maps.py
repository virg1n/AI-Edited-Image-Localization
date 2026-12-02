"""Per-image JPEG quantization-consistency maps on the original photo's 8x8 grid.

Untouched pixels of an edited photo are still a decoded JPEG: their 8x8 DCT coefficients
(on the original grid) sit near multiples of the quantization table. Regenerated pixels
lose this. For each image we find the grid offset and the table from the data, then score
every block. Maps are stored per block; `pixel_maps` expands them to native pixels.

Channels (uint8, 0..255):
  0 consistency  mean cos(2*pi*c/q) over informative coefficients, mapped [-1,1] -> [0,255];
                 128 where the block has too little texture to say anything
  1 texture      how many coefficients were informative (saturates at 16)
  2 reliability  image-level: how JPEG-like the whole image is (0 = no trace found)
"""
import argparse
import csv
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

CHANNELS = 3
VERSION = 2
_k = np.arange(8)
_C = np.sqrt(2 / 8) * np.cos(np.pi * (2 * _k[None, :] + 1) * _k[:, None] / 16)
_C[0] /= np.sqrt(2)
GRID_COEFS = [(0, 1), (1, 0), (1, 1), (0, 2), (2, 0), (1, 2), (2, 1), (2, 2), (0, 3), (3, 0)]
QS = np.arange(2, 61, dtype=np.float64)


def block_dct(y, oy, ox):
    h, w = (y.shape[0] - oy) // 8 * 8, (y.shape[1] - ox) // 8 * 8
    b = y[oy:oy + h, ox:ox + w].reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3)
    return np.einsum("ui,...ij,vj->...uv", _C, b, _C)


def best_q(x, limit=6000, min_support=30):
    """Largest q whose lattice explains x, or 1 if none.

    Only coefficients with |x| > q/2 count for step q: values near zero fit any large step
    (cos ~ 1) and would otherwise inflate q. A multiple 2q of the true step is rejected
    because odd multiples of q give cos = -1.
    """
    x = x[np.abs(x) > 1.0][:limit]
    if len(x) < min_support:
        return 1, 0.0
    informative = np.abs(x)[:, None] > QS[None] / 2
    support = informative.sum(0)
    strength = (np.cos(2 * np.pi * x[:, None] / QS[None]) * informative).sum(0) / np.maximum(support, 1)
    good = np.nonzero((strength > 0.75) & (support >= min_support))[0]
    return (int(QS[good[-1]]), float(strength[good[-1]])) if len(good) else (1, 0.0)


def compute(rgb):
    """Returns dict with block maps (uint8, nby x nbx x 3), grid offset and image stats."""
    rgb = rgb.astype(np.float64)
    y = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2] - 128
    h, w = y.shape
    if h < 16 or w < 16:
        maps = np.zeros((h // 8, w // 8, CHANNELS), np.uint8)
        maps[..., 0] = 128
        return maps, {"oy": 0, "ox": 0, "ngood": 0, "nq": 0, "reliability": 0.0}
    sub = y[:min(h, 1024) + 8, :min(w, 1024) + 8]
    best = (0, 0, 0)
    for oy in range(8):
        for ox in range(8):
            c = block_dct(sub, oy, ox).reshape(-1, 8, 8)
            score = sum(best_q(c[:, u, v], 3000)[0] >= 3 for u, v in GRID_COEFS)
            if score > best[0]:
                best = (score, oy, ox)
    ngood, oy, ox = best
    nby, nbx = (h - oy) // 8, (w - ox) // 8
    maps = np.zeros((nby, nbx, CHANNELS), np.uint8)
    maps[..., 0] = 128
    info = {"oy": oy, "ox": ox, "ngood": int(ngood), "nq": 0, "reliability": 0.0}
    if ngood < 3 or nby == 0 or nbx == 0:
        return maps, info
    c = block_dct(y, oy, ox)
    flat = c.reshape(-1, 8, 8)
    rng = np.random.default_rng(0)
    sample = flat[rng.permutation(len(flat))[:20000]]
    table = {}
    for u in range(8):
        for v in range(8):
            if u or v:
                q, _ = best_q(sample[:, u, v])
                if q >= 3:
                    table[(u, v)] = q
    if len(table) < 3:
        return maps, info
    num = np.zeros((nby, nbx))
    den = np.zeros((nby, nbx))
    for (u, v), q in table.items():
        x = c[:, :, u, v]
        informative = np.abs(x) > 0.5 * q
        num += np.where(informative, np.cos(2 * np.pi * x / q), 0)
        den += informative
    textured = den >= 3
    consistency = np.where(textured, num / np.maximum(den, 1), 0)
    # Reliability: share of textured blocks that look decoded-JPEG. Edits lower it, but
    # an image with no trace stays near 0 while traced images are usually far above.
    reliability = float((consistency[textured] > 0.5).mean()) if textured.any() else 0.0
    maps[..., 0] = np.round((consistency + 1) * 127.5).astype(np.uint8)
    maps[..., 1] = np.round(np.minimum(den, 16) / 16 * 255).astype(np.uint8)
    maps[..., 2] = np.uint8(round(reliability * 255))
    info.update(nq=len(table), reliability=reliability)
    return maps, info


def pixel_maps(blocks, oy, ox, y0, y1, x0, x1):
    """Native-pixel crop [y0:y1, x0:x1] of the block maps (pixels off the grid get neutral)."""
    nby, nbx = blocks.shape[:2]
    if nby == 0 or nbx == 0:
        out = np.zeros((CHANNELS, y1 - y0, x1 - x0), np.uint8)
        out[0] = 128
        return out
    rows = np.arange(y0, y1) - oy
    cols = np.arange(x0, x1) - ox
    by, bx = rows // 8, cols // 8
    vy = (rows >= 0) & (by < nby)
    vx = (cols >= 0) & (bx < nbx)
    out = blocks[np.clip(by, 0, max(nby - 1, 0))][:, np.clip(bx, 0, max(nbx - 1, 0))]
    out = out.copy()
    invalid = ~(vy[:, None] & vx[None, :])
    out[invalid, 0] = 128
    out[invalid, 1] = 0
    return out.transpose(2, 0, 1)  # C x H x W uint8


def load(directory, image_id, shape=None):
    """Cached maps, or None if missing / from another algorithm version / another image size."""
    path = Path(directory) / f"{image_id}.npz"
    if not path.exists():
        return None
    data = np.load(path)
    if int(data["version"]) != VERSION or (shape is not None and tuple(data["shape"]) != tuple(shape)):
        return None
    return data["maps"], int(data["oy"]), int(data["ox"])


def _job(args):
    path, out = args
    if out.exists():
        with np.load(out) as data:
            if "version" in data and int(data["version"]) == VERSION:
                return None
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"))
    maps, info = compute(rgb)
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, maps=maps, oy=info["oy"], ox=info["ox"],
                        shape=np.array(rgb.shape[:2]), version=VERSION)
    tmp.replace(out)
    return path.stem, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="package root: maps for train/ and test/ images")
    parser.add_argument("--images", type=Path, nargs="*", default=[], help="extra image dirs (*.webp)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=20)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = []
    dirs = [args.data / split / "images" for split in ("train", "test")] if args.data else []
    for directory in dirs + list(args.images):
        for path in sorted(directory.glob("*.webp")):
            jobs.append((path, args.output / f"{path.stem}.npz"))
    stats = {}
    with Pool(args.workers) as pool:
        for i, result in enumerate(pool.imap_unordered(_job, jobs, chunksize=4), 1):
            if result:
                stats[result[0]] = result[1]
            if i % 250 == 0:
                print(f"{i}/{len(jobs)}", flush=True)
    previous = args.output / "stats.json"
    if previous.exists():
        stats = {**json.loads(previous.read_text()), **stats}
    previous.write_text(json.dumps(stats))
    traced = sum(s["reliability"] > 0.3 for s in stats.values())
    print(f"done {len(stats)} images, {traced} with reliability > 0.3", flush=True)


if __name__ == "__main__":
    main()
