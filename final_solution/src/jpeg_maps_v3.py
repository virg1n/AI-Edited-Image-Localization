"""Per-image 7-channel forensic maps on the original photo's 8x8 grid (v3).

Extends jpeg_maps.py (which only inspected Y DCT with q >= 3 and found traces on ~18% of images)
by adding:
  - Fast 8x8 block-boundary gradient grid offset detection (works on >80% of images even at Q95+)
  - Y DCT lattice consistency with q >= 2
  - 4:2:0-aware Cb/Cr DCT lattice consistency with q >= 2 (plus 1:1 fallback)
  - Per-block 4:2:0 chroma subsampling alignment score
  - Per-block 8x8 boundary gradient discontinuity score

Channels (uint8, 0..255):
  0 y_consistency      mean cos(2*pi*c/q) over informative Y coefs ([-1,1] -> [0,255], 128 neutral)
  1 y_texture          number of informative Y coefs (saturates at 16)
  2 y_reliability      image-level share of textured Y blocks with consistency > 0.5
  3 chroma_consistency mean cos(2*pi*c/q) over informative Cb+Cr coefs ([-1,1] -> [0,255], 128 neutral)
  4 chroma_reliability image-level share of textured chroma blocks with consistency > 0.4
  5 sub420_score       per-block 4:2:0 2x2 variance ratio (v_shifted - v_aligned)/(v_shifted + v_aligned + 0.1)
  6 bgrad_score        per-block 8x8 border vs interior |diff| ratio
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

CHANNELS = 7
VERSION = 3
_k = np.arange(8)
_C = (np.sqrt(2 / 8) * np.cos(np.pi * (2 * _k[None, :] + 1) * _k[:, None] / 16)).astype(np.float32)
_C[0] /= np.sqrt(2)
GRID_COEFS = [(0, 1), (1, 0), (1, 1), (0, 2), (2, 0), (1, 2), (2, 1), (2, 2), (0, 3), (3, 0)]
CHROMA_GRID_COEFS = [(0, 1), (1, 0), (1, 1), (0, 2), (2, 0), (1, 2)]
QS = np.arange(2, 61, dtype=np.float32)


def block_dct(y, oy, ox):
    h, w = (y.shape[0] - oy) // 8 * 8, (y.shape[1] - ox) // 8 * 8
    b = y[oy:oy + h, ox:ox + w].reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3)
    return (_C @ b) @ _C.T


def best_q(x, limit=6000, min_support=30, thr_q2=0.65, thr_q3=0.75, qs=QS):
    """Largest q >= 2 whose lattice explains x, or (1, 0.0) if none."""
    x = x[np.abs(x) > 1.0][:limit].astype(np.float32, copy=False)
    if len(x) < min_support:
        return 1, 0.0
    informative = np.abs(x)[:, None] > (qs[None] * 0.5)
    support = informative.sum(0)
    strength = (np.cos((2.0 * np.pi) * x[:, None] / qs[None]) * informative).sum(0) / np.maximum(support, 1)
    thresholds = np.full(len(qs), thr_q3, dtype=np.float32)
    if qs[0] == 2:
        thresholds[0] = thr_q2
    good = np.nonzero((strength > thresholds) & (support >= min_support))[0]
    return (int(qs[good[-1]]), float(strength[good[-1]])) if len(good) else (1, 0.0)


def _dct_consistency(flat_sample, c_full, min_support, thr_q2, thr_q3, min_den):
    nby, nbx = c_full.shape[:2]
    table = {}
    for u in range(8):
        for v in range(8):
            if u or v:
                q, _ = best_q(flat_sample[:, u, v], min_support=min_support,
                              thr_q2=thr_q2, thr_q3=thr_q3)
                if q >= 2:
                    table[(u, v)] = q
    num = np.zeros((nby, nbx), dtype=np.float32)
    den = np.zeros((nby, nbx), dtype=np.float32)
    for (u, v), q in table.items():
        x = c_full[:, :, u, v]
        informative = np.abs(x) > 0.5 * q
        num += np.where(informative, np.cos((2.0 * np.pi) * x / q), 0.0)
        den += informative
    textured = den >= min_den
    consistency = np.where(textured, num / np.maximum(den, 1.0), 0.0)
    return consistency, den, textured, len(table)


def _find_bgrad_offset(y):
    sub = y[:min(y.shape[0], 1024), :min(y.shape[1], 1024)]
    dy = np.abs(np.diff(sub, axis=0))
    dx = np.abs(np.diff(sub, axis=1))
    dy_m = np.array([dy[k::8, :].mean() for k in range(8)])
    dx_m = np.array([dx[:, k::8].mean() for k in range(8)])
    oy = (int(np.argmax(dy_m)) + 1) % 8
    ox = (int(np.argmax(dx_m)) + 1) % 8
    strength = float(0.5 * (dy_m.max() / max(float(np.median(dy_m)), 1e-6) +
                            dx_m.max() / max(float(np.median(dx_m)), 1e-6)))
    return oy, ox, strength


def _downsample_2x(plane, py, px):
    h = ((plane.shape[0] - py) // 2) * 2
    w = ((plane.shape[1] - px) // 2) * 2
    return plane[py:py + h, px:px + w].reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))


def _sub420_map(cb, cr, oy, ox, nby, nbx):
    cb_b = cb[oy:oy + nby * 8, ox:ox + nbx * 8].reshape(nby, 8, nbx, 8).transpose(0, 2, 1, 3)
    cr_b = cr[oy:oy + nby * 8, ox:ox + nbx * 8].reshape(nby, 8, nbx, 8).transpose(0, 2, 1, 3)

    v_al_cb = cb_b.reshape(nby, nbx, 4, 2, 4, 2).var(axis=(3, 5)).mean(axis=(2, 3))
    v_al_cr = cr_b.reshape(nby, nbx, 4, 2, 4, 2).var(axis=(3, 5)).mean(axis=(2, 3))
    v_aligned = 0.5 * (v_al_cb + v_al_cr)

    v_sh_cb = cb_b[:, :, 1:7, 1:7].reshape(nby, nbx, 3, 2, 3, 2).var(axis=(3, 5)).mean(axis=(2, 3))
    v_sh_cr = cr_b[:, :, 1:7, 1:7].reshape(nby, nbx, 3, 2, 3, 2).var(axis=(3, 5)).mean(axis=(2, 3))
    v_shifted = 0.5 * (v_sh_cb + v_sh_cr)

    score = (v_shifted - v_aligned) / (v_shifted + v_aligned + 0.1)
    return np.clip(score, -1.0, 1.0)


def _bgrad_map(y, oy, ox, nby, nbx):
    y_crop = y[oy:oy + nby * 8, ox:ox + nbx * 8]
    y_blk = y_crop.reshape(nby, 8, nbx, 8).transpose(0, 2, 1, 3)
    h_int = np.abs(np.diff(y_blk, axis=3)).mean(axis=(2, 3))
    v_int = np.abs(np.diff(y_blk, axis=2)).mean(axis=(2, 3))
    g_interior = 0.5 * (h_int + v_int)

    left_b = np.empty((nby, nbx), dtype=np.float32)
    if ox > 0:
        left_diff = np.abs(y[oy:oy + nby * 8, ox:ox + nbx * 8:8] -
                           y[oy:oy + nby * 8, ox - 1:ox + nbx * 8 - 1:8])
        left_b = left_diff.reshape(nby, 8, nbx).mean(axis=1)
    elif nbx > 1:
        left_diff = np.abs(y_crop[:, 8::8] - y_crop[:, 7:-1:8])
        left_b[:, 1:] = left_diff.reshape(nby, 8, nbx - 1).mean(axis=1)
        left_b[:, 0] = left_b[:, 1]
    else:
        left_b.fill(0.0)

    top_b = np.empty((nby, nbx), dtype=np.float32)
    if oy > 0:
        top_diff = np.abs(y[oy:oy + nby * 8:8, ox:ox + nbx * 8] -
                          y[oy - 1:oy + nby * 8 - 1:8, ox:ox + nbx * 8])
        top_b = top_diff.reshape(nby, nbx, 8).mean(axis=2)
    elif nby > 1:
        top_diff = np.abs(y_crop[8::8, :] - y_crop[7:-1:8, :])
        top_b[1:, :] = top_diff.reshape(nby - 1, nbx, 8).mean(axis=2)
        top_b[0, :] = top_b[1, :]
    else:
        top_b.fill(0.0)

    g_border = 0.5 * (left_b + top_b)
    ratio = (g_border - g_interior) / (g_border + g_interior + 0.5)
    return np.clip(ratio, -1.0, 1.0)


def _chroma_dct(cb_plane, cr_plane, oy, ox, rng):
    ccb = block_dct(cb_plane, oy, ox)
    ccr = block_dct(cr_plane, oy, ox)
    nby, nbx = ccb.shape[:2]
    if nby == 0 or nbx == 0:
        return None, 0.0, 0
    flat_cb = ccb.reshape(-1, 8, 8)
    flat_cr = ccr.reshape(-1, 8, 8)
    idx_c = rng.permutation(len(flat_cb))[:12000]
    table_cb, table_cr = {}, {}
    for u, v in CHROMA_GRID_COEFS:
        q1, _ = best_q(flat_cb[idx_c, u, v], min_support=15, thr_q2=0.50, thr_q3=0.50)
        if q1 >= 2:
            table_cb[(u, v)] = q1
        q2, _ = best_q(flat_cr[idx_c, u, v], min_support=15, thr_q2=0.50, thr_q3=0.50)
        if q2 >= 2:
            table_cr[(u, v)] = q2
    if len(table_cb) + len(table_cr) < 2:
        return None, 0.0, 0
    for u in range(8):
        for v in range(8):
            if (u or v) and (u, v) not in CHROMA_GRID_COEFS:
                q1, _ = best_q(flat_cb[idx_c, u, v], min_support=15, thr_q2=0.50, thr_q3=0.50)
                if q1 >= 2:
                    table_cb[(u, v)] = q1
                q2, _ = best_q(flat_cr[idx_c, u, v], min_support=15, thr_q2=0.50, thr_q3=0.50)
                if q2 >= 2:
                    table_cr[(u, v)] = q2
    nq_c = len(table_cb) + len(table_cr)
    if nq_c < 3:
        return None, 0.0, 0
    num_c = np.zeros((nby, nbx), dtype=np.float32)
    den_c = np.zeros((nby, nbx), dtype=np.float32)
    for (u, v), q in table_cb.items():
        x = ccb[:, :, u, v]
        inf = np.abs(x) > 0.5 * q
        num_c += np.where(inf, np.cos((2.0 * np.pi) * x / q), 0.0)
        den_c += inf
    for (u, v), q in table_cr.items():
        x = ccr[:, :, u, v]
        inf = np.abs(x) > 0.5 * q
        num_c += np.where(inf, np.cos((2.0 * np.pi) * x / q), 0.0)
        den_c += inf
    tex_c = den_c >= 2
    c_cons = np.where(tex_c, num_c / np.maximum(den_c, 1.0), 0.0)
    c_rel = float((c_cons[tex_c] > 0.4).mean()) if tex_c.any() else 0.0
    return c_cons, c_rel, nq_c


def compute(rgb):
    """Returns (block maps uint8 nby x nbx x 7, info dict)."""
    rgb = rgb.astype(np.float32)
    y = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2] - 128.0
    cb = -0.168736 * rgb[..., 0] - 0.331264 * rgb[..., 1] + 0.5 * rgb[..., 2]
    cr = 0.5 * rgb[..., 0] - 0.418688 * rgb[..., 1] - 0.081312 * rgb[..., 2]
    h, w = y.shape
    if h < 16 or w < 16:
        maps = np.zeros((h // 8, w // 8, CHANNELS), np.uint8)
        maps[..., 0] = 128
        maps[..., 3] = 128
        maps[..., 5] = 128
        maps[..., 6] = 128
        return maps, {"oy": 0, "ox": 0, "ngood_y": 0, "nq_y": 0, "nq_c": 0,
                      "y_reliability": 0.0, "chroma_reliability": 0.0, "bgrad_strength": 1.0}

    oy_bg, ox_bg, bg_strength = _find_bgrad_offset(y)
    qs_grid = QS[:39]  # q in 2..40
    sub_y = y[:min(h, 512) + 8, :min(w, 512) + 8]

    def eval_y_offset(toy, tox):
        c = block_dct(sub_y, toy, tox).reshape(-1, 8, 8)
        sc, st_sum = 0, 0.0
        for u, v in GRID_COEFS:
            q, st = best_q(c[:, u, v], limit=1500, min_support=30, thr_q2=0.65, thr_q3=0.75, qs=qs_grid)
            if q >= 2:
                sc += 1
                st_sum += st
        return sc, st_sum

    sc0, st0 = eval_y_offset(oy_bg, ox_bg)
    if sc0 >= 5:
        ngood_y, oy, ox = sc0, oy_bg, ox_bg
    else:
        best_y = (sc0, oy_bg, ox_bg, st0)
        for coy in range(8):
            for cox in range(8):
                if coy == oy_bg and cox == ox_bg:
                    continue
                sc, st_sum = eval_y_offset(coy, cox)
                if (sc, st_sum) > (best_y[0], best_y[3]):
                    best_y = (sc, coy, cox, st_sum)
        ngood_y, oy, ox, _ = best_y
        if ngood_y < 3:
            oy, ox = oy_bg, ox_bg

    nby, nbx = (h - oy) // 8, (w - ox) // 8
    maps = np.zeros((nby, nbx, CHANNELS), np.uint8)
    maps[..., 0] = 128
    maps[..., 3] = 128
    maps[..., 5] = 128
    maps[..., 6] = 128
    info = {"oy": oy, "ox": ox, "ngood_y": int(ngood_y), "nq_y": 0, "nq_c": 0,
            "y_reliability": 0.0, "chroma_reliability": 0.0, "bgrad_strength": bg_strength}
    if nby == 0 or nbx == 0:
        return maps, info

    sub420 = _sub420_map(cb, cr, oy, ox, nby, nbx)
    bgrad = _bgrad_map(y, oy, ox, nby, nbx)
    maps[..., 5] = np.round((sub420 + 1.0) * 127.5).astype(np.uint8)
    maps[..., 6] = np.round((bgrad + 1.0) * 127.5).astype(np.uint8)

    rng = np.random.default_rng(0)
    if ngood_y >= 3:
        cy_full = block_dct(y, oy, ox)
        flat_y = cy_full.reshape(-1, 8, 8)
        idx_y = rng.permutation(len(flat_y))[:20000]
        y_cons, den_y, tex_y, nq_y = _dct_consistency(
            flat_y[idx_y], cy_full, min_support=30, thr_q2=0.65, thr_q3=0.75, min_den=3
        )
        if nq_y >= 3:
            y_rel = float((y_cons[tex_y] > 0.5).mean()) if tex_y.any() else 0.0
            maps[..., 0] = np.round((y_cons + 1.0) * 127.5).astype(np.uint8)
            maps[..., 1] = np.round(np.minimum(den_y, 16) / 16.0 * 255.0).astype(np.uint8)
            maps[..., 2] = np.uint8(round(y_rel * 255.0))
            info["nq_y"] = int(nq_y)
            info["y_reliability"] = y_rel

    cb2 = _downsample_2x(cb, oy % 2, ox % 2)
    cr2 = _downsample_2x(cr, oy % 2, ox % 2)
    c_cons2, c_rel2, nq_c2 = _chroma_dct(cb2, cr2, (oy // 2) % 8, (ox // 2) % 8, rng)
    if c_cons2 is not None and nq_c2 >= 3:
        c_up = np.repeat(np.repeat(c_cons2, 2, axis=0), 2, axis=1)
        c_grid = np.zeros((nby, nbx), dtype=np.float32)
        mh, mw = min(nby, c_up.shape[0]), min(nbx, c_up.shape[1])
        c_grid[:mh, :mw] = c_up[:mh, :mw]
        maps[..., 3] = np.round((c_grid + 1.0) * 127.5).astype(np.uint8)
        maps[..., 4] = np.uint8(round(c_rel2 * 255.0))
        info["nq_c"] = int(nq_c2)
        info["chroma_reliability"] = c_rel2
    else:
        c_cons1, c_rel1, nq_c1 = _chroma_dct(cb, cr, oy, ox, rng)
        if c_cons1 is not None and nq_c1 >= 3:
            maps[..., 3] = np.round((c_cons1 + 1.0) * 127.5).astype(np.uint8)
            maps[..., 4] = np.uint8(round(c_rel1 * 255.0))
            info["nq_c"] = int(nq_c1)
            info["chroma_reliability"] = c_rel1

    return maps, info


def pixel_maps(blocks, oy, ox, y0, y1, x0, x1):
    """Native-pixel crop [y0:y1, x0:x1] of the block maps (pixels off the grid get neutral)."""
    nby, nbx = blocks.shape[:2]
    if nby == 0 or nbx == 0:
        out = np.zeros((CHANNELS, y1 - y0, x1 - x0), np.uint8)
        out[0] = 128
        out[3] = 128
        out[5] = 128
        out[6] = 128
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
    out[invalid, 3] = 128
    out[invalid, 5] = 128
    out[invalid, 6] = 128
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
        try:
            with np.load(out) as data:
                if "version" in data and int(data["version"]) == VERSION:
                    return None
        except Exception:
            pass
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
    parser.add_argument("--workers", type=int, default=16)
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
    y_traced = sum(s["y_reliability"] > 0.3 for s in stats.values())
    c_traced = sum(s["chroma_reliability"] > 0.3 for s in stats.values())
    bg_traced = sum(s.get("bgrad_strength", 1.0) > 1.03 for s in stats.values())
    any_traced = sum(s["y_reliability"] > 0.3 or s["chroma_reliability"] > 0.3 or s.get("bgrad_strength", 1.0) > 1.03
                     for s in stats.values())
    print(f"done {len(stats)} images: y_rel>0.3={y_traced}, chroma_rel>0.3={c_traced}, "
          f"bgrad>1.03={bg_traced}, any_forensic={any_traced}", flush=True)


if __name__ == "__main__":
    main()
