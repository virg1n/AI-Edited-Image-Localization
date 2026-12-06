"""Pixel-exact YCbCr -> RGB conversion lookup table (LUT) forensic cue.

Untouched pixels decoded from a JPEG come from integer (Y, Cb, Cr) in [0..255]^3 mapped
through libjpeg's fixed-point BT.601 YCbCr->RGB transform, which only covers ~25% of
all 256^3 RGB triplets. AI-generated pixels (continuous RGB rounded to uint8) miss the
table ~75% of the time, giving a 1x1 pixel-resolution forensic map in ~2 ms/image.
"""
from pathlib import Path
import numpy as np


def build_lut_libjpeg() -> np.ndarray:
    """Boolean LUT of shape (256, 256, 256): True iff (R, G, B) is reachable via libjpeg jdcolor.c."""
    cb = np.arange(256, dtype=np.int32) - 128
    cr = np.arange(256, dtype=np.int32) - 128

    # libjpeg-turbo jdcolor.c constants (SCALEBITS = 16, ONE_HALF = 32768)
    r_off = (91881 * cr + 32768) >> 16                                # (256,)
    g_off = (-22554 * cb[:, None] - 46802 * cr[None, :] + 32768) >> 16  # (256, 256)
    b_off = (116130 * cb + 32768) >> 16                               # (256,)

    lut = np.zeros((256, 256, 256), dtype=bool)
    for yv in range(256):
        r = np.clip(yv + r_off, 0, 255)   # (256,) over cr
        b = np.clip(yv + b_off, 0, 255)   # (256,) over cb
        g = np.clip(yv + g_off, 0, 255)   # (256, 256) over (cb, cr)
        lut[r[None, :], g, b[:, None]] = True
    return lut


def build_lut_bt601_float() -> np.ndarray:
    """Boolean LUT for standard float BT.601 round(x) YCbCr->RGB."""
    cb = (np.arange(256, dtype=np.float32) - 128.0)[:, None]
    cr = (np.arange(256, dtype=np.float32) - 128.0)[None, :]
    r_off = 1.402 * cr
    g_off = -0.344136 * cb - 0.714136 * cr
    b_off = 1.772 * cb

    lut = np.zeros((256, 256, 256), dtype=bool)
    for yv in range(256):
        r = np.clip(np.rint(yv + r_off), 0, 255).astype(np.int32)
        g = np.clip(np.rint(yv + g_off), 0, 255).astype(np.int32)
        b = np.clip(np.rint(yv + b_off), 0, 255).astype(np.int32)
        lut[r, g, b] = True
    return lut


def get_or_build_lut(cache_path: Path | None = None, mode: str = "libjpeg") -> np.ndarray:
    if cache_path is not None and cache_path.exists():
        return np.load(cache_path)
    lut = build_lut_libjpeg() if mode == "libjpeg" else build_lut_bt601_float()
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_suffix(".tmp.npy")
        np.save(tmp, lut)
        tmp.replace(cache_path)
    return lut


def mismatch_maps(rgb: np.ndarray, lut_lj: np.ndarray, lut_fl: np.ndarray) -> np.ndarray:
    """Return uint8 (2, H, W) maps: 255 if RGB pixel is MISSING from LUT, else 0."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    m1 = (~lut_lj[r, g, b]).astype(np.uint8) * 255
    m2 = (~lut_fl[r, g, b]).astype(np.uint8) * 255
    return np.stack((m1, m2), axis=0)
