"""Side-by-side crops (image | image with mask outline) around the edited region, for eyeballing realism.

Masks: train RLE (train set), a submission CSV (public test predictions) or labels.csv (synthetic set).
"""
import argparse
import csv
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from data import decode_rle

csv.field_size_limit(sys.maxsize)


def crop_pair(image, mask, pad=0.6, size=640):
    ys, xs = np.nonzero(mask)
    h, w = mask.shape
    if len(ys):
        y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
        side = max(y1 - y0, x1 - x0) * (1 + pad) + 64
        cy, cx = (y0 + y1) / 2, (x0 + x1) / 2
        y0, y1 = int(max(0, cy - side / 2)), int(min(h, cy + side / 2))
        x0, x1 = int(max(0, cx - side / 2)), int(min(w, cx + side / 2))
    else:
        y0, y1, x0, x1 = 0, h, 0, w
    crop = image[y0:y1, x0:x1].copy()
    outline = crop.copy()
    contours, _ = cv2.findContours(mask[y0:y1, x0:x1].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(outline, contours, -1, (255, 0, 255), max(2, (x1 - x0) // 300))
    pair = np.concatenate([crop, outline], 1)
    scale = size / max(crop.shape[:2])
    return cv2.resize(pair, (int(pair.shape[1] * scale), int(pair.shape[0] * scale)), interpolation=cv2.INTER_AREA)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--masks", type=Path, required=True, help="CSV with ID and annotation/Predicted (RLE)")
    parser.add_argument("--sizes", type=Path, help="CSV with ID,height,width when --masks lacks them")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--min-area", type=float, default=0.01)
    parser.add_argument("--max-area", type=float, default=0.25)
    args = parser.parse_args()
    rows = list(csv.DictReader(args.masks.open()))
    sizes = {r["ID"]: r for r in csv.DictReader(args.sizes.open())} if args.sizes else {}
    random.Random(args.seed).shuffle(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    made = 0
    for r in rows:
        meta = sizes.get(r["ID"], r)
        h, w = int(meta["height"]), int(meta["width"])
        mask = decode_rle(r.get("annotation") or r.get("Predicted") or "", h, w).astype(bool)
        if not (args.min_area <= mask.mean() <= args.max_area):
            continue
        path = next(p for p in (args.images / f"{r['ID']}{ext}" for ext in (".webp", ".png", ".jpg")) if p.exists())
        image = np.asarray(Image.open(path).convert("RGB"))
        Image.fromarray(crop_pair(image, mask)).save(args.output / f"{r['ID']}.jpg", quality=88)
        made += 1
        if made >= args.count:
            break
    print(f"{made} crops -> {args.output}")


if __name__ == "__main__":
    main()
