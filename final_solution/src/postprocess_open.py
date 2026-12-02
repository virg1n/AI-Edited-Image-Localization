"""Morphological opening of a submission's masks (optional last step).

The organisers' labels are the pasted region grown by a fixed ~8 px disk, so a real label does not change
under an opening with a smaller disk. Opening the refined masks with radius 4 removes specks and thin spikes
that such a label cannot have: +0.0002 on the 500-image validation split (both halves), no gain on the
base model's masks, and radius >= 8 hurts.

    python postprocess_open.py --submission in.csv --rows test.csv --output out.csv --radius 4
"""
import argparse
import csv
import sys

import cv2
import numpy as np

from data import decode_rle, encode_rle

csv.field_size_limit(sys.maxsize)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--submission", required=True, help="CSV with ID,Predicted (column-major 1-based RLE)")
    parser.add_argument("--rows", required=True, help="CSV with ID,height,width (test.csv)")
    parser.add_argument("--output", required=True)
    parser.add_argument("--radius", type=int, default=4)
    args = parser.parse_args()
    sizes = {r["ID"]: (int(r["height"]), int(r["width"])) for r in csv.DictReader(open(args.rows))}
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * args.radius + 1, 2 * args.radius + 1))
    rows, changed = [], 0
    for r in csv.DictReader(open(args.submission)):
        mask = decode_rle(r["Predicted"], *sizes[r["ID"]]).astype(np.uint8)
        opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        if not opened.any():  # every test image contains an edit: never submit an empty mask
            opened = mask
        changed += bool((opened != mask).any())
        rows.append({"ID": r["ID"], "Predicted": encode_rle(opened.astype(bool))})
    with open(args.output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["ID", "Predicted"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {args.output}: {len(rows)} rows, {changed} changed")


if __name__ == "__main__":
    main()
