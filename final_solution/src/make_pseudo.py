"""Teacher probability PNGs (dump_probs.py) -> pseudo masks (0/1/255) and a submission CSV.

Pseudo mask: 1 where p >= --high, 0 where p < --low, 255 (ignored in the loss) in between.
Submission: p >= --threshold; an empty mask is replaced by the full image (all test
images contain an edit).
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image

from data import decode_rle, encode_rle, read_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probs", type=Path, required=True)
    parser.add_argument("--rows", type=Path, required=True, help="test.csv (ID,height,width)")
    parser.add_argument("--masks", type=Path, required=True)
    parser.add_argument("--submission", type=Path, required=True)
    parser.add_argument("--low", type=float, default=0.15)
    parser.add_argument("--high", type=float, default=0.6)
    parser.add_argument("--threshold", type=float, default=0.3)
    args = parser.parse_args()
    args.masks.mkdir(parents=True, exist_ok=True)
    out, ignored, skipped, filled = [], [], 0, 0
    for row in read_csv(args.rows):
        image_id, height, width = row["ID"], int(row["height"]), int(row["width"])
        with Image.open(args.probs / f"{image_id}.png") as image:
            p = np.array(image).astype(np.float32) / 255
        if p.shape != (height, width):
            raise ValueError(f"{image_id}: probabilities {p.shape} != {(height, width)}")
        mask = p >= args.threshold
        if not mask.any():
            mask[:] = True
            filled += 1
        annotation = encode_rle(mask)
        assert np.array_equal(decode_rle(annotation, height, width), mask.astype(np.uint8))
        out.append({"ID": image_id, "Predicted": annotation})
        label = np.full(p.shape, 255, np.uint8)
        label[p < args.low] = 0
        label[p >= args.high] = 1
        if not (label == 1).any():
            skipped += 1  # no confident edit: not used as a pseudo label
            continue
        ignored.append(float((label == 255).mean()))
        Image.fromarray(label).save(args.masks / f"{image_id}.png")
    with args.submission.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["ID", "Predicted"])
        writer.writeheader()
        writer.writerows(out)
    print(f"submission {args.submission}: {len(out)} rows, {filled} empty -> full image")
    print(f"pseudo masks: {len(ignored)} written, {skipped} skipped (no p >= {args.high}); "
          f"ignored share median {np.median(ignored):.4f}, mean {np.mean(ignored):.4f}")


if __name__ == "__main__":
    main()
