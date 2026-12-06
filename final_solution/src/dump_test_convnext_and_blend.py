"""Dump ConvNeXt-Base full5000 D4-TTA 50%-overlap test probabilities and blend with SegFormer student-s2."""
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from data import read_csv
from eval_convnext_ensemble import dump_convnext


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--seg-probs", type=Path, required=True)
    p.add_argument("--cnx-probs", type=Path, required=True)
    p.add_argument("--ens-probs", type=Path, required=True)
    p.add_argument("--seg-weight", type=float, default=0.55)
    args = p.parse_args()

    dump_convnext(
        args.checkpoint,
        args.data / "test.csv",
        None,
        args.data / "test" / "images",
        args.cnx_probs,
        tile=1024,
        overlap=512,
        tta=4,
    )

    args.ens_probs.mkdir(parents=True, exist_ok=True)
    rows = read_csv(args.data / "test.csv")
    w = args.seg_weight
    for r in rows:
        image_id = r["ID"]
        ps = cv2.imread(str(args.seg_probs / f"{image_id}.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32)
        pc = cv2.imread(str(args.cnx_probs / f"{image_id}.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32)
        blend = np.clip(np.round(w * ps + (1.0 - w) * pc), 0, 255).astype(np.uint8)
        Image.fromarray(blend).save(args.ens_probs / f"{image_id}.png")
    print(f"Blended {len(rows)} test probs (w_seg={w:.2f}) -> {args.ens_probs}", flush=True)


if __name__ == "__main__":
    main()
