"""Average sigmoid probabilities of one or more checkpoints with configurable tile overlap
and optional h-flip TTA, saved per image as 8-bit PNG (value = round(255 * p)).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from data import read_csv
from native_tiles import tiled_logits
from sam_snap import load_model


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--rows", type=Path, required=True, help="CSV with an ID column")
    parser.add_argument("--ids", type=Path, help="Optional text/JSON list restricting the IDs")
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tile", type=int, default=0, help="0 = each checkpoint's training tile")
    parser.add_argument("--overlap-frac", type=float, default=0.5, help="tile overlap fraction (default 0.5)")
    parser.add_argument("--batch-size", type=int, default=3)
    parser.add_argument("--flip", action="store_true")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()

    if not 0.0 <= args.overlap_frac < 1.0:
        raise ValueError("--overlap-frac must be in [0, 1)")

    device = torch.device("cuda")
    models = [load_model(path, device) for path in args.checkpoints]
    for _, config in models:
        if config.get("jpeg_maps") or config.get("context_size"):
            raise ValueError("dump_probs_v2 supports plain SegFormer + Ma checkpoints")
    ids = [row["ID"] for row in read_csv(args.rows)]
    if args.ids:
        text = args.ids.read_text()
        wanted = set(json.loads(text)) if text.lstrip().startswith("[") else set(text.split())
        ids = [i for i in ids if i in wanted]
    ids = ids[args.shard::args.shards]
    args.output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    for index, image_id in enumerate(ids, 1):
        out = args.output / f"{image_id}.png"
        if out.exists():
            continue
        with Image.open(args.images / f"{image_id}.webp") as opened:
            rgb = torch.from_numpy(np.array(opened.convert("RGB"))).permute(2, 0, 1)[None].to(device)
        total = torch.zeros(rgb.shape[-2:], device=device)
        passes = 0
        for model, config in models:
            size = args.tile or config["native_tiles"]["size"]
            overlap = int(round(size * args.overlap_frac))
            views = (False, True) if args.flip else (False,)
            for flip in views:
                pixels = rgb.flip(-1) if flip else rgb
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    logits = tiled_logits(model, pixels, size, overlap, args.batch_size)
                probabilities = logits[0, 0].float().sigmoid()
                total += probabilities.flip(-1) if flip else probabilities
                passes += 1
        mean = (total / passes * 255).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
        temporary = out.with_suffix(".tmp.png")
        Image.fromarray(mean).save(temporary)
        temporary.replace(out)
        if index % 25 == 0 or index == len(ids):
            print(f"shard {args.shard}: {index}/{len(ids)} {time.monotonic() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
