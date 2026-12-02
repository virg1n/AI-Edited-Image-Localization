"""Write a submission CSV (column-major 1-based RLE) for the test images with one checkpoint."""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from data import decode_rle, encode_rle, read_csv
from native_tiles import scene_thumbnail, tiled_logits
from sam_snap import load_model


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True, help="Package root with test.csv and test/images")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.3)
    parser.add_argument("--tile", type=int, default=0, help="Inference tile (0 = training tile)")
    parser.add_argument("--rows", type=Path, help="CSV with ID,height,width (default sample_submission.csv)")
    parser.add_argument("--images", type=Path, help="Image dir (default <data>/test/images)")
    parser.add_argument("--fallback", action="store_true",
                        help="Replace an empty mask by pixels >= half the image's max probability")
    parser.add_argument("--jpeg-maps", type=Path,
                        help="Precomputed jpeg_maps.py directory (default: the training one)")
    parser.add_argument("--vae-checkpoint", help="Override the VAE weights location saved in the model")
    args = parser.parse_args()

    device = torch.device("cuda")
    model, config = load_model(args.checkpoint, device)
    vae = None
    if config.get("vae_maps"):
        from native_vae import NativeVae, map_pixels
        settings = config["vae_maps"]
        vae = NativeVae(args.vae_checkpoint or settings["checkpoint"], settings["tile"],
                        settings["overlap"], device)
    size = args.tile or config["native_tiles"]["size"]
    overlap = size // 4
    rows = read_csv(args.rows or args.data / "sample_submission.csv")
    images = args.images or args.data / "test" / "images"
    out, start = [], time.monotonic()
    for index, row in enumerate(rows, start=1):
        height, width = int(row["height"]), int(row["width"])
        with Image.open(images / f"{row['ID']}.webp") as opened:
            image = opened.convert("RGB")
        if image.size != (width, height):
            raise ValueError(f"{row['ID']}: image {image.size} != csv {(width, height)}")
        rgb = torch.from_numpy(np.array(image)).permute(2, 0, 1)
        if config.get("jpeg_maps"):
            import jpeg_maps
            cached = jpeg_maps.load(args.jpeg_maps or config["jpeg_maps"], row["ID"], (height, width))
            if cached is not None:
                blocks, oy, ox = cached
            else:  # unseen image (e.g. the TA-held test set): compute on the fly
                blocks, info = jpeg_maps.compute(np.array(image))
                oy, ox = info["oy"], info["ox"]
            rgb = torch.cat((rgb, torch.from_numpy(
                jpeg_maps.pixel_maps(blocks, oy, ox, 0, height, 0, width))))
        if vae is not None:
            error = vae(rgb[:3])
            rgb = torch.cat((rgb, torch.from_numpy(map_pixels(error, 0, height, 0, width))[None]))
        rgb = rgb[None].to(device)
        scene = None
        if config.get("context_size"):
            scene = scene_thumbnail(image, config["context_size"])[None].to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            logits = tiled_logits(model, rgb, size, overlap, 1 if vae is not None else 3, scene=scene)
        probabilities = logits[0, 0].float().sigmoid()
        mask = probabilities >= args.threshold
        if args.fallback and not mask.any():  # off by default: empty may be a clean image
            mask = probabilities >= probabilities.max() * 0.5
            print(f"{row['ID']}: empty at {args.threshold}, fallback max={probabilities.max():.3f} "
                  f"area={mask.float().mean():.4f}", flush=True)
        mask = mask.cpu().numpy()
        annotation = encode_rle(mask)
        assert np.array_equal(decode_rle(annotation, height, width), mask.astype(np.uint8))
        out.append({"ID": row["ID"], "Predicted": annotation})
        if index % 50 == 0 or index == len(rows):
            print(f"{index}/{len(rows)} {time.monotonic() - start:.0f}s", flush=True)
    with args.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["ID", "Predicted"])
        writer.writeheader()
        writer.writerows(out)
    areas = [len(r["Predicted"]) > 0 for r in out]
    print(f"wrote {args.output}: {len(out)} rows, {sum(areas)} non-empty masks", flush=True)


if __name__ == "__main__":
    main()
