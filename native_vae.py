"""Cache native-pixel Stable Diffusion VAE reconstruction errors at stride four."""

import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from diffusion_maps import SD_CHECKPOINT
from native_tiles import native_examples


STRIDE = 4


def map_settings(directory):
    settings = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    if settings["version"] != 1:
        raise ValueError(f"Unsupported VAE map format in {directory}")
    return settings


def load_map(directory, image_id, height, width):
    with Image.open(directory / f"{image_id}.png") as image:
        expected = ((width + 3) // STRIDE, (height + 3) // STRIDE)
        if image.mode != "L" or image.size != expected:
            raise ValueError(f"Unexpected VAE map dimensions or mode for {image_id}")
        return image.copy()


def map_pixels(image, y0, y1, x0, x1):
    """Interpolate a crop at native spacing in the same coordinates as the RGB."""
    box = tuple(value / STRIDE for value in (x0, y0, x1, y1))
    return np.array(image.resize((x1 - x0, y1 - y0), Image.Resampling.BILINEAR, box=box))


def vae_starts(length, tile, overlap):
    # Space tiles evenly so a small remainder cannot introduce a nearly duplicate tile.
    extent = length - tile
    if extent == 0:
        return [0]
    gaps = (extent + tile - overlap - 1) // (tile - overlap)
    return [(extent // 8 * index // gaps) * 8 for index in range(gaps + 1)]


class NativeVae:
    def __init__(self, checkpoint, tile, overlap, device):
        from diffusers import AutoencoderKL

        if tile < 32 or tile % 8 or overlap < 0 or overlap >= tile or overlap % 8:
            raise ValueError("VAE tile size and overlap must be multiples of eight, with overlap < tile")
        self.tile, self.overlap, self.device = tile, overlap, device
        self.dtype = torch.float16 if device.type == "cuda" else torch.float32
        variant = "fp16" if device.type == "cuda" else None
        self.model = AutoencoderKL.from_pretrained(
            checkpoint, subfolder="vae", torch_dtype=self.dtype,
            variant=variant, use_safetensors=True,
        ).to(device, memory_format=torch.channels_last).eval().requires_grad_(False)

    @torch.inference_mode()
    def __call__(self, rgb):
        _, height, width = rgb.shape
        padded_height, padded_width = ((value + 7) // 8 * 8 for value in (height, width))
        rgb = F.pad(rgb[None].to(self.device),
                    (0, padded_width - width, 0, padded_height - height), mode="replicate")
        tile_h, tile_w = min(self.tile, padded_height), min(self.tile, padded_width)
        ys = vae_starts(padded_height, tile_h, self.overlap)
        xs = vae_starts(padded_width, tile_w, self.overlap)
        hann_y = torch.hann_window(tile_h // STRIDE, periodic=False, device=self.device).clamp_min(0.05)
        hann_x = torch.hann_window(tile_w // STRIDE, periodic=False, device=self.device).clamp_min(0.05)
        weights = hann_y[:, None] * hann_x[None, :]
        total = torch.zeros((padded_height // STRIDE, padded_width // STRIDE), device=self.device)
        coverage = torch.zeros_like(total)
        for y in ys:
            for x in xs:
                tile = rgb[:, :, y:y + tile_h, x:x + tile_w].to(
                    self.device, dtype=self.dtype, memory_format=torch.channels_last,
                ).div_(127.5).sub_(1)
                latent = self.model.encode(tile).latent_dist.mode()
                recon = self.model.decode(latent).sample.float().clamp(-1, 1)
                error = (recon - tile.float()).abs().mean(1, keepdim=True) * 0.5
                error = F.avg_pool2d(error, kernel_size=STRIDE)[0, 0]
                window = np.s_[y // STRIDE:(y + tile_h) // STRIDE, x // STRIDE:(x + tile_w) // STRIDE]
                total[window] += error * weights
                coverage[window] += weights
        error = (total / coverage)[:(height + 3) // STRIDE, :(width + 3) // STRIDE]
        if not torch.isfinite(error).all():
            raise RuntimeError("VAE reconstruction produced non-finite error values")
        return Image.fromarray((error * 255).round().clamp(0, 255).byte().cpu().numpy())


def save_image(image, destination):
    with NamedTemporaryFile(dir=destination.parent, suffix=".tmp", delete=False) as file:
        temporary = Path(file.name)
    try:
        image.save(temporary, format="PNG")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", default=SD_CHECKPOINT)
    parser.add_argument("--tile", type=int, default=512)
    parser.add_argument("--overlap", type=int, default=64)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = True
    # Tiles have several input shapes and selecting kernels per shape is expensive.
    torch.backends.cudnn.benchmark = False
    train, val = native_examples(args.data, args.split)
    args.output.mkdir(parents=True, exist_ok=True)
    settings = {"version": 1, "checkpoint": args.checkpoint, "tile": args.tile,
                "overlap": args.overlap,
                "csv_sha256": json.loads(args.split.read_text(encoding="utf-8"))["csv_sha256"]}
    metadata = args.output / "metadata.json"
    if metadata.exists():
        if settings != map_settings(args.output):
            raise ValueError(f"VAE cache settings differ from {metadata}")
    else:
        metadata.write_text(json.dumps(settings, indent=2), encoding="utf-8")
    pending = [example for example in train + val
               if not (args.output / (example[0].stem + ".png")).is_file()]
    if not pending:
        print("All VAE maps are cached", flush=True)
        return
    model = NativeVae(args.checkpoint, args.tile, args.overlap, torch.device("cuda"))
    start = time.monotonic()
    for index, (path, height, width, _) in enumerate(pending, start=1):
        with Image.open(path) as image:
            if image.size != (width, height):
                raise ValueError(f"Unexpected dimensions in {path}")
            rgb = torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1)
        save_image(model(rgb), args.output / (path.stem + ".png"))
        if index == 1 or index % 20 == 0 or index == len(pending):
            peak = torch.cuda.max_memory_allocated() / 2**30
            print(f"VAE {index}/{len(pending)} | {time.monotonic() - start:.1f}s | peak {peak:.2f} GiB",
                  flush=True)


if __name__ == "__main__":
    main()
