"""Cache Stable Diffusion 1.5 reconstruction and one-step denoising errors."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F


SD_CHECKPOINT = "stable-diffusion-v1-5/stable-diffusion-v1-5"


def split_hash(cache):
    return hashlib.sha256((cache / "split.json").read_bytes()).hexdigest()


def open_maps(destination, cache, image_count, size):
    metadata = json.loads((destination / "metadata.json").read_text(encoding="utf-8"))
    if metadata["version"] != 1 or metadata["split_sha256"] != split_hash(cache):
        raise ValueError(f"{destination} does not match dataset cache {cache}")
    path = destination / "features.npy"
    maps = np.load(path, mmap_mode="r")
    if maps.shape != (image_count, 2, size // 4, size // 4) or maps.dtype != np.float16:
        raise ValueError(f"Unexpected map shape or dtype in {path}")
    return path, metadata


class DiffusionErrors:
    def __init__(self, checkpoint, timestep, device):
        from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
        from transformers import CLIPTextModel, CLIPTokenizer

        weights = {"torch_dtype": torch.float16, "variant": "fp16", "use_safetensors": True}
        self.vae = AutoencoderKL.from_pretrained(checkpoint, subfolder="vae", **weights)
        self.vae.to(device).eval()
        self.denoiser = UNet2DConditionModel.from_pretrained(checkpoint, subfolder="unet", **weights)
        self.denoiser.to(device).eval()
        scheduler = DDPMScheduler.from_pretrained(checkpoint, subfolder="scheduler")
        if scheduler.config.prediction_type != "epsilon":
            raise ValueError("This map extractor expects an epsilon-prediction denoiser")
        if not 0 <= timestep < len(scheduler.alphas_cumprod):
            raise ValueError(f"Invalid timestep {timestep}")
        self.alpha = float(scheduler.alphas_cumprod[timestep])
        self.timestep = timestep
        tokenizer = CLIPTokenizer.from_pretrained(checkpoint, subfolder="tokenizer")
        text_encoder = CLIPTextModel.from_pretrained(
            checkpoint, subfolder="text_encoder", dtype=torch.float16,
            variant="fp16", use_safetensors=True,
        ).to(device).eval()
        tokens = tokenizer(
            "a photo", padding="max_length", max_length=tokenizer.model_max_length,
            truncation=True, return_tensors="pt",
        )
        with torch.inference_mode():
            self.conditioning = text_encoder(tokens.input_ids.to(device))[0]

    @torch.inference_mode()
    def __call__(self, images, noise):
        # VAE inputs are BCHW in [-1, 1]. Both maps share the same VAE encoding.
        latent = self.vae.encode(images).latent_dist.mode()
        reconstruction = self.vae.decode(latent).sample.float().clamp(-1, 1)
        target_size = (images.shape[-2] // 4, images.shape[-1] // 4)
        vae_error = (reconstruction - images.float()).abs().mean(1, keepdim=True) * 0.5
        vae_error = F.avg_pool2d(vae_error, kernel_size=4) * 8

        scaled = latent.float() * self.vae.config.scaling_factor
        noisy = scaled * self.alpha**0.5 + noise * (1 - self.alpha)**0.5
        predicted = self.denoiser(
            noisy.to(latent.dtype), self.timestep,
            encoder_hidden_states=self.conditioning.expand(images.size(0), -1, -1),
        ).sample
        error = (predicted.float() - noise).square().mean(1, keepdim=True).log1p()
        denoising_error = F.interpolate(error, size=target_size, mode="bilinear", align_corners=False)
        return torch.cat((vae_error, denoising_error), dim=1)


def write_maps(args, destination, images, rank, world_size, device):
    start = len(images) * rank // world_size
    end = len(images) * (rank + 1) // world_size
    output = np.load(destination / "features.npy", mmap_mode="r+")
    extractor = DiffusionErrors(args.checkpoint, args.timestep, device)
    size = images.shape[1]
    for position in range(start, end, args.batch_size):
        stop = min(position + args.batch_size, end)
        batch = torch.from_numpy(images[position:stop].copy()).permute(0, 3, 1, 2)
        pixels = batch.to(device, dtype=torch.float16).div_(127.5).sub_(1)
        # Seed per cached image so the result does not depend on batching or GPU count.
        noise = torch.stack([
            torch.randn((4, size // 8, size // 8),
                        generator=torch.Generator().manual_seed(args.seed + index))
            for index in range(position, stop)
        ]).to(device)
        features = extractor(pixels, noise).to(dtype=torch.float16).cpu().numpy()
        if not np.isfinite(features).all():
            raise RuntimeError(f"Non-finite diffusion maps for cache positions {position}:{stop}")
        output[position:stop] = features
    output.flush()
    print(f"GPU {rank}: extracted {end - start} images", flush=True)


def run(args):
    images = np.load(args.cache / "images.npy", mmap_mode="r")
    size = images.shape[1]
    if size % 32 or images.shape[2:] != (size, 3):
        raise ValueError("Diffusion maps require square RGB images with size divisible by 32")
    if args.batch_size < 1:
        raise ValueError("Batch size must be positive")
    metadata = {
        "version": 1, "split_sha256": split_hash(args.cache), "checkpoint": args.checkpoint,
        "size": size, "timestep": args.timestep, "prompt": "a photo", "seed": args.seed,
    }
    if args.output.exists():
        _, existing = open_maps(args.output, args.cache, len(images), size)
        if existing != metadata:
            raise ValueError(f"{args.output} contains maps for different settings")
        print(f"Using existing maps {args.output}", flush=True)
        return

    rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    backend = os.environ.get("DISTRIBUTED_BACKEND", "nccl")
    if world_size > 1:
        options = {"device_id": device} if backend == "nccl" else {}
        dist.init_process_group(backend=backend, **options)
    staging = None
    try:
        started = time.monotonic()
        shared = [None]
        if rank == 0:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            staging = TemporaryDirectory(prefix=".diffusion-", dir=args.output.parent)
            directory = Path(staging.name) / "maps"
            directory.mkdir()
            array = np.lib.format.open_memmap(
                directory / "features.npy", mode="w+", dtype=np.float16,
                shape=(len(images), 2, size // 4, size // 4),
            )
            del array
            shared[0] = str(directory.resolve())
        if world_size > 1:
            dist.broadcast_object_list(shared, src=0, device=device if backend == "nccl" else None)
        directory = Path(shared[0])
        write_maps(args, directory, images, rank, world_size, device)
        if world_size > 1:
            dist.barrier()
        if rank == 0:
            seconds = time.monotonic() - started
            (directory / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            directory.rename(args.output)
            print(f"Cached {len(images)} images in {seconds:.1f} s "
                  f"({len(images) / seconds:.1f} images/s for both maps)", flush=True)
    finally:
        if world_size > 1:
            dist.destroy_process_group()
        if staging is not None:
            staging.cleanup()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=4487)
    parser.add_argument("--checkpoint", default=SD_CHECKPOINT)
    parser.add_argument("--timestep", type=int, default=200)
    run(parser.parse_args())
