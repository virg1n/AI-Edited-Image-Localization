"""Run Step1X-Edit (FP8 weights, v1.0) on a V100: edits for synth_edits.py.

V100 has no fast bf16 and no flash-attn, so: attention mode "torch" (SDPA), the DiT computes in fp16 with
ComfyUI-style clamping of block outputs (Flux-type DiTs overflow fp16 otherwise), Qwen2.5-VL stays in bf16
(one forward per image). xfuser (multi-GPU only) is stubbed out. Expects the repo clone patched by
step1x_patch.sh (STEP1X_DTYPE replaces the hard-coded bf16 compute dtype).

Input: --pairs JSONL with {"id", "prompt"}; originals/<id>.jpg under --root. Output: edited/<id>.png.
"""
import argparse
import importlib.abc
import importlib.machinery
import json
import os
import sys
import time
from pathlib import Path
from unittest import mock


class _StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Import any xfuser.* module as a MagicMock (only needed for multi-GPU parallel inference)."""

    def find_spec(self, name, path, target=None):
        if name == "xfuser" or name.startswith("xfuser."):
            return importlib.machinery.ModuleSpec(name, self, is_package=True)
        return None

    def create_module(self, spec):
        module = mock.MagicMock()
        module.__path__ = []
        module.__spec__ = spec
        return module

    def exec_module(self, module):
        pass


def quota_free_gb():
    """Free space under the user's /public quota (NFS quota is invisible to statvfs); inf if unknown."""
    import subprocess
    try:
        lines = subprocess.run(["quota", "-w"], capture_output=True, text=True, timeout=30).stdout.splitlines()
        for line in lines:
            parts = line.split()
            if parts and "condor_pub" in parts[0] and len(parts) >= 3:
                used, limit = int(parts[1].rstrip("*")), int(parts[2])
                return (limit - used) / 1024 ** 2  # quota reports 1 KiB blocks
    except Exception:
        pass
    return float("inf")


def clamp_hook(_module, _inputs, output):
    import torch

    def fix(t):
        if isinstance(t, torch.Tensor) and t.dtype == torch.float16:
            return torch.nan_to_num(t, nan=0.0, posinf=65504.0, neginf=-65504.0).clamp_(-65504.0, 65504.0)
        return t

    if isinstance(output, tuple):
        return tuple(fix(t) for t in output)
    return fix(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True,
                        help="dir with vae.safetensors, step1x-edit-i1258.safetensors, Qwen2.5-VL-7B-Instruct/")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--size-level", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--cfg", type=float, default=6.0)
    parser.add_argument("--seed", type=int, default=4487)
    parser.add_argument("--offload", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--hours", type=float, default=1e6, help="stop starting new edits after this long")
    parser.add_argument("--min-free-gb", type=float, default=4.0, help="stop when the disk quota gets this low")
    args = parser.parse_args()

    os.environ.setdefault("STEP1X_DTYPE", "float16")
    sys.meta_path.insert(0, _StubFinder())
    sys.path.insert(0, str(args.repo))
    import torch
    from PIL import Image
    import inference  # the patched repo module

    generator = inference.ImageGenerator(
        ae_path=str(args.weights / "vae.safetensors"),
        dit_path=str(args.weights / "step1x-edit-i1258.safetensors"),
        qwen2vl_model_path=str(args.weights / "Qwen2.5-VL-7B-Instruct"),
        max_length=640, dtype=torch.bfloat16, quantized=True, offload=args.offload, mode="torch", version="v1.0")
    # no autocast weight cache (it would keep an fp16 copy of the whole DiT), free the CPU load copies
    generator.dit.requires_grad_(False)
    generator.ae.requires_grad_(False)
    import gc
    gc.collect()
    blocks = [m for name, m in generator.dit.named_modules() if name.count(".") == 1 and "blocks" in name]
    for block in blocks:
        block.register_forward_hook(clamp_hook)
    print(f"loaded; clamp hooks on {len(blocks)} blocks; dtype {os.environ['STEP1X_DTYPE']}", flush=True)

    out = args.root / "edited"
    out.mkdir(parents=True, exist_ok=True)
    pairs = [json.loads(line) for line in args.pairs.open()]
    pairs = [p for p in pairs if p.get("prompt")][args.shard::args.shards]
    if args.limit:
        pairs = pairs[:args.limit]
    log = (args.root / f"edit-log-{args.shard}.jsonl").open("a")
    deadline = time.monotonic() + args.hours * 3600
    for n, pair in enumerate(pairs, 1):
        target = out / f"{pair['id']}.webp"  # lossless WebP: ~half the size of PNG (tight disk quota)
        if target.exists() or target.with_suffix(".png").exists():
            continue
        if time.monotonic() > deadline:
            print("deadline reached, stopping", flush=True)
            break
        if n % 10 == 1 and quota_free_gb() < args.min_free_gb:
            print(f"quota free {quota_free_gb():.1f} GB < {args.min_free_gb} GB, stopping", flush=True)
            break
        start = time.monotonic()
        with Image.open(args.root / "originals" / f"{pair['id']}.jpg") as opened:
            image = opened.convert("RGB")
        result = generator.generate_image(
            pair["prompt"], negative_prompt="", ref_images=image, num_samples=1, num_steps=args.steps,
            cfg_guidance=args.cfg, seed=args.seed + n, show_progress=False, size_level=args.size_level)[0]
        import numpy as np
        arr = np.asarray(result)
        bad = not np.isfinite(arr).all() or arr.std() < 2  # black/flat frame = fp16 overflow or failure
        tmp = target.with_suffix(".tmp.webp")
        result.save(tmp, format="WEBP", lossless=True, quality=100, method=3)
        tmp.rename(target)
        record = {"id": pair["id"], "seconds": round(time.monotonic() - start, 1), "size": list(result.size),
                  "input_size": list(image.size), "std": float(arr.std()), "bad": bool(bad),
                  "peak_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 1)}
        log.write(json.dumps(record) + "\n")
        log.flush()
        print(f"{n}/{len(pairs)} {record}", flush=True)


if __name__ == "__main__":
    main()
