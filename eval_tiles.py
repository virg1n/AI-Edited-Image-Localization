"""Score one checkpoint on the validation split with different inference tile sizes."""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from native_tiles import NativeTiles, native_examples
from sam_snap import load_model
from train import validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True, help="Cache dir with split.json")
    parser.add_argument("--tiles", type=int, nargs="+", default=[1024, 1280, 1536])
    parser.add_argument("--vae-maps", type=Path, help="Precomputed native VAE maps for the split")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cuda")
    model, config = load_model(args.checkpoint, device)
    if bool(config.get("vae_maps")) != (args.vae_maps is not None):
        raise ValueError("--vae-maps is required only for checkpoints trained with VAE maps")
    if args.vae_maps is not None:
        from native_vae import map_settings
        if map_settings(args.vae_maps) != config["vae_maps"]:
            raise ValueError("VAE cache settings differ from the checkpoint")
    _, val = native_examples(args.data, args.split / "split.json")
    loader = DataLoader(NativeTiles(val, config["native_tiles"]["size"], False,
                                    config.get("context_size", 0), vae_dir=args.vae_maps),
                        batch_size=1, num_workers=3, pin_memory=True)
    results = {}
    for size in args.tiles:
        overlap = size // 4
        batch = 1 if args.vae_maps is not None else max(1, 3 * (1024 * 1024) // (size * size))
        _, best, sweep = validate(model, loader, device, True, report_groups=True,
                                  tiles=(size, overlap, batch))
        results[size] = {"best": best, "sweep": sweep}
        print(json.dumps({"tile": size, "overlap": overlap, "score": round(best["score"], 5),
                          "threshold": best["threshold"], "miou": round(best["miou"], 5),
                          "mrecall": round(best["mrecall"], 5),
                          "small": round(best["groups"]["small"]["score"], 5)}), flush=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
