"""Verify completion and tabulate the three local validation runs."""

import argparse
import csv
import json
from pathlib import Path


def compare(root, epochs):
    variants = ("segformer-rgb", "segformer-vae", "segformer-diffusion")
    rows = []
    reference = None
    for variant in variants:
        directory = root / variant
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        history = json.loads((directory / "history.json").read_text(encoding="utf-8"))
        comparable = tuple(config[key] for key in (
            "size", "epochs", "batch_size", "seed", "learning_rate", "fp16_amp", "world_size",
            "split_sha256", "segformer_checkpoint",
        ))
        if reference is None:
            reference = comparable
        if comparable != reference:
            raise ValueError(f"{directory} used different training settings or validation IDs")
        if config["variant"] != variant or [row["epoch"] for row in history] != list(range(1, epochs + 1)):
            raise ValueError(f"Incomplete or unexpected training history in {directory}")
        if not (directory / "model.pth").is_file():
            raise ValueError(f"Missing best checkpoint in {directory}")
        best = max(history, key=lambda row: row["score"])
        groups = best["groups"]
        rows.append({
            "variant": variant, "epoch": best["epoch"], "threshold": best["threshold"],
            "score": best["score"], "miou": best["miou"], "mrecall": best["mrecall"],
            "clean_n": groups["clean"]["count"], "clean_score": groups["clean"]["score"],
            "small_n": groups["small"]["count"], "small_score": groups["small"]["score"],
            "elapsed_s": round(sum(row["seconds"] for row in history), 2),
            "validation_s_at_best_epoch": best["validation_seconds"],
        })
    output = root / "comparison.csv"
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(f'{row["variant"]:22} score={row["score"]:.5f} '
              f'mIoU={row["miou"]:.5f} mRecall={row["mrecall"]:.5f} '
              f'epoch={row["epoch"]} t={row["threshold"]:.2f}')
    print(f"Saved {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("epochs", type=int)
    args = parser.parse_args()
    compare(args.run_directory, args.epochs)
