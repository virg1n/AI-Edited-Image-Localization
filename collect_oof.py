"""Define two disjoint native SegFormer folds and cache held-out predictions."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from correct_masks import cache_predictions
from diffusion_maps import split_hash
from model import BinarySegFormer
from native_tiles import native_examples


def prepare(original, output):
    split = json.loads(original.read_text())
    ids = np.random.default_rng(4487).permutation(split["train"])
    halves = [sorted(half.tolist()) for half in np.array_split(ids, 2)]
    for fold in range(2):
        withheld = halves[fold]
        training = halves[1 - fold]
        rng = np.random.default_rng(4487 + fold)
        validation = sorted(rng.choice(withheld, 100, replace=False).tolist())
        directory = output / f"fold-{fold}"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "split.json"
        metadata = dict(split, train=training, val=validation, oof=withheld)
        if path.exists() and json.loads(path.read_text()) != metadata:
            raise ValueError(f"Unexpected fold already exists at {path}")
        path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print(f"fold={fold} train={len(training)} val={len(validation)} oof={len(withheld)}", flush=True)


@torch.inference_mode()
def collect(data, fold):
    state = torch.load(fold / "training" / "last.pth", map_location="cpu", weights_only=True)
    config = state["config"]
    if state["epoch"] != config["epochs"] or config["split_sha256"] != split_hash(fold):
        raise ValueError("Expected fixed final epoch checkpoint for this fold")
    split = json.loads((fold / "split.json").read_text())
    if set(split["train"]) & set(split["oof"]):
        raise ValueError("Fold training and OOF IDs overlap")

    # native_examples validates CSV provenance and resolves the supplied IDs.
    # Supply a separate index so the training split used in the checkpoint stays intact.
    index = fold / "oof-index.json"
    index.write_text(json.dumps(dict(split, val=split["oof"])), encoding="utf-8")
    _, examples = native_examples(data, index)
    device = torch.device("cuda")
    torch.set_num_threads(2)
    model = BinarySegFormer(0, config=state["architecture"], use_ma=True)
    model.load_state_dict(state["model"])
    model.to(device, memory_format=torch.channels_last).eval()
    cache = fold / "logits"
    cache.mkdir(exist_ok=True)
    cache_predictions(model, examples, cache, 0, 1, device, config["native_tiles"], compress=True)
    count = sum((cache / f"{image_id}.npz").is_file() for image_id in split["oof"])
    if count != len(examples):
        raise RuntimeError(f"Expected {len(examples)} OOF predictions, found {count}")
    (fold / "complete.json").write_text(json.dumps(dict(count=count, epoch=state["epoch"])),
                                        encoding="utf-8")
    print(f"completed {count} OOF predictions", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--original", required=True, type=Path)
    prep.add_argument("--output", required=True, type=Path)
    cache = commands.add_parser("collect")
    cache.add_argument("--data", required=True, type=Path)
    cache.add_argument("--fold", required=True, type=Path)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.original, args.output)
    else:
        collect(args.data, args.fold)

