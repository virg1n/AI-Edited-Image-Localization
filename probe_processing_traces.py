"""Check whether native processing traces distinguish edits on unseen train images."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from forensic_features import processing_traces
from native_tiles import NativeTiles, native_examples


def collect_pairs(examples, count, generator):
    dataset = NativeTiles(examples, 768, True)
    edited, background = [], []
    for index in torch.randperm(len(dataset), generator=generator).tolist():
        _, height, width, _ = examples[index]
        if min(height, width) < dataset.size:
            continue
        image, mask = dataset[index]
        # Ignore cells whose neighbourhood extends past the crop.
        coverage = F.avg_pool2d(mask[None].float(), 8)[0, 0, 2:-2, 2:-2].flatten()
        pos = torch.where(coverage >= 0.95)[0]
        neg = torch.where(coverage == 0)[0]
        if not len(pos) or not len(neg):
            continue
        features = processing_traces(image[None].float() / 255)[0, :, 2:-2, 2:-2].flatten(1).T
        size = min(64, len(pos), len(neg))
        edited.append(features[pos[torch.randperm(len(pos), generator=generator)[:size]]])
        background.append(features[neg[torch.randperm(len(neg), generator=generator)[:size]]])
        if len(edited) == count:
            return edited, background
    raise ValueError(f"Only found {len(edited)} mixed crops for {count} requested")


def probe(train, evaluation, channels):
    diffs = [((pos - neg)[:, channels]) for pos, neg in zip(*train)]
    # Equal image weights, even when the crop contains very little foreground.
    scale = torch.cat(diffs).square().mean(0).sqrt().clamp_min(1e-4)
    scaled = [delta / scale for delta in diffs]
    moments = torch.stack([delta.T @ delta / len(delta) for delta in scaled]).mean(0)
    direction = torch.linalg.solve(
        moments + 0.1 * torch.eye(len(channels)),
        torch.stack([delta.mean(0) for delta in scaled]).mean(0),
    )
    aucs = []
    for pos, neg in zip(*evaluation):
        difference = ((pos[:, channels] / scale) @ direction)[:, None]
        difference = difference - (neg[:, channels] / scale) @ direction
        aucs.append(((difference > 0).float() + 0.5 * (difference == 0)).mean().item())
    result = torch.tensor(aucs)
    return {"mean_paired_auc": result.mean().item(),
            "image_fraction_above_chance": (result > 0.5).float().mean().item()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--images-per-group", type=int, default=100)
    args = parser.parse_args()
    torch.manual_seed(4487)
    torch.set_num_threads(2)
    generator = torch.Generator().manual_seed(4487)
    examples, _ = native_examples(args.data, args.split)
    # The competition validation set is never used to fit the probe.
    groups = [collect_pairs(examples[offset::2], args.images_per_group, generator)
              for offset in range(2)]
    feature_groups = {"texture_and_noise": list(range(8)), "blocking": [8, 9],
                      "all": list(range(10))}
    print(json.dumps({"images_per_group": args.images_per_group, **{
        name: probe(*groups, channels) for name, channels in feature_groups.items()
    }}, indent=2))


if __name__ == "__main__":
    main()
