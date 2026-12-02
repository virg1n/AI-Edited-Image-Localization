"""Compare native boundary refinement and component filtering independently."""
import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import distributed as dist

from correct_masks import MaskCorrector
from evaluate_inference import gather, load_case, predictions, summarize
from model import BinarySegFormer
from native_tiles import native_examples


BOUNDARY = ([("guided", r, eps) for r in (3, 7, 12) for eps in (.001, .01)]
            + [(op, r) for op in ("close", "open", "dilate", "erode") for r in (1, 2)])
COMPONENTS = [(area, confidence) for area in (.01, .05, .15, .30)
              for confidence in (.55, .65, .75)]
CONFIGS = [("base",)] + [("boundary", *p) for p in BOUNDARY] + [
    ("components", *p) for p in COMPONENTS]
THRESHOLD = .4


def guided(gray, logits, radius, epsilon):
    def box(values):
        size = 2 * radius + 1
        return cv2.boxFilter(values, -1, (size, size), borderType=cv2.BORDER_REFLECT)

    guide_mean, logit_mean = box(gray), box(logits)
    variance = np.maximum(0., box(gray * gray) - guide_mean * guide_mean)
    slope = (box(gray * logits) - guide_mean * logit_mean) / (variance + epsilon)
    intercept = logit_mean - slope * guide_mean
    return box(slope) * gray + box(intercept)


class Postprocess:
    def __init__(self, rgb, logits):
        self.rgb = rgb
        self.logits = logits
        self.cut = float(torch.tensor(THRESHOLD).logit())
        self.binary = (logits >= self.cut).astype(np.uint8)
        self.operations = {
            "close": cv2.MORPH_CLOSE, "open": cv2.MORPH_OPEN,
            "dilate": cv2.MORPH_DILATE, "erode": cv2.MORPH_ERODE,
        }
        self.gray = None
        self.component_stats = None

    def mask(self, config):
        family, *settings = config
        if family == "base":
            return self.binary
        if family == "boundary":
            method, radius, *extra = settings
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
            if method == "guided":
                if self.gray is None:
                    self.gray = cv2.cvtColor(self.rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
                refined = guided(self.gray, self.logits, radius, extra[0]) >= self.cut
                contour = cv2.morphologyEx(self.binary, cv2.MORPH_GRADIENT, kernel)
                return np.where(contour, refined, self.binary)
            return cv2.morphologyEx(self.binary, self.operations[method], kernel)

        relative_area, max_confidence = settings
        if self.component_stats is None:
            count, labels, stats, _ = cv2.connectedComponentsWithStats(self.binary, connectivity=8)
            if count <= 2:
                self.component_stats = (labels, None, None, None)
            else:
                areas = stats[:, cv2.CC_STAT_AREA]
                foreground = self.binary.astype(bool)
                probability = 1 / (1 + np.exp(-np.clip(self.logits[foreground], -40, 40)))
                sums = np.bincount(labels[foreground], weights=probability, minlength=count)
                confidence = sums / np.maximum(areas, 1)
                anchor = 1 + np.argmax(sums[1:])
                self.component_stats = (labels, areas, confidence, anchor)
        labels, areas, confidence, anchor = self.component_stats
        if anchor is None:
            return self.binary
        keep = (areas > areas[anchor] * relative_area) | (confidence > max_confidence)
        keep[0], keep[anchor] = False, True
        return keep[labels]


def image_metrics(prediction, target, area):
    tp = np.count_nonzero(target & prediction)
    predicted = np.count_nonzero(prediction)
    union = area + predicted - tp
    iou = tp / union if union else 1.
    recall = tp / area if area else float(predicted == 0)
    return [.7 * iou + .3 * recall, iou, recall]


@torch.inference_mode()
def run(args, rank, world, device):
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    pilot = json.loads((args.pilot / "split.json").read_text())
    sweep = json.loads((args.sweep / "results.json").read_text())
    selected = sweep["test"]["selected"]
    if (selected["view"], selected["weight"], selected["threshold"]) != ("mean", 1., THRESHOLD):
        raise ValueError("Expected the three-view inference winner at threshold .4")
    state = torch.load(args.base, map_location="cpu", weights_only=True)
    weights = torch.load(args.pilot / "corrector.pth", map_location="cpu", weights_only=True)
    stat = args.base.stat()
    if (weights["metadata"] != pilot or stat.st_size != pilot["base_bytes"]
            or stat.st_mtime_ns != pilot["base_mtime_ns"]):
        raise ValueError("Base and corrector do not match the pilot")
    base = BinarySegFormer(0, config=state["architecture"], use_ma=True)
    base.load_state_dict(state["model"])
    base.to(device, memory_format=torch.channels_last).eval()
    corrector = MaskCorrector().to(device).eval()
    corrector.load_state_dict(weights["model"])
    _, examples = native_examples(args.data, args.split)
    index = {example[0].stem: example for example in examples}

    def evaluate(group, configs):
        rows = []
        for step, image_id in enumerate(pilot[group][rank::world], 1):
            rgb, target, cached = load_case(index[image_id], args.pilot / "logits", device)
            _, _, logits = next(predictions(rgb, cached, base, corrector,
                                              pilot["base_tiles"], pilot["crop"], ("mean",)))
            processor = Postprocess(rgb[0].permute(1, 2, 0).cpu().numpy(),
                                    logits[0, 0].cpu().numpy())
            target = target.cpu().numpy()
            area = np.count_nonzero(target)
            values = [image_metrics(processor.mask(config), target, area) for config in configs]
            rows.append(dict(id=image_id, area=area / target.size, metrics=values))
            if step % 10 == 0:
                print(f"{group} rank={rank} frames={step}", flush=True)
        return gather(rows, rank, world)

    calibration = evaluate("calibration", CONFIGS)
    choices = [None]
    if rank == 0:
        table = [dict(config=config, **summarize(calibration, i))
                 for i, config in enumerate(CONFIGS)]
        choices[0] = [("base",)] + [
            max((row for row in table if row["config"][0] == family),
                key=lambda row: row["score"])["config"]
            for family in ("boundary", "components")]
        print(json.dumps({"calibration_choices": [table[CONFIGS.index(c)] for c in choices[0]]}),
              flush=True)

    dist.broadcast_object_list(choices, src=0)
    test = evaluate("test", choices[0])
    if rank == 0:
        report = dict(calibration=table,
                      test=[dict(config=config, **summarize(test, i))
                            for i, config in enumerate(choices[0])],
                      test_by_image=sorted(test, key=lambda row: row["id"]))
        args.output.mkdir(parents=True, exist_ok=True)
        temporary = args.output / "results.tmp"
        temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
        temporary.replace(args.output / "results.json")
        print(json.dumps({"test": report["test"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("base", "pilot", "sweep", "data", "split", "output"):
        parser.add_argument(f"--{option}", required=True, type=Path)
    args = parser.parse_args()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("gloo")
    try:
        run(args, dist.get_rank(), dist.get_world_size(), torch.device("cuda", local_rank))
    finally:
        dist.destroy_process_group()
