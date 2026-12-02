"""Score column-major RLE predictions against labels or compare with a reference submission."""

import argparse
import json
from pathlib import Path

import numpy as np

from data import read_csv


def index_csv(path, columns):
    rows = read_csv(path)
    if not rows or not {"ID", *columns}.issubset(rows[0]):
        raise ValueError(f"{path} must contain ID and {', '.join(columns)}")
    indexed = {row["ID"]: row for row in rows}
    if len(indexed) != len(rows) or "" in indexed:
        raise ValueError(f"Invalid or duplicated IDs in {path}")
    return indexed


def intervals(annotation, area):
    values = np.asarray(annotation.split(), dtype=np.int64).reshape(-1, 2)
    starts, lengths = values[:, 0] - 1, values[:, 1]
    ends = starts + lengths
    if (starts < 0).any() or (lengths <= 0).any() or (ends > area).any():
        raise ValueError("RLE run is outside the image")
    if (starts[1:] < ends[:-1]).any():
        raise ValueError("RLE runs overlap or are out of order")
    return starts, ends


def pixel_counts(prediction, reference):
    starts, ends = reference
    lengths = ends - starts
    prefix = np.concatenate(([0], np.cumsum(lengths, dtype=np.int64)))

    def foreground_before(positions):
        index = np.searchsorted(starts, positions, side="left")
        previous_end = np.concatenate(([0], ends))[index]
        return prefix[index] - np.maximum(0, previous_end - positions)

    pred_start, pred_end = prediction
    tp = (foreground_before(pred_end) - foreground_before(pred_start)).sum()
    return int(tp), int((pred_end - pred_start).sum()), int(prefix[-1])


def score_file(path, cases, reference):
    rows = index_csv(path, ("Predicted",))
    if reference is not None and rows.keys() != cases.keys():
        raise ValueError(f"{path} and the reference must cover all IDs in the size table")
    ids = sorted(rows.keys() & cases.keys())
    if not ids:
        raise ValueError(f"No reference IDs in {path}")
    overlaps, recalls, foreground, changed = [], [], [], []
    for image_id in ids:
        row = cases[image_id]
        area = int(row["width"]) * int(row["height"])
        pred = intervals(rows[image_id]["Predicted"], area)
        truth = reference[image_id] if reference is not None else intervals(row["annotation"], area)
        tp, predicted, actual = pixel_counts(pred, truth)
        if reference is None and row.get("ignore"):
            ignored = intervals(row["ignore"], area)
            if pixel_counts(truth, ignored)[0]:
                raise ValueError(f"{image_id}: annotation and ignore pixels overlap")
            ignored_predictions, _, ignored_area = pixel_counts(pred, ignored)
            predicted -= ignored_predictions
            area -= ignored_area
            if area == 0:
                raise ValueError(f"{image_id}: every pixel is ignored")
        union = predicted + actual - tp
        overlaps.append(tp / union if union else 1.0)
        recalls.append(tp / actual if actual else float(predicted == 0))
        foreground.append(predicted / area)
        changed.append(predicted + actual != 2 * tp)
    iou, recall = float(np.mean(overlaps)), float(np.mean(recalls))
    result = {"file": path.name, "images": len(ids), "prediction_rows": len(rows),
              "reference_rows": len(cases), "mean_iou": iou, "mean_recall": recall,
              "mean_predicted_area": float(np.mean(foreground)),
              "different_masks": sum(changed)}
    if reference is None:
        result["score"] = 0.7 * iou + 0.3 * recall
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True,
                        help="CSV with dimensions and annotations (optional ignore RLE), "
                             "or a size CSV with --reference")
    parser.add_argument("--reference", type=Path, help="Reference predictions for mask agreement")
    parser.add_argument("--output", type=Path)
    parser.add_argument("predictions", type=Path, nargs="+")
    args = parser.parse_args()
    columns = ("height", "width") if args.reference else ("height", "width", "annotation")
    cases = index_csv(args.labels, columns)
    reference = None
    if args.reference:
        rows = index_csv(args.reference, ("Predicted",))
        if rows.keys() != cases.keys():
            raise ValueError("Reference and size CSV must cover the same IDs")
        reference = {
            image_id: intervals(rows[image_id]["Predicted"], int(row["height"]) * int(row["width"]))
            for image_id, row in cases.items()
        }
    elif not any(row["annotation"].strip() for row in cases.values()):
        raise ValueError("All annotations are blank. Supply labeled rows or use --reference")
    report = {"mode": "mask_agreement" if reference is not None else "labeled_score",
              "reference": str(args.reference or args.labels),
              "results": [score_file(path, cases, reference) for path in args.predictions]}
    result = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
