"""Dump ConvNeXt-Base D4-TTA 50%-overlap probabilities and evaluate SegFormer + ConvNeXt ensemble."""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from data import decode_rle, read_csv
from native_tiles import tiled_logits
from train_convnext import ConvNeXtMaSeg


def _d4(t, k, fl):
    if k:
        t = torch.rot90(t, k, dims=(-2, -1))
    if fl:
        t = t.flip(-1)
    return t


def _inv_d4(t, k, fl):
    if fl:
        t = t.flip(-1)
    if k:
        t = torch.rot90(t, (4 - k) % 4, dims=(-2, -1))
    return t


@torch.inference_mode()
def dump_convnext(checkpoint, rows_csv, ids_file, images_dir, output_dir, tile=1024, overlap=512, tta=4):
    device = torch.device("cuda")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = ConvNeXtMaSeg(pretrained=False, grad_checkpoint=False)
    model.load_state_dict(state["model"])
    model = model.to(device, memory_format=torch.channels_last).eval()

    ids = [r["ID"] for r in read_csv(rows_csv)]
    if ids_file:
        wanted = set(ids_file.read_text().split())
        ids = [i for i in ids if i in wanted]
    output_dir.mkdir(parents=True, exist_ok=True)
    ops = ((0, False), (0, True), (2, False), (2, True)) if tta == 4 else ((0, False), (0, True))
    t0 = time.monotonic()
    for n, image_id in enumerate(ids, 1):
        out = output_dir / f"{image_id}.png"
        if out.exists():
            continue
        with Image.open(images_dir / f"{image_id}.webp") as im:
            rgb = torch.from_numpy(np.array(im.convert("RGB"))).permute(2, 0, 1)[None].to(device)
        acc = torch.zeros(rgb.shape[-2:], device=device, dtype=torch.float32)
        for k, fl in ops:
            view = _d4(rgb, k, fl).contiguous()
            with torch.autocast("cuda", dtype=torch.float16):
                logits = tiled_logits(model, view, tile, overlap, 3)
            p = logits[0, 0].float().sigmoid()
            acc += _inv_d4(p, k, fl)
        mean = (acc / len(ops) * 255.0).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
        tmp = out.with_suffix(".tmp.png")
        Image.fromarray(mean).save(tmp)
        tmp.replace(out)
        if n % 25 == 0 or n == len(ids):
            print(f"dump_convnext: {n}/{len(ids)} {time.monotonic() - t0:.0f}s", flush=True)


def score(pred, gt):
    tp = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    actual = gt.sum()
    iou = tp / union if union else 1.0
    recall = tp / actual if actual else float(pred.sum() == 0)
    return float(0.7 * iou + 0.3 * recall)


def eval_ensemble(data_dir, ids_file, seg_probs, cnx_probs, out_ens_dir):
    rows = {r["ID"]: r for r in read_csv(data_dir / "train.csv")}
    ids = sorted(ids_file.read_text().split())
    weights = (0.0, 0.25, 0.4, 0.5, 0.6, 0.75, 1.0)
    thrs = (0.25, 0.30, 0.35, 0.40, 0.45, 0.50)
    scores = {(w, t): [] for w in weights for t in thrs}
    for n, image_id in enumerate(ids, 1):
        r = rows[image_id]
        h, w_im = int(r["height"]), int(r["width"])
        gt = decode_rle(r["annotation"], h, w_im).astype(bool)
        ps = cv2.imread(str(seg_probs / f"{image_id}.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        pc = cv2.imread(str(cnx_probs / f"{image_id}.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        for w in weights:
            p = w * ps + (1.0 - w) * pc
            for t in thrs:
                m = p >= t
                if not m.any():
                    m[:] = True
                scores[(w, t)].append(score(m, gt))
        if n % 100 == 0 or n == len(ids):
            print(f"eval_ens: {n}/{len(ids)}", flush=True)

    half = len(ids) // 2
    best_wt = max(scores, key=lambda k: np.mean(scores[k][:half]))
    print("=== SegFormer-1536 + ConvNeXt-1024 Ensemble Sweep (w = SegFormer weight) ===", flush=True)
    for w in weights:
        bt = max(thrs, key=lambda t: np.mean(scores[(w, t)][:half]))
        s_h1 = np.mean(scores[(w, bt)][:half])
        s_h2 = np.mean(scores[(w, bt)][half:])
        s_all = np.mean(scores[(w, bt)])
        print(f"  w={w:.2f} best_thr={bt:.2f}: h1={s_h1:.5f} h2={s_h2:.5f} all={s_all:.5f}", flush=True)
    bw, bt = best_wt
    print(f"CHOSEN: w={bw:.2f} thr={bt:.2f} -> h1={np.mean(scores[best_wt][:half]):.5f} "
          f"h2={np.mean(scores[best_wt][half:]):.5f} all={np.mean(scores[best_wt]):.5f}", flush=True)

    if out_ens_dir:
        out_ens_dir.mkdir(parents=True, exist_ok=True)
        for image_id in ids:
            ps = cv2.imread(str(seg_probs / f"{image_id}.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32)
            pc = cv2.imread(str(cnx_probs / f"{image_id}.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32)
            blend = np.clip(np.round(bw * ps + (1.0 - bw) * pc), 0, 255).astype(np.uint8)
            Image.fromarray(blend).save(out_ens_dir / f"{image_id}.png")
        print(f"Saved blended probs (w={bw:.2f}) to {out_ens_dir}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--ids", type=Path, required=True)
    p.add_argument("--seg-probs", type=Path, required=True)
    p.add_argument("--cnx-probs", type=Path, required=True)
    p.add_argument("--ens-probs", type=Path, required=True)
    args = p.parse_args()
    dump_convnext(args.checkpoint, args.data / "train.csv", args.ids,
                  args.data / "train" / "images", args.cnx_probs)
    eval_ensemble(args.data, args.ids, args.seg_probs, args.cnx_probs, args.ens_probs)


if __name__ == "__main__":
    main()
