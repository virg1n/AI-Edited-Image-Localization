"""Clean prior-free native-resolution edge refiner v2b (jpeg_maps_v3 + D4 aug + D4 TTA).

Same proven prior-free EdgeNet architecture and training recipe as edge_refiner.py
(width=48, crop=256, band=4, 20 ep, no synthetic prior_p), upgraded with:
  - 7-channel jpeg_maps_v3.py (85.5% forensic coverage vs 18.1% in v2)
  - Full D4 dihedral augmentation during training
  - Batched D4 TTA (--tta 4 or 8) at inference + band/mix/threshold sweep
"""
import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

import jpeg_maps_v3 as jm3
from data import decode_rle, encode_rle, read_csv
from native_tiles import native_examples

IN_CHANNELS = 3 + 3 + jm3.CHANNELS
LAPLACE = torch.tensor([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=torch.float32)


def block(cin, cout, stride=1, dilation=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride=stride, padding=dilation, dilation=dilation, bias=False),
        nn.GroupNorm(8, cout),
        nn.GELU(),
    )


class EdgeNetV2b(nn.Module):
    def __init__(self, width=48):
        super().__init__()
        w = width
        self.register_buffer("laplace", LAPLACE.expand(3, 1, 3, 3).clone())
        self.full = nn.Sequential(block(IN_CHANNELS, w), block(w, w), block(w, w))
        self.down1 = nn.Sequential(block(w, 2 * w, 2), block(2 * w, 2 * w))
        self.down2 = nn.Sequential(block(2 * w, 4 * w, 2), block(4 * w, 4 * w))
        self.down3 = nn.Sequential(
            block(4 * w, 8 * w, 2),
            block(8 * w, 8 * w, dilation=2),
            block(8 * w, 8 * w, dilation=4),
        )
        self.up2 = nn.Sequential(block(8 * w + 4 * w, 4 * w), block(4 * w, 4 * w))
        self.up1 = nn.Sequential(block(4 * w + 2 * w, 2 * w), block(2 * w, 2 * w))
        self.up0 = nn.Sequential(block(2 * w + w, w), block(w, w))
        self.out = nn.Conv2d(w, 1, 1)

    def forward(self, x):
        """x: uint8 N x (3 RGB + 7 jpeg_v3) x H x W, H and W multiples of 8."""
        with torch.autocast(device_type=x.device.type, enabled=False):
            rgb = x[:, :3].float() / 255.0
            residual = F.conv2d(F.pad(rgb, (1, 1, 1, 1), mode="replicate"), self.laplace, groups=3) * 8.0
            maps = x[:, 3:].float() / 255.0
            c0 = 2.0 * maps[:, 0:1] - 1.0
            c12 = maps[:, 1:3]
            c3 = 2.0 * maps[:, 3:4] - 1.0
            c4 = maps[:, 4:5]
            c56 = 2.0 * maps[:, 5:7] - 1.0
            inputs = torch.cat(((rgb - 0.45) / 0.25, residual, c0, c12, c3, c4, c56), dim=1)
        f0 = self.full(inputs)
        f1 = self.down1(f0)
        f2 = self.down2(f1)
        f3 = self.down3(f2)
        up = lambda a, b: F.interpolate(a, size=b.shape[-2:], mode="bilinear", align_corners=False)
        u2 = self.up2(torch.cat((up(f3, f2), f2), 1))
        u1 = self.up1(torch.cat((up(u2, f1), f1), 1))
        u0 = self.up0(torch.cat((up(u1, f0), f0), 1))
        return self.out(u0)


def with_maps(rgb, maps_dir, image_id, y0, y1, x0, x1):
    cached = jm3.load(maps_dir, image_id, None)
    if cached is None:
        raise FileNotFoundError(f"no JPEG v3 maps for {image_id} in {maps_dir}")
    blocks, oy, ox = cached
    return np.concatenate((rgb, jm3.pixel_maps(blocks, oy, ox, y0, y1, x0, x1)), 0)


def apply_d4(arr, k, flip):
    if k:
        arr = np.rot90(arr, k, axes=(-2, -1))
    if flip:
        arr = arr[..., ::-1]
    return np.ascontiguousarray(arr)


class EdgeCropsV2b(Dataset):
    def __init__(self, examples, maps_dir, size, per_image, band):
        self.examples = [e for e in examples if e[3]]
        self.maps_dir, self.size, self.per_image, self.band = maps_dir, size, per_image, band

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        path, height, width, annotation = self.examples[index]
        mask = decode_rle(annotation, height, width)
        edge = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        ys, xs = np.nonzero(edge)
        with Image.open(path) as image:
            rgb_full = np.asarray(image.convert("RGB"))
        s = self.size
        crops, targets, weights = [], [], []
        for _ in range(self.per_image):
            if len(ys):
                k_idx = np.random.randint(len(ys))
                cy = ys[k_idx] + np.random.randint(-s // 4, s // 4 + 1)
                cx = xs[k_idx] + np.random.randint(-s // 4, s // 4 + 1)
            else:
                cy, cx = np.random.randint(height), np.random.randint(width)
            y0 = int(np.clip(cy - s // 2, 0, max(0, height - s)))
            x0 = int(np.clip(cx - s // 2, 0, max(0, width - s)))
            y1, x1 = min(y0 + s, height), min(x0 + s, width)
            rgb = rgb_full[y0:y1, x0:x1].transpose(2, 0, 1)
            x = with_maps(rgb, self.maps_dir, path.stem, y0, y1, x0, x1)
            t = mask[y0:y1, x0:x1]
            e = edge[y0:y1, x0:x1]
            d = cv2.distanceTransform((1 - e).astype(np.uint8), cv2.DIST_L2, 3)
            wgt = np.where(d <= self.band, 1.0, 0.05).astype(np.float32)
            ph, pw = s - x.shape[1], s - x.shape[2]
            if ph or pw:
                x = np.pad(x, ((0, 0), (0, ph), (0, pw)), mode="edge")
                t = np.pad(t, ((0, ph), (0, pw)))
                wgt = np.pad(wgt, ((0, ph), (0, pw)))
            rot_k = int(np.random.randint(4))
            hflip = bool(np.random.rand() < 0.5)
            crops.append(apply_d4(x, rot_k, hflip))
            targets.append(apply_d4(t, rot_k, hflip))
            weights.append(apply_d4(wgt, rot_k, hflip))
        return (
            torch.from_numpy(np.stack(crops)),
            torch.from_numpy(np.stack(targets))[:, None],
            torch.from_numpy(np.stack(weights))[:, None],
        )


def collate(items):
    return tuple(torch.cat(parts) for parts in zip(*items))


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda")
    train_examples, _ = native_examples(args.data, args.split)
    data = EdgeCropsV2b(train_examples, args.maps, args.crop, args.per_image, args.band)
    model = EdgeNetV2b(args.width).to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * (len(data) // args.images_per_batch)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.lr, total_steps=steps, pct_start=0.05)
    scaler = torch.amp.GradScaler("cuda")
    args.output.mkdir(parents=True, exist_ok=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "func"}
    (args.output / "config.json").write_text(json.dumps(config, indent=2))
    step, start = 0, time.monotonic()
    for epoch in range(1, args.epochs + 1):
        loader = DataLoader(
            data, batch_size=args.images_per_batch, shuffle=True, drop_last=True,
            num_workers=args.workers, collate_fn=collate, persistent_workers=False,
            worker_init_fn=lambda w: np.random.seed(args.seed * 1000 + epoch * 100 + w),
        )
        model.train()
        running = 0.0
        for x, t, wgt in loader:
            x, t, wgt = x.to(device, non_blocking=True), t.to(device).float(), wgt.to(device)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(x)
            loss = (F.binary_cross_entropy_with_logits(logits.float(), t, reduction="none") * wgt).sum() / wgt.sum()
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            step += 1
            running += loss.item()
            if step % 100 == 0:
                print(f"epoch={epoch} step={step}/{steps} loss={running / 100:.4f} "
                      f"{time.monotonic() - start:.0f}s", flush=True)
                running = 0.0
        torch.save({"model": model.state_dict(), "config": config, "epoch": epoch}, args.output / "model.pth")
    print("finished", flush=True)


def load_refiner(path, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = EdgeNetV2b(state["config"]["width"])
    model.load_state_dict(state["model"])
    return model.to(device, memory_format=torch.channels_last).eval()


def tta_ops(tta):
    if tta == 1:
        return ((0, False),)
    if tta == 4:
        return ((0, False), (0, True), (2, False), (2, True))
    if tta == 8:
        return tuple((k, f) for k in range(4) for f in (False, True))
    raise ValueError(f"Unsupported --tta {tta}")


def _d4_t(t, k, fl):
    if k:
        t = torch.rot90(t, k, dims=(-2, -1))
    if fl:
        t = t.flip(-1)
    return t


def _inv_d4_t(t, k, fl):
    if fl:
        t = t.flip(-1)
    if k:
        t = torch.rot90(t, (4 - k) % 4, dims=(-2, -1))
    return t


@torch.inference_mode()
def refine_probability_v2b(model, rgb, maps_dir, image_id, region, device, tile=512, margin=32, tta=4):
    height, width = region.shape
    out = np.full((height, width), np.nan, np.float32)
    step = tile - 2 * margin
    ops = tta_ops(tta)
    for y in range(0, height, step):
        for x in range(0, width, step):
            cy0, cx0 = y, x
            cy1, cx1 = min(y + step, height), min(x + step, width)
            if not region[cy0:cy1, cx0:cx1].any():
                continue
            y0, x0 = max(0, cy0 - margin), max(0, cx0 - margin)
            y1, x1 = min(height, cy1 + margin), min(width, cx1 + margin)
            crop = with_maps(rgb[y0:y1, x0:x1].transpose(2, 0, 1), maps_dir, image_id, y0, y1, x0, x1)
            ph, pw = (-crop.shape[1]) % 8, (-crop.shape[2]) % 8
            if ph or pw:
                crop = np.pad(crop, ((0, 0), (0, ph), (0, pw)), mode="edge")
            tx = torch.from_numpy(np.ascontiguousarray(crop)).to(device)
            ch, cw = tx.shape[-2], tx.shape[-1]
            if tta == 8 and ch != cw:
                ms = max(ch, cw)
                tx = F.pad(tx, (0, ms - cw, 0, ms - ch), mode="replicate")
            bx = torch.stack([_d4_t(tx, k, fl) for k, fl in ops])
            with torch.autocast("cuda", dtype=torch.float16):
                probs = model(bx)[:, 0].float().sigmoid()
            acc = sum(_inv_d4_t(probs[i], k, fl) for i, (k, fl) in enumerate(ops)) / len(ops)
            p = acc[:ch, :cw].cpu().numpy()
            out[cy0:cy1, cx0:cx1] = p[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
    return out


def edge_distance(mask):
    m = mask.astype(np.uint8)
    edge = cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    return cv2.distanceTransform((1 - edge).astype(np.uint8), cv2.DIST_L2, 3)


def _score_counts(tp, pred_sum, gt_sum):
    union = pred_sum + gt_sum - tp
    iou = tp / union if union else 1.0
    recall = tp / gt_sum if gt_sum else float(pred_sum == 0)
    return float(0.7 * iou + 0.3 * recall)


BANDS = (4, 6, 8, 10)
MIXES = (0.5, 0.75, 1.0)
REF_THRS = (0.30, 0.34, 0.38, 0.40, 0.42)


def evaluate(args):
    device = torch.device("cuda")
    model = load_refiner(args.checkpoint, device)
    rows = {r["ID"]: r for r in read_csv(args.data / "train.csv")}
    ids = sorted(p.stem for p in args.probs.glob("*.png") if ".tmp" not in p.name)
    if args.limit:
        ids = ids[:args.limit]
    results = []
    start = time.monotonic()
    max_band = max(BANDS)
    for n, image_id in enumerate(ids, 1):
        r = rows[image_id]
        h, w = int(r["height"]), int(r["width"])
        gt = decode_rle(r["annotation"], h, w).astype(bool)
        base_p = cv2.imread(str(args.probs / f"{image_id}.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        dist = edge_distance(base_p >= args.threshold)
        with Image.open(args.data / "train" / "images" / f"{image_id}.webp") as image:
            rgb = np.asarray(image.convert("RGB"))
        ref_p = refine_probability_v2b(model, rgb, args.maps, image_id, dist <= max_band, device, tta=args.tta)

        gt_sum = int(gt.sum())
        bm = base_p >= args.threshold
        base_sc = _score_counts(int((bm & gt).sum()), int(bm.sum()), gt_sum) if bm.any() else 0.7 * (gt_sum / (h * w)) + 0.3
        row = {"id": image_id, "base": base_sc}

        roi = (dist <= max_band) & ~np.isnan(ref_p)
        out_roi = ~roi
        om = base_p[out_roi] >= args.threshold
        out_tp, out_pr = int((om & gt[out_roi]).sum()), int(om.sum())
        gt_roi, bp_roi, rp_roi, d_roi = gt[roi], base_p[roi], ref_p[roi], dist[roi]

        for band in BANDS:
            bmask = d_roi <= band
            not_b = ~bmask
            nb_m = bp_roi[not_b] >= args.threshold
            nb_tp, nb_pr = int((nb_m & gt_roi[not_b]).sum()), int(nb_m.sum())
            bp_b, rp_b, gt_b = bp_roi[bmask], rp_roi[bmask], gt_roi[bmask]
            for mix in MIXES:
                blend = (1.0 - mix) * bp_b + mix * rp_b
                for rthr in REF_THRS:
                    sel = blend >= rthr
                    tp = out_tp + nb_tp + int((sel & gt_b).sum())
                    pr = out_pr + nb_pr + int(sel.sum())
                    row[f"b{band}_m{mix}_t{rthr}"] = _score_counts(tp, pr, gt_sum) if pr else 0.7 * (gt_sum / (h * w)) + 0.3
        results.append(row)
        if n % 50 == 0 or n == len(ids):
            print(f"{n}/{len(ids)} {time.monotonic() - start:.0f}s base={np.mean([x['base'] for x in results]):.5f}", flush=True)

    half = len(results) // 2
    keys = [k for k in results[0] if k not in ("id", "base")]
    first = {k: float(np.mean([x[k] for x in results[:half]])) for k in keys}
    best = max(first, key=first.get)
    second_base = float(np.mean([x["base"] for x in results[half:]]))
    second_best = float(np.mean([x[best] for x in results[half:]]))
    all_base = float(np.mean([x["base"] for x in results]))
    all_best = float(np.mean([x[best] for x in results]))
    print(f"all ({len(results)}): base={all_base:.5f} -> {best} = {all_best:.5f} ({all_best - all_base:+.5f})")
    print(f"h1 ({half}): {first[best]:.5f}; h2 ({len(results) - half}): base={second_base:.5f} -> {second_best:.5f} ({second_best - second_base:+.5f})")
    for k, v in sorted(first.items(), key=lambda kv: -kv[1])[:5]:
        print(f"  top: {k:16s} h1={v:.5f} h2={np.mean([x[k] for x in results[half:]]):.5f} all={np.mean([x[k] for x in results]):.5f}")
    out_json = args.checkpoint.parent / f"eval-{args.probs.name}-tta{args.tta}.json"
    out_json.write_text(json.dumps({"best": best, "summary": {
        "all_base": all_base, "all_best": all_best, "h1_best": first[best],
        "h2_base": second_base, "h2_best": second_best, "tta": args.tta,
    }, "results": results}))


def apply(args):
    device = torch.device("cuda")
    model = load_refiner(args.checkpoint, device)
    out = []
    rows = read_csv(args.rows)
    for n, r in enumerate(rows, 1):
        image_id = r["ID"]
        base_p = cv2.imread(str(args.probs / f"{image_id}.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        dist = edge_distance(base_p >= args.base_threshold)
        with Image.open(args.images / f"{image_id}.webp") as image:
            rgb = np.asarray(image.convert("RGB"))
        ref_p = refine_probability_v2b(model, rgb, args.maps, image_id, dist <= args.band, device, tta=args.tta)
        sel = (dist <= args.band) & ~np.isnan(ref_p)
        mask = base_p >= args.base_threshold
        blend = (1.0 - args.mix) * base_p[sel] + args.mix * ref_p[sel]
        mask[sel] = blend >= args.ref_threshold
        if args.open_r > 0 and mask.any():
            ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * args.open_r + 1, 2 * args.open_r + 1))
            opened = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, ker).astype(bool)
            if opened.any():
                mask = opened
        if not mask.any():
            mask[:] = True
        out.append({"ID": image_id, "Predicted": encode_rle(mask)})
        if n % 50 == 0 or n == len(rows):
            print(f"{n}/{len(rows)}", flush=True)
    args.submission.parent.mkdir(parents=True, exist_ok=True)
    with args.submission.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["ID", "Predicted"])
        writer.writeheader()
        writer.writerows(out)
    print(f"wrote {args.submission}: {len(out)} rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", type=Path, required=True)
    t.add_argument("--split", type=Path, required=True)
    t.add_argument("--maps", type=Path, required=True)
    t.add_argument("--output", type=Path, required=True)
    t.add_argument("--crop", type=int, default=256)
    t.add_argument("--per-image", type=int, default=8)
    t.add_argument("--images-per-batch", type=int, default=4)
    t.add_argument("--band", type=float, default=4.0)
    t.add_argument("--width", type=int, default=48)
    t.add_argument("--epochs", type=int, default=20)
    t.add_argument("--lr", type=float, default=2e-3)
    t.add_argument("--workers", type=int, default=6)
    t.add_argument("--seed", type=int, default=4487)
    t.set_defaults(func=train)

    e = sub.add_parser("eval")
    e.add_argument("--checkpoint", type=Path, required=True)
    e.add_argument("--data", type=Path, required=True)
    e.add_argument("--maps", type=Path, required=True)
    e.add_argument("--probs", type=Path, required=True)
    e.add_argument("--threshold", type=float, default=0.3)
    e.add_argument("--tta", type=int, default=4)
    e.add_argument("--limit", type=int, default=0)
    e.set_defaults(func=evaluate)

    a = sub.add_parser("apply")
    a.add_argument("--checkpoint", type=Path, required=True)
    a.add_argument("--rows", type=Path, required=True)
    a.add_argument("--images", type=Path, required=True)
    a.add_argument("--maps", type=Path, required=True)
    a.add_argument("--probs", type=Path, required=True)
    a.add_argument("--submission", type=Path, required=True)
    a.add_argument("--band", type=float, required=True)
    a.add_argument("--mix", type=float, required=True)
    a.add_argument("--base-threshold", type=float, default=0.3)
    a.add_argument("--ref-threshold", type=float, default=0.34)
    a.add_argument("--open-r", type=int, default=0)
    a.add_argument("--tta", type=int, default=4)
    a.set_defaults(func=apply)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
