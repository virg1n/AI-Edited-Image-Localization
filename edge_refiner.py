"""Pixel-precise edge refiner.

Finding: the ground-truth edge is the paste edge. Blocks just outside the mask are as
JPEG-consistent as far-away background (97.7%), blocks inside are generated (~3%). So the
last pixel of the boundary is decidable from local low-level statistics. 84% of the base
model's validation error pixels lie within 1 px of the true edge.

The refiner works at native resolution with no early downsampling. Input: RGB, a per-channel
Laplacian residual and the JPEG consistency maps (jpeg_maps.py). It is trained on crops
around true edges with the loss concentrated in a band around the edge and never sees the
base prediction (no out-of-fold models needed). At inference it replaces the base decision
only inside a narrow band around the base model's predicted edge.

  train : python edge_refiner.py train --output runs/edge-refiner ...
  eval  : python edge_refiner.py eval --checkpoint ... --probs probs/val-control1024 ...
          (band width / mixing chosen on the first half of the images, reported on the second)
  apply : python edge_refiner.py apply --checkpoint ... --probs <test probs> --submission out.csv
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

import jpeg_maps
from data import decode_rle, encode_rle, read_csv
from native_tiles import native_examples

IN_CHANNELS = 3 + 3 + jpeg_maps.CHANNELS
LAPLACE = torch.tensor([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=torch.float32)


def block(cin, cout, stride=1, dilation=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride=stride, padding=dilation, dilation=dilation, bias=False),
        nn.GroupNorm(8, cout), nn.GELU())


class EdgeNet(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        w = width
        self.register_buffer("laplace", LAPLACE.expand(3, 1, 3, 3).clone())
        self.full = nn.Sequential(block(IN_CHANNELS, w), block(w, w), block(w, w))
        self.down1 = nn.Sequential(block(w, 2 * w, 2), block(2 * w, 2 * w))
        self.down2 = nn.Sequential(block(2 * w, 4 * w, 2), block(4 * w, 4 * w))
        self.down3 = nn.Sequential(block(4 * w, 8 * w, 2), block(8 * w, 8 * w, dilation=2),
                                   block(8 * w, 8 * w, dilation=4))
        self.up2 = nn.Sequential(block(8 * w + 4 * w, 4 * w), block(4 * w, 4 * w))
        self.up1 = nn.Sequential(block(4 * w + 2 * w, 2 * w), block(2 * w, 2 * w))
        self.up0 = nn.Sequential(block(2 * w + w, w), block(w, w))
        self.out = nn.Conv2d(w, 1, 1)

    def forward(self, x):
        """x: uint8 N x (3 RGB + jpeg) x H x W, H and W multiples of 8."""
        with torch.autocast(device_type=x.device.type, enabled=False):
            rgb = x[:, :3].float() / 255
            residual = F.conv2d(F.pad(rgb, (1, 1, 1, 1), mode="replicate"), self.laplace, groups=3) * 8
            maps = x[:, 3:].float() / 255
            maps = torch.cat((2 * maps[:, :1] - 1, maps[:, 1:]), dim=1)
            inputs = torch.cat(((rgb - 0.45) / 0.25, residual, maps), dim=1)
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
    cached = jpeg_maps.load(maps_dir, image_id, None)
    if cached is None:
        raise FileNotFoundError(f"no JPEG maps for {image_id}")
    blocks, oy, ox = cached
    return np.concatenate((rgb, jpeg_maps.pixel_maps(blocks, oy, ox, y0, y1, x0, x1)), 0)


class EdgeCrops(Dataset):
    """Each item: `per_image` crops centred (with jitter) on true edge pixels of one image."""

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
                k = np.random.randint(len(ys))
                cy, cx = ys[k] + np.random.randint(-s // 4, s // 4 + 1), xs[k] + np.random.randint(-s // 4, s // 4 + 1)
            else:
                cy, cx = np.random.randint(height), np.random.randint(width)
            y0 = int(np.clip(cy - s // 2, 0, max(0, height - s)))
            x0 = int(np.clip(cx - s // 2, 0, max(0, width - s)))
            y1, x1 = min(y0 + s, height), min(x0 + s, width)
            rgb = rgb_full[y0:y1, x0:x1].transpose(2, 0, 1)
            x = with_maps(rgb, self.maps_dir, path.stem, y0, y1, x0, x1)
            t = mask[y0:y1, x0:x1]
            # weight: 1 within `band` px of the true edge, 0.05 elsewhere
            e = edge[y0:y1, x0:x1]
            d = cv2.distanceTransform((1 - e).astype(np.uint8), cv2.DIST_L2, 3)
            wgt = np.where(d <= self.band, 1.0, 0.05).astype(np.float32)
            ph, pw = s - x.shape[1], s - x.shape[2]
            if ph or pw:
                x = np.pad(x, ((0, 0), (0, ph), (0, pw)), mode="edge")
                t = np.pad(t, ((0, ph), (0, pw)))
                wgt = np.pad(wgt, ((0, ph), (0, pw)))
            if np.random.rand() < 0.5:
                x, t, wgt = x[:, :, ::-1], t[:, ::-1], wgt[:, ::-1]
            crops.append(np.ascontiguousarray(x))
            targets.append(np.ascontiguousarray(t))
            weights.append(np.ascontiguousarray(wgt))
        return (torch.from_numpy(np.stack(crops)), torch.from_numpy(np.stack(targets))[:, None],
                torch.from_numpy(np.stack(weights))[:, None])


def collate(items):
    return tuple(torch.cat(parts) for parts in zip(*items))


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda")
    train_examples, _ = native_examples(args.data, args.split)
    data = EdgeCrops(train_examples, args.maps, args.crop, args.per_image, args.band)
    model = EdgeNet(args.width).to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * (len(data) // args.images_per_batch)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.lr, total_steps=steps, pct_start=0.05)
    scaler = torch.amp.GradScaler("cuda")
    args.output.mkdir(parents=True, exist_ok=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "func"}
    (args.output / "config.json").write_text(json.dumps(config, indent=2))
    step, start = 0, time.monotonic()
    for epoch in range(1, args.epochs + 1):
        loader = DataLoader(data, batch_size=args.images_per_batch, shuffle=True, drop_last=True,
                            num_workers=args.workers, collate_fn=collate, persistent_workers=False,
                            worker_init_fn=lambda w: np.random.seed(args.seed * 1000 + epoch * 100 + w))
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
    model = EdgeNet(state["config"]["width"])
    model.load_state_dict(state["model"])
    return model.to(device, memory_format=torch.channels_last).eval()


@torch.inference_mode()
def refine_probability(model, rgb, maps_dir, image_id, region, device, tile=512, margin=32):
    """Refiner probability (H x W float32, NaN outside computed tiles) on tiles covering `region`."""
    height, width = region.shape
    out = np.full((height, width), np.nan, np.float32)
    step = tile - 2 * margin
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
            crop = np.pad(crop, ((0, 0), (0, ph), (0, pw)), mode="edge")
            tensor = torch.from_numpy(np.ascontiguousarray(crop))[None].to(device)
            with torch.autocast("cuda", dtype=torch.float16):
                p = model(tensor)[0, 0].float().sigmoid().cpu().numpy()
            out[cy0:cy1, cx0:cx1] = p[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
    return out


def edge_distance(mask):
    m = mask.astype(np.uint8)
    edge = cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    return cv2.distanceTransform((1 - edge).astype(np.uint8), cv2.DIST_L2, 3)


def score(pred, gt):
    tp = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    actual = gt.sum()
    iou = tp / union if union else 1.0
    recall = tp / actual if actual else float(pred.sum() == 0)
    return 0.7 * iou + 0.3 * recall


BANDS = (1, 2, 3, 4, 6)
MIXES = (0.5, 0.75, 1.0)


def combine(base_p, ref_p, dist, band, mix, threshold):
    p = base_p.copy()
    sel = (dist <= band) & ~np.isnan(ref_p)
    p[sel] = (1 - mix) * base_p[sel] + mix * ref_p[sel]
    return p >= threshold


def evaluate(args):
    device = torch.device("cuda")
    model = load_refiner(args.checkpoint, device)
    rows = {r["ID"]: r for r in read_csv(args.data / "train.csv")}
    ids = sorted(p.stem for p in args.probs.glob("*.png") if ".tmp" not in p.name)
    if args.limit:
        ids = ids[:args.limit]
    results = []
    start = time.monotonic()
    for n, image_id in enumerate(ids, 1):
        r = rows[image_id]
        h, w = int(r["height"]), int(r["width"])
        gt = decode_rle(r["annotation"], h, w).astype(bool)
        base_p = cv2.imread(str(args.probs / f"{image_id}.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
        dist = edge_distance(base_p >= args.threshold)
        with Image.open(args.data / "train" / "images" / f"{image_id}.webp") as image:
            rgb = np.asarray(image.convert("RGB"))
        ref_p = refine_probability(model, rgb, args.maps, image_id, dist <= max(BANDS), device)
        row = {"id": image_id, "base": score(base_p >= args.threshold, gt)}
        for band in BANDS:
            for mix in MIXES:
                row[f"b{band}_m{mix}"] = score(combine(base_p, ref_p, dist, band, mix, args.threshold), gt)
        results.append(row)
        if n % 50 == 0:
            print(f"{n}/{len(ids)} {time.monotonic() - start:.0f}s base {np.mean([x['base'] for x in results]):.4f}", flush=True)
    half = len(results) // 2
    keys = [k for k in results[0] if k not in ("id", "base")]
    first = {k: np.mean([x[k] for x in results[:half]]) for k in keys}
    best = max(first, key=first.get)
    second_base = np.mean([x["base"] for x in results[half:]])
    second_best = np.mean([x[best] for x in results[half:]])
    print(f"all images: base {np.mean([x['base'] for x in results]):.4f}")
    for k in keys:
        print(f"  {k}: first half {first[k]:.4f}, all {np.mean([x[k] for x in results]):.4f}")
    print(f"chosen on first half: {best}; second half base {second_base:.4f} -> refined {second_best:.4f} "
          f"({second_best - second_base:+.4f})")
    (args.checkpoint.parent / f"eval-{args.probs.name}.json").write_text(json.dumps(results))


def apply(args):
    device = torch.device("cuda")
    model = load_refiner(args.checkpoint, device)
    out = []
    rows = read_csv(args.rows)
    for n, r in enumerate(rows, 1):
        image_id, h, w = r["ID"], int(r["height"]), int(r["width"])
        base_p = cv2.imread(str(args.probs / f"{image_id}.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
        dist = edge_distance(base_p >= args.threshold)
        with Image.open(args.images / f"{image_id}.webp") as image:
            rgb = np.asarray(image.convert("RGB"))
        ref_p = refine_probability(model, rgb, args.maps, image_id, dist <= args.band, device)
        mask = combine(base_p, ref_p, dist, args.band, args.mix, args.threshold)
        if not mask.any():
            mask[:] = True
        out.append({"ID": image_id, "Predicted": encode_rle(mask)})
        if n % 50 == 0:
            print(f"{n}/{len(rows)}", flush=True)
    with args.submission.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["ID", "Predicted"])
        writer.writeheader()
        writer.writerows(out)
    print(f"wrote {args.submission}: {len(out)} rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", type=Path, required=True)
    t.add_argument("--split", type=Path, required=True)
    t.add_argument("--maps", type=Path, required=True)
    t.add_argument("--output", type=Path, required=True)
    t.add_argument("--crop", type=int, default=256)
    t.add_argument("--per-image", type=int, default=8)
    t.add_argument("--images-per-batch", type=int, default=4)
    t.add_argument("--band", type=float, default=8)
    t.add_argument("--width", type=int, default=32)
    t.add_argument("--epochs", type=int, default=12)
    t.add_argument("--lr", type=float, default=2e-3)
    t.add_argument("--workers", type=int, default=8)
    t.add_argument("--seed", type=int, default=4487)
    t.set_defaults(func=train)
    e = sub.add_parser("eval")
    e.add_argument("--checkpoint", type=Path, required=True)
    e.add_argument("--data", type=Path, required=True)
    e.add_argument("--maps", type=Path, required=True)
    e.add_argument("--probs", type=Path, required=True)
    e.add_argument("--threshold", type=float, default=0.3)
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
    a.add_argument("--threshold", type=float, default=0.3)
    a.set_defaults(func=apply)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
