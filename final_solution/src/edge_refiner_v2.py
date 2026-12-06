"""Prior-aware dual-head D4 native-resolution edge refiner (v2).

Improvements over edge_refiner.py:
  - Uses 7-channel forensic maps (jpeg_maps_v3.py: Y q>=2, Cb/Cr DCT, 4:2:0 chroma, block grad)
  - Uses 30 SRM/Ma high-pass filters compressed via a 1x1 stem instead of a single Laplacian
  - Takes Stage-1 probability `base_p` as an explicit input prior (trained with perturbed priors)
  - 4-level native UNet (width=48, stride 16 bottleneck with dilations) + 512x512 crops
  - Dual-head auxiliary loss predicting the inner paste seam (GT eroded by 8 px)
  - Full D4 dihedral augmentation during training and batched D4 TTA during inference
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
from model import ma_filter_kernels
from native_tiles import native_examples

DISK_8 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
SRM_OUT = 24
IN_CHANNELS = 3 + SRM_OUT + jm3.CHANNELS + 1


def block(cin, cout, stride=1, dilation=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride=stride, padding=dilation, dilation=dilation, bias=False),
        nn.GroupNorm(8, cout),
        nn.GELU(),
    )


class EdgeNetV2(nn.Module):
    def __init__(self, width=48):
        super().__init__()
        w = width
        self.register_buffer("kernels", ma_filter_kernels().repeat(3, 1, 1, 1))
        self.srm_stem = nn.Sequential(
            nn.Conv2d(self.kernels.shape[0], SRM_OUT, 1, bias=False),
            nn.GroupNorm(8, SRM_OUT),
            nn.GELU(),
        )
        self.full = nn.Sequential(block(IN_CHANNELS, w), block(w, w), block(w, w))
        self.down1 = nn.Sequential(block(w, 2 * w, 2), block(2 * w, 2 * w))
        self.down2 = nn.Sequential(block(2 * w, 4 * w, 2), block(4 * w, 4 * w))
        self.down3 = nn.Sequential(block(4 * w, 8 * w, 2), block(8 * w, 8 * w))
        self.down4 = nn.Sequential(
            block(8 * w, 8 * w, 2),
            block(8 * w, 8 * w, dilation=2),
            block(8 * w, 8 * w, dilation=4),
        )
        self.up3 = nn.Sequential(block(8 * w + 8 * w, 8 * w), block(8 * w, 4 * w))
        self.up2 = nn.Sequential(block(4 * w + 4 * w, 4 * w), block(4 * w, 4 * w))
        self.up1 = nn.Sequential(block(4 * w + 2 * w, 2 * w), block(2 * w, 2 * w))
        self.up0 = nn.Sequential(block(2 * w + w, w), block(w, w))
        self.out = nn.Conv2d(w, 2, 1)

    def forward(self, x, prior):
        """x: uint8 N x (3 RGB + 7 jpeg_v3) x H x W; prior: float32 N x 1 x H x W in [0,1]."""
        with torch.autocast(device_type=x.device.type, enabled=False):
            rgb = x[:, :3].float() / 255.0
            residuals = F.conv2d(F.pad(rgb, (2, 2, 2, 2), mode="reflect"), self.kernels, groups=3)
            maps = x[:, 3:].float() / 255.0
            # channels 0 (y_cons), 3 (c_cons), 5 (sub420), 6 (bgrad) centered to [-1, 1]
            c0 = 2.0 * maps[:, 0:1] - 1.0
            c12 = maps[:, 1:3]
            c3 = 2.0 * maps[:, 3:4] - 1.0
            c4 = maps[:, 4:5]
            c56 = 2.0 * maps[:, 5:7] - 1.0
            p_in = 2.0 * prior.float() - 1.0
        srm = self.srm_stem(residuals)
        inputs = torch.cat(((rgb - 0.45) / 0.25, srm, c0, c12, c3, c4, c56, p_in), dim=1)
        f0 = self.full(inputs)
        f1 = self.down1(f0)
        f2 = self.down2(f1)
        f3 = self.down3(f2)
        f4 = self.down4(f3)
        up = lambda a, b: F.interpolate(a, size=b.shape[-2:], mode="bilinear", align_corners=False)
        u3 = self.up3(torch.cat((up(f4, f3), f3), 1))
        u2 = self.up2(torch.cat((up(u3, f2), f2), 1))
        u1 = self.up1(torch.cat((up(u2, f1), f1), 1))
        u0 = self.up0(torch.cat((up(u1, f0), f0), 1))
        return self.out(u0)


def with_maps(rgb, maps_dir, image_id, y0, y1, x0, x1):
    cached = jm3.load(maps_dir, image_id, None)
    if cached is None:
        raise FileNotFoundError(f"no JPEG v3 maps for {image_id} in {maps_dir}")
    blocks, oy, ox = cached
    return np.concatenate((rgb, jm3.pixel_maps(blocks, oy, ox, y0, y1, x0, x1)), 0)


def make_perturbed_prior(t_crop):
    """Synthesize a perturbed Stage-1 probability crop from the binary GT crop."""
    if np.random.rand() < 0.20:
        return np.full(t_crop.shape, 0.5, dtype=np.float32)
    m = t_crop.astype(np.uint8)
    r = int(np.random.randint(-10, 11))
    if r > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        m = cv2.dilate(m, k)
    elif r < 0:
        ar = -r
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ar + 1, 2 * ar + 1))
        m = cv2.erode(m, k, borderType=cv2.BORDER_CONSTANT, borderValue=1)
    dy, dx = int(np.random.randint(-4, 5)), int(np.random.randint(-4, 5))
    if dy or dx:
        mat = np.float32([[1, 0, dx], [0, 1, dy]])
        m = cv2.warpAffine(m, mat, (m.shape[1], m.shape[0]),
                           flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
    sigma = float(np.random.uniform(1.5, 6.0))
    p = cv2.GaussianBlur(m.astype(np.float32), (0, 0), sigmaX=sigma, sigmaY=sigma)
    p = p + np.random.normal(0.0, 0.05, size=p.shape).astype(np.float32)
    return np.clip(p, 0.0, 1.0)


def apply_d4(arr, k, flip):
    if k:
        arr = np.rot90(arr, k, axes=(-2, -1))
    if flip:
        arr = arr[..., ::-1]
    return np.ascontiguousarray(arr)


class EdgeCropsV2(Dataset):
    def __init__(self, examples, maps_dir, size, per_image, band):
        self.examples = [e for e in examples if e[3]]
        self.maps_dir = maps_dir
        self.size = size
        self.per_image = per_image
        self.band = band

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        path, height, width, annotation = self.examples[index]
        mask = decode_rle(annotation, height, width)
        # Compute inner seam on full mask so crop borders never create fake inner edges
        seam_full = cv2.erode(mask, DISK_8, borderType=cv2.BORDER_CONSTANT, borderValue=1)
        edge = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        ys, xs = np.nonzero(edge)
        with Image.open(path) as image:
            rgb_full = np.asarray(image.convert("RGB"))
        s = self.size
        crops, priors, targets, seams, weights = [], [], [], [], []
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
            sm = seam_full[y0:y1, x0:x1]
            e = edge[y0:y1, x0:x1]
            d = cv2.distanceTransform((1 - e).astype(np.uint8), cv2.DIST_L2, 3)
            wgt = np.where(d <= self.band, 1.0, 0.10).astype(np.float32)
            ph, pw = s - x.shape[1], s - x.shape[2]
            if ph or pw:
                x = np.pad(x, ((0, 0), (0, ph), (0, pw)), mode="edge")
                t = np.pad(t, ((0, ph), (0, pw)))
                sm = np.pad(sm, ((0, ph), (0, pw)))
                wgt = np.pad(wgt, ((0, ph), (0, pw)))
            prior = make_perturbed_prior(t)
            rot_k = int(np.random.randint(4))
            hflip = bool(np.random.rand() < 0.5)
            crops.append(apply_d4(x, rot_k, hflip))
            priors.append(apply_d4(prior, rot_k, hflip))
            targets.append(apply_d4(t, rot_k, hflip))
            seams.append(apply_d4(sm, rot_k, hflip))
            weights.append(apply_d4(wgt, rot_k, hflip))
        return (
            torch.from_numpy(np.stack(crops)),
            torch.from_numpy(np.stack(priors))[:, None],
            torch.from_numpy(np.stack(targets))[:, None],
            torch.from_numpy(np.stack(seams))[:, None],
            torch.from_numpy(np.stack(weights))[:, None],
        )


def collate(items):
    return tuple(torch.cat(parts) for parts in zip(*items))


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda")
    train_examples, _ = native_examples(args.data, args.split)
    data = EdgeCropsV2(train_examples, args.maps, args.crop, args.per_image, args.band)
    model = EdgeNetV2(args.width).to(device, memory_format=torch.channels_last)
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
        for x, prior, t, seam, wgt in loader:
            x = x.to(device, non_blocking=True)
            prior = prior.to(device, non_blocking=True)
            t = t.to(device, non_blocking=True).float()
            seam = seam.to(device, non_blocking=True).float()
            wgt = wgt.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(x, prior)
            main_logits = logits[:, 0:1].float()
            aux_logits = logits[:, 1:2].float()
            bce = (F.binary_cross_entropy_with_logits(main_logits, t, reduction="none") * wgt).sum() / wgt.sum()
            probs = main_logits.sigmoid()
            inter = (probs * t).sum(dim=(1, 2, 3))
            pred_s = probs.sum(dim=(1, 2, 3))
            act_s = t.sum(dim=(1, 2, 3))
            iou = (inter + 1.0) / (pred_s + act_s - inter + 1.0)
            rec = (inter + 1.0) / (act_s + 1.0)
            score_loss = (1.0 - (0.7 * iou + 0.3 * rec)).mean()
            aux_loss = F.binary_cross_entropy_with_logits(aux_logits, seam)
            loss = bce + 0.25 * score_loss + 0.20 * aux_loss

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
    model = EdgeNetV2(state["config"]["width"])
    model.load_state_dict(state["model"])
    return model.to(device, memory_format=torch.channels_last).eval()


def tta_transforms(tta):
    if tta == 1:
        return ((0, False),)
    if tta == 4:
        return ((0, False), (0, True), (2, False), (2, True))
    if tta == 8:
        return tuple((k, f) for k in range(4) for f in (False, True))
    raise ValueError(f"Unsupported --tta {tta}, expected 1, 4, or 8")


def _d4_tensor(t, k, flip):
    if k:
        t = torch.rot90(t, k, dims=(-2, -1))
    if flip:
        t = t.flip(-1)
    return t


def _inv_d4_tensor(t, k, flip):
    if flip:
        t = t.flip(-1)
    if k:
        t = torch.rot90(t, (4 - k) % 4, dims=(-2, -1))
    return t


@torch.inference_mode()
def refine_probability_v2(model, rgb, base_p, maps_dir, image_id, region, device,
                          tile=512, margin=64, tta=4):
    """Refiner probability (H x W float32, NaN outside computed tiles) on tiles covering `region`."""
    height, width = region.shape
    out = np.full((height, width), np.nan, np.float32)
    step = tile - 2 * margin
    ops = tta_transforms(tta)
    for y in range(0, height, step):
        for x in range(0, width, step):
            cy0, cx0 = y, x
            cy1, cx1 = min(y + step, height), min(x + step, width)
            if not region[cy0:cy1, cx0:cx1].any():
                continue
            y0, x0 = max(0, cy0 - margin), max(0, cx0 - margin)
            y1, x1 = min(height, cy1 + margin), min(width, cx1 + margin)
            crop = with_maps(rgb[y0:y1, x0:x1].transpose(2, 0, 1), maps_dir, image_id, y0, y1, x0, x1)
            crop_p = base_p[y0:y1, x0:x1][None]
            ph, pw = (-crop.shape[1]) % 16, (-crop.shape[2]) % 16
            if ph or pw:
                crop = np.pad(crop, ((0, 0), (0, ph), (0, pw)), mode="edge")
                crop_p = np.pad(crop_p, ((0, 0), (0, ph), (0, pw)), mode="edge")
            tx = torch.from_numpy(np.ascontiguousarray(crop)).to(device)
            tp = torch.from_numpy(np.ascontiguousarray(crop_p)).to(device)
            if tta == 8:
                # 8-way D4 requires square inputs when k=1 or 3 if H != W; pad to square
                ch, cw = tx.shape[-2], tx.shape[-1]
                ms = max(ch, cw)
                if ch != cw:
                    tx = F.pad(tx, (0, ms - cw, 0, ms - ch), mode="replicate")
                    tp = F.pad(tp, (0, ms - cw, 0, ms - ch), mode="replicate")
                bx = torch.stack([_d4_tensor(tx, k, fl) for k, fl in ops])
                bp = torch.stack([_d4_tensor(tp, k, fl) for k, fl in ops])
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = model(bx, bp)[:, 0].float().sigmoid()
                acc = sum(_inv_d4_tensor(logits[i], k, fl) for i, (k, fl) in enumerate(ops)) / len(ops)
                p = acc[:ch, :cw].cpu().numpy()
            else:
                bx = torch.stack([_d4_tensor(tx, k, fl) for k, fl in ops])
                bp = torch.stack([_d4_tensor(tp, k, fl) for k, fl in ops])
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = model(bx, bp)[:, 0].float().sigmoid()
                acc = sum(_inv_d4_tensor(logits[i], k, fl) for i, (k, fl) in enumerate(ops)) / len(ops)
                p = acc.cpu().numpy()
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


BANDS = (4, 6, 8, 10, 12, 16)
MIXES = (0.5, 0.75, 1.0)
REF_THRS = (0.30, 0.34, 0.38, 0.40, 0.42, 0.45)
OPEN_BANDS = (6, 8, 12, 16)
OPEN_MIXES = (0.75, 1.0)
OPEN_THRS = (0.30, 0.34, 0.38, 0.40, 0.42)
OPEN_RS = (3, 4)


def _apply_open(mask, open_r):
    if open_r <= 0 or not mask.any():
        return mask
    ys, xs = np.nonzero(mask)
    pad = open_r + 1
    y0, y1 = max(0, int(ys.min()) - pad), min(mask.shape[0], int(ys.max()) + pad + 1)
    x0, x1 = max(0, int(xs.min()) - pad), min(mask.shape[1], int(xs.max()) + pad + 1)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * open_r + 1, 2 * open_r + 1))
    sub = cv2.morphologyEx(mask[y0:y1, x0:x1].astype(np.uint8), cv2.MORPH_OPEN, ker).astype(bool)
    if not sub.any():
        return mask
    out = np.zeros_like(mask)
    out[y0:y1, x0:x1] = sub
    return out


def combine_mask(base_p, ref_p, dist, band, mix, base_thr, ref_thr, mode="band", open_r=0):
    sel = (dist <= band) & ~np.isnan(ref_p)
    p = base_p.copy()
    p[sel] = (1.0 - mix) * base_p[sel] + mix * ref_p[sel]
    if mode == "band":
        mask = base_p >= base_thr
        mask[sel] = p[sel] >= ref_thr
    else:
        mask = p >= ref_thr
    if open_r > 0:
        mask = _apply_open(mask, open_r)
    return mask


def _score_counts(tp, pred_sum, gt_sum):
    union = pred_sum + gt_sum - tp
    iou = tp / union if union else 1.0
    recall = tp / gt_sum if gt_sum else float(pred_sum == 0)
    return float(0.7 * iou + 0.3 * recall)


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
        ref_p = refine_probability_v2(
            model, rgb, base_p, args.maps, image_id, dist <= max_band, device, tta=args.tta
        )
        base_mask = base_p >= args.threshold
        if not base_mask.any():
            base_mask[:] = True
        row = {"id": image_id, "base": score(base_mask, gt)}

        # Fast exact scoring for open_r=0 using inside/outside max_band decomposition
        roi = (dist <= max_band) & ~np.isnan(ref_p)
        out_roi = ~roi
        gt_sum = int(gt.sum())
        gt_roi = gt[roi]
        bp_roi = base_p[roi]
        rp_roi = ref_p[roi]
        d_roi = dist[roi]

        # Base counts outside roi for each threshold
        out_counts = {}
        for rthr in REF_THRS:
            om = base_p[out_roi] >= (args.threshold if rthr is None else rthr)
            out_counts[rthr] = (int((om & gt[out_roi]).sum()), int(om.sum()))
        om_base = base_p[out_roi] >= args.threshold
        out_base = (int((om_base & gt[out_roi]).sum()), int(om_base.sum()))

        for band in BANDS:
            bmask = d_roi <= band
            not_b = ~bmask
            bp_nb = bp_roi[not_b]
            gt_nb = gt_roi[not_b]
            nb_base_tp = int(((bp_nb >= args.threshold) & gt_nb).sum())
            nb_base_pr = int((bp_nb >= args.threshold).sum())
            nb_thr = {rt: (int(((bp_nb >= rt) & gt_nb).sum()), int((bp_nb >= rt).sum())) for rt in REF_THRS}

            bp_b = bp_roi[bmask]
            rp_b = rp_roi[bmask]
            gt_b = gt_roi[bmask]
            for mix in MIXES:
                blend_b = (1.0 - mix) * bp_b + mix * rp_b
                for rthr in REF_THRS:
                    sel_b = blend_b >= rthr
                    b_tp = int((sel_b & gt_b).sum())
                    b_pr = int(sel_b.sum())

                    # mode = band
                    tp1 = out_base[0] + nb_base_tp + b_tp
                    pr1 = out_base[1] + nb_base_pr + b_pr
                    row[f"band_b{band}_m{mix}_t{rthr}_o0"] = (
                        _score_counts(tp1, pr1, gt_sum) if pr1 else 0.7 * (gt_sum / (h * w)) + 0.3
                    )

                    # mode = global
                    tp2 = out_counts[rthr][0] + nb_thr[rthr][0] + b_tp
                    pr2 = out_counts[rthr][1] + nb_thr[rthr][1] + b_pr
                    row[f"global_b{band}_m{mix}_t{rthr}_o0"] = (
                        _score_counts(tp2, pr2, gt_sum) if pr2 else 0.7 * (gt_sum / (h * w)) + 0.3
                    )

                    if band in OPEN_BANDS and mix in OPEN_MIXES and rthr in OPEN_THRS:
                        for mode in ("band", "global"):
                            for opr in OPEN_RS:
                                m = combine_mask(base_p, ref_p, dist, band, mix, args.threshold, rthr, mode, opr)
                                if not m.any():
                                    m[:] = True
                                row[f"{mode}_b{band}_m{mix}_t{rthr}_o{opr}"] = score(m, gt)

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

    print(f"all images ({len(results)}): base={all_base:.5f}, best={best} -> {all_best:.5f} ({all_best - all_base:+.5f})")
    print(f"first half ({half}): {first[best]:.5f}; second half ({len(results) - half}): "
          f"base={second_base:.5f} -> {second_best:.5f} ({second_best - second_base:+.5f})")
    top5 = sorted(first.items(), key=lambda kv: -kv[1])[:5]
    for k, v in top5:
        s2 = float(np.mean([x[k] for x in results[half:]]))
        sa = float(np.mean([x[k] for x in results]))
        print(f"  top: {k:32s} h1={v:.5f} h2={s2:.5f} all={sa:.5f}")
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
        image_id, h, w = r["ID"], int(r["height"]), int(r["width"])
        base_p = cv2.imread(str(args.probs / f"{image_id}.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        dist = edge_distance(base_p >= args.base_threshold)
        with Image.open(args.images / f"{image_id}.webp") as image:
            rgb = np.asarray(image.convert("RGB"))
        ref_p = refine_probability_v2(
            model, rgb, base_p, args.maps, image_id, dist <= args.band, device, tta=args.tta
        )
        mask = combine_mask(
            base_p, ref_p, dist, args.band, args.mix, args.base_threshold,
            args.ref_threshold, mode=args.mode, open_r=args.open_r
        )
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
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", type=Path, required=True)
    t.add_argument("--split", type=Path, required=True)
    t.add_argument("--maps", type=Path, required=True)
    t.add_argument("--output", type=Path, required=True)
    t.add_argument("--crop", type=int, default=512)
    t.add_argument("--per-image", type=int, default=4)
    t.add_argument("--images-per-batch", type=int, default=2)
    t.add_argument("--band", type=float, default=12.0)
    t.add_argument("--width", type=int, default=48)
    t.add_argument("--epochs", type=int, default=20)
    t.add_argument("--lr", type=float, default=1.5e-3)
    t.add_argument("--workers", type=int, default=8)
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
    a.add_argument("--ref-threshold", type=float, default=0.40)
    a.add_argument("--mode", choices=("band", "global"), default="band")
    a.add_argument("--open-r", type=int, default=0)
    a.add_argument("--tta", type=int, default=4)
    a.set_defaults(func=apply)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
