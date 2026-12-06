#!/usr/bin/env python3
"""ConvNeXt-Base + YCbCr LUT forensic model (Stage 1) with train, eval, dump-probs, and CPU smoke test."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

from data import decode_rle, read_csv
from edge_refiner_v2b import _score_counts
from native_tiles import native_examples, tiled_logits
from train import save_checkpoint, save_history, segmentation_loss, validate
from train_convnext import ConvNeXtMaSeg, D4NativeTiles
from ycbcr_lut import get_or_build_lut


class ConvNeXtLutSeg(ConvNeXtMaSeg):
    """Extends ConvNeXtMaSeg with GPU-resident libjpeg YCbCr LUT mismatch features."""

    def __init__(
        self,
        pretrained: bool = True,
        grad_checkpoint: bool = True,
        lut_path: Path | None = None,
        lut_dropout: float = 0.15,
    ):
        super().__init__(pretrained=pretrained, grad_checkpoint=grad_checkpoint)
        lut_bool = get_or_build_lut(lut_path, "libjpeg")
        self.register_buffer("lut_table", torch.from_numpy(lut_bool), persistent=False)
        self.lut_dropout = float(lut_dropout)

        dims0 = 128
        self.lut_enc = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(32, dims0, 3, stride=2, padding=1),
        )
        nn.init.zeros_(self.lut_enc[2].weight)
        nn.init.zeros_(self.lut_enc[2].bias)

        self.lut_detail = nn.Sequential(
            nn.Conv2d(4, 16, 3, padding=1),
            nn.GroupNorm(4, 16),
            nn.GELU(),
            nn.Conv2d(16, 1, 1),
        )
        nn.init.zeros_(self.lut_detail[3].weight)
        nn.init.zeros_(self.lut_detail[3].bias)

    def _lut_features(self, inputs: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            if inputs.dtype == torch.uint8:
                rgb_u8 = inputs[:, :3].long()
            else:
                rgb_u8 = (inputs[:, :3].clamp(0.0, 1.0) * 255.0).round().to(torch.long)
            r, g, b = rgb_u8[:, 0], rgb_u8[:, 1], rgb_u8[:, 2]
            miss = (~self.lut_table[r, g, b]).unsqueeze(1).float()
            f1 = miss - 0.5
            f9 = F.avg_pool2d(miss, 9, stride=1, padding=4)
            f33 = F.avg_pool2d(miss, 33, stride=1, padding=16)
            feats = torch.cat([f1, f9, f33], dim=1)
            if self.training and self.lut_dropout > 0.0:
                keep = (
                    torch.rand((feats.shape[0], 1, 1, 1), device=feats.device) >= self.lut_dropout
                ).to(feats.dtype)
                feats = feats * keep
            return feats

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        rgb = self.normalize(inputs)
        lut_feats = self._lut_features(inputs)
        with torch.autocast(device_type=rgb.device.type, enabled=False):
            residuals = F.conv2d(
                F.pad(rgb.float(), (2, 2, 2, 2), mode="reflect"),
                self.kernels,
                groups=3,
            )
        stem = (
            self.backbone.features[0](rgb)
            + self.detail(residuals.to(rgb.dtype))
            + self.lut_enc(lut_feats.to(rgb.dtype))
        )
        s1 = self._run_stage(self.backbone.features[1], stem)
        s2 = self._run_stage(self.backbone.features[3], self.backbone.features[2](s1))
        s3 = self._run_stage(self.backbone.features[5], self.backbone.features[4](s2))
        s4 = self._run_stage(self.backbone.features[7], self.backbone.features[6](s3))

        p4 = self.lat[3](s4)
        p3 = self.smooth[2](
            self.lat[2](s3) + F.interpolate(p4, size=s3.shape[-2:], mode="bilinear", align_corners=False)
        )
        p2 = self.smooth[1](
            self.lat[1](s2) + F.interpolate(p3, size=s2.shape[-2:], mode="bilinear", align_corners=False)
        )
        p1 = self.smooth[0](
            self.lat[0](s1) + F.interpolate(p2, size=s1.shape[-2:], mode="bilinear", align_corners=False)
        )
        decoded = self.fuse(p1)
        coarse = self.classifier(decoded)
        base_logits = self.detail_head(rgb, decoded, coarse)
        delta = self.lut_detail(torch.cat([base_logits, lut_feats.to(base_logits.dtype)], dim=1))
        return base_logits + delta


def _load_warm_start(model: nn.Module, path: Path) -> None:
    state = torch.load(path, map_location="cpu", weights_only=True)
    sd = state["model"] if "model" in state else state
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"warm-start from {path}: missing={missing}, unexpected={unexpected}", flush=True)


def run_smoke_cpu(lut_cache: Path | None) -> None:
    lut_file = (lut_cache / "lut_libjpeg.npy") if lut_cache is not None else None
    model = ConvNeXtLutSeg(pretrained=False, grad_checkpoint=False, lut_path=lut_file, lut_dropout=0.15)
    model.train()
    x_u8 = torch.randint(0, 256, (2, 3, 256, 256), dtype=torch.uint8)
    x_f = x_u8.float() / 255.0
    out_u8 = model(x_u8)
    assert out_u8.shape == (2, 1, 256, 256), f"Unexpected shape: {out_u8.shape}"
    loss = out_u8.pow(2).mean()
    loss.backward()
    assert model.lut_enc[2].weight.grad is not None, "No gradient on lut_enc"
    assert model.lut_detail[3].weight.grad is not None, "No gradient on lut_detail"

    model.eval()
    with torch.no_grad():
        e_u8 = model(x_u8)
        e_f = model(x_f)
        max_diff = (e_u8 - e_f).abs().max().item()
    print(f"smoke_cpu OK: shape={tuple(out_u8.shape)}, uint8_vs_float_diff={max_diff:.6f}", flush=True)


@torch.inference_mode()
def dump_probs(args: argparse.Namespace) -> None:
    device = torch.device("cuda")
    lut_file = args.lut_cache / "lut_libjpeg.npy"
    model = ConvNeXtLutSeg(
        pretrained=False,
        grad_checkpoint=False,
        lut_path=lut_file,
        lut_dropout=0.0,
    )
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    sd = state["model"] if "model" in state else state
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"loaded {args.checkpoint}: missing={missing}, unexpected={unexpected}", flush=True)
    model = model.to(device, memory_format=torch.channels_last).eval()

    rows = read_csv(args.rows)
    row_by_id = {r["ID"]: r for r in rows}
    if args.ids_file is not None:
        ids = [line.strip() for line in args.ids_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        ids = [r["ID"] for r in rows]

    args.dump_probs.mkdir(parents=True, exist_ok=True)
    overlap = int(round(args.tile_size * args.overlap_frac))
    flips = (
        lambda x: x,
        lambda x: torch.flip(x, dims=[-1]),
        lambda x: torch.flip(x, dims=[-2]),
        lambda x: torch.flip(x, dims=[-2, -1]),
    )
    n_tta = max(1, min(4, args.tta))
    t0 = time.monotonic()

    for idx, image_id in enumerate(ids, 1):
        out_path = args.dump_probs / f"{image_id}.png"
        if not out_path.exists():
            with Image.open(args.images / f"{image_id}.webp") as im:
                arr = np.asarray(im.convert("RGB"))
            img_t = torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1).unsqueeze(0).to(device)
            acc = None
            for k in range(n_tta):
                op = flips[k]
                aug = op(img_t)
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = tiled_logits(model, aug, args.tile_size, overlap, args.batch_size)
                probs = op(logits.float().sigmoid())
                acc = probs if acc is None else (acc + probs)
            prob_np = (acc / n_tta)[0, 0].cpu().numpy()
            u8 = np.clip(np.round(prob_np * 255.0), 0, 255).astype(np.uint8)
            tmp_path = args.dump_probs / f".{image_id}.tmp.png"
            cv2.imwrite(str(tmp_path), u8)
            os.replace(tmp_path, out_path)
        if idx % 50 == 0 or idx == len(ids):
            print(f"dump_probs {idx}/{len(ids)} ({time.monotonic() - t0:.0f}s)", flush=True)

    # Evaluate raw dumped PNGs if GT annotations exist in rows
    if rows and "annotation" in rows[0]:
        thrs = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55]
        scores_by_thr: dict[float, list[float]] = {t: [] for t in thrs}
        for image_id in ids:
            r = row_by_id[image_id]
            h, w = int(r["height"]), int(r["width"])
            gt = decode_rle(r["annotation"], h, w).astype(bool)
            gt_sum = int(gt.sum())
            p = cv2.imread(str(args.dump_probs / f"{image_id}.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
            for t in thrs:
                m = p >= t
                sc = (
                    _score_counts(int((m & gt).sum()), int(m.sum()), gt_sum)
                    if m.any()
                    else 0.7 * (gt_sum / (h * w)) + 0.3
                )
                scores_by_thr[t].append(sc)
        means = {t: float(np.mean(v)) for t, v in scores_by_thr.items()}
        best_thr = max(means, key=means.get)
        best_score = means[best_thr]
        print(f"RAW_VAL_EVAL best_thr={best_thr:.2f} raw_val_score={best_score:.5f}", flush=True)
        for t in thrs:
            print(f"  thr={t:.2f} score={means[t]:.5f}", flush=True)
        if args.eval_json is not None:
            args.eval_json.parent.mkdir(parents=True, exist_ok=True)
            args.eval_json.write_text(
                json.dumps(
                    {
                        "raw_val_score": best_score,
                        "best_thr": best_thr,
                        "by_thr": {f"{t:.2f}": means[t] for t in thrs},
                        "num_images": len(ids),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )


def train_model(args: argparse.Namespace) -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    lut_file = args.lut_cache / "lut_libjpeg.npy"

    train_ex, val_ex = native_examples(args.data, args.split)
    train_ds = D4NativeTiles(train_ex, args.tile_size, training=True)
    val_ds = D4NativeTiles(val_ex, args.tile_size, training=False)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=max(1, args.workers // 2),
        pin_memory=True,
    )

    model = ConvNeXtLutSeg(
        pretrained=(args.warm_start is None),
        grad_checkpoint=True,
        lut_path=lut_file,
        lut_dropout=args.lut_dropout,
    ).to(device, memory_format=torch.channels_last)

    if args.warm_start is not None:
        _load_warm_start(model, args.warm_start)

    backbone_params = list(model.backbone.parameters())
    backbone_ids = {id(p) for p in backbone_params}
    head_params = [p for p in model.parameters() if id(p) not in backbone_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.lr * args.encoder_lr_scale},
            {"params": head_params, "lr": args.lr},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda")

    args.output.mkdir(parents=True, exist_ok=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config["native_tiles"] = {"size": args.tile_size, "overlap": args.tile_overlap}
    (args.output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    best_score = -1.0
    history = []
    warmup_steps = max(1, args.warmup_epochs * len(train_loader)) if args.warmup_epochs > 0 else 0
    scheduled = [g["lr"] for g in optimizer.param_groups]
    tiles = (args.tile_size, args.tile_overlap, args.batch_size)

    for epoch in range(1, args.epochs + 1):
        t0 = time.monotonic()
        model.train()
        running = 0.0
        for step, (images, masks) in enumerate(train_loader, 1):
            done = (epoch - 1) * len(train_loader) + step
            if warmup_steps > 0 and done <= warmup_steps:
                for g, rate in zip(optimizer.param_groups, scheduled):
                    g["lr"] = rate * done / warmup_steps
            images = images.to(device, non_blocking=True, memory_format=torch.channels_last)
            masks = masks.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(images)
            loss = segmentation_loss(logits, masks, score_weight=0.25)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            running += loss.item()
            if step == 1 or step % 200 == 0:
                print(
                    f"epoch={epoch} step={step}/{len(train_loader)} loss={running / step:.4f} "
                    f"{time.monotonic() - t0:.0f}s",
                    flush=True,
                )
        for g, rate in zip(optimizer.param_groups, scheduled):
            g["lr"] = rate
        scheduler.step()
        scheduled = [g["lr"] for g in optimizer.param_groups]
        train_loss = running / len(train_loader)
        record = {"epoch": epoch, "train_loss": train_loss, "train_s": time.monotonic() - t0}

        if epoch % args.eval_every == 0 or epoch == args.epochs:
            val_loss, best, _ = validate(model, val_loader, device, True, report_groups=True, tiles=tiles)
            record.update(val_loss=val_loss, **best)
            print(
                f"epoch={epoch} train_loss={train_loss:.4f} val_score={best['score']:.5f} "
                f"thr={best['threshold']:.2f} ({time.monotonic() - t0:.0f}s)",
                flush=True,
            )
            if best["score"] > best_score:
                best_score = best["score"]
                save_checkpoint(
                    args.output / "model.pth",
                    {"model": model.state_dict(), "config": config, "epoch": epoch, "val": best},
                )
        else:
            print(f"epoch={epoch} train_loss={train_loss:.4f} ({time.monotonic() - t0:.0f}s)", flush=True)

        history.append(record)
        save_history(args.output, history)
        save_checkpoint(
            args.output / "last.pth",
            {"model": model.state_dict(), "config": config, "epoch": epoch},
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-cpu", action="store_true")
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--split", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--warm-start", type=Path, default=None)
    parser.add_argument("--lut-cache", type=Path, default=None)
    parser.add_argument("--lut-dropout", type=float, default=0.15)
    parser.add_argument("--tile-size", type=int, default=1024)
    parser.add_argument("--tile-overlap", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--warmup-epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--encoder-lr-scale", type=float, default=0.25)
    parser.add_argument("--eval-every", type=int, default=1)
    parser.add_argument("--workers", type=int, default=6)

    # Inference / dump-probs mode
    parser.add_argument("--dump-probs", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--rows", type=Path, default=None)
    parser.add_argument("--images", type=Path, default=None)
    parser.add_argument("--ids-file", type=Path, default=None)
    parser.add_argument("--tta", type=int, default=4)
    parser.add_argument("--overlap-frac", type=float, default=0.5)
    parser.add_argument("--eval-json", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.smoke_cpu:
        run_smoke_cpu(args.lut_cache)
        return
    if args.dump_probs is not None:
        assert args.checkpoint and args.rows and args.images and args.lut_cache
        dump_probs(args)
        return
    assert args.data and args.split and args.output and args.lut_cache
    train_model(args)


if __name__ == "__main__":
    main()
