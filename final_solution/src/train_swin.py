"""Train a 3rd distinct backbone: Swin-V2-Base + Ma/SRM + FPN + FullResolutionHead
with D4 augmentations and small-edit oversampling (small_edit_power).
"""
import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision.models import Swin_V2_B_Weights, swin_v2_b

from model import FullResolutionHead, RGB_MEAN, RGB_STD, ma_filter_kernels
from native_tiles import native_examples
from train import save_checkpoint, save_history, segmentation_loss, small_edit_weights, validate
from train_convnext import D4NativeTiles, _conv_gn


class SwinV2MaSeg(nn.Module):
    def __init__(self, pretrained=True, grad_checkpoint=True):
        super().__init__()
        weights = Swin_V2_B_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = swin_v2_b(weights=weights)
        del self.backbone.head, self.backbone.avgpool, self.backbone.flatten, self.backbone.permute
        self.grad_checkpoint = grad_checkpoint

        dims = (128, 256, 512, 1024)
        self.register_buffer("mean", torch.tensor(RGB_MEAN)[None, :, None, None])
        self.register_buffer("std", torch.tensor(RGB_STD)[None, :, None, None])
        self.register_buffer("kernels", ma_filter_kernels().repeat(3, 1, 1, 1))
        self.detail = nn.Conv2d(self.kernels.shape[0], dims[0], 3, stride=4, padding=1, bias=False)
        nn.init.zeros_(self.detail.weight)

        fpn_dim = 256
        self.lat = nn.ModuleList([nn.Conv2d(c, fpn_dim, 1) for c in dims])
        self.smooth = nn.ModuleList([_conv_gn(fpn_dim, fpn_dim, 3) for _ in range(3)])
        self.fuse = _conv_gn(fpn_dim, fpn_dim, 3)
        self.classifier = nn.Conv2d(fpn_dim, 1, 1)
        self.detail_head = FullResolutionHead(fpn_dim)

    def normalize(self, inputs):
        rgb = inputs[:, :3].float()
        if inputs.dtype == torch.uint8:
            rgb = rgb / 255.0
        return (rgb - self.mean) / self.std

    def _run_stage(self, module, x):
        if self.grad_checkpoint and self.training and torch.is_grad_enabled():
            return checkpoint(module, x, use_reentrant=False)
        return module(x)

    def forward(self, inputs):
        rgb = self.normalize(inputs)
        with torch.autocast(device_type=rgb.device.type, enabled=False):
            residuals = F.conv2d(F.pad(rgb.float(), (2, 2, 2, 2), mode="reflect"), self.kernels, groups=3)
        # features[0] outputs NHWC (N, H/4, W/4, 128)
        stem = self.backbone.features[0](rgb)
        detail = self.detail(residuals.to(rgb.dtype)).permute(0, 2, 3, 1)
        stem = stem + detail

        x1 = self._run_stage(self.backbone.features[1], stem)
        x2 = self._run_stage(self.backbone.features[3], self.backbone.features[2](x1))
        x3 = self._run_stage(self.backbone.features[5], self.backbone.features[4](x2))
        x4 = self._run_stage(self.backbone.features[7], self.backbone.features[6](x3))
        x4 = self.backbone.norm(x4)

        s1 = x1.permute(0, 3, 1, 2).contiguous()
        s2 = x2.permute(0, 3, 1, 2).contiguous()
        s3 = x3.permute(0, 3, 1, 2).contiguous()
        s4 = x4.permute(0, 3, 1, 2).contiguous()

        p4 = self.lat[3](s4)
        p3 = self.smooth[2](self.lat[2](s3) + F.interpolate(p4, size=s3.shape[-2:], mode="bilinear", align_corners=False))
        p2 = self.smooth[1](self.lat[1](s2) + F.interpolate(p3, size=s2.shape[-2:], mode="bilinear", align_corners=False))
        p1 = self.smooth[0](self.lat[0](s1) + F.interpolate(p2, size=s1.shape[-2:], mode="bilinear", align_corners=False))
        decoded = self.fuse(p1)
        coarse = self.classifier(decoded)
        return self.detail_head(rgb, decoded, coarse)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tile-size", type=int, default=1024)
    parser.add_argument("--tile-overlap", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--lr", type=float, default=8e-5)
    parser.add_argument("--encoder-lr-scale", type=float, default=0.3)
    parser.add_argument("--warmup-epochs", type=int, default=1)
    parser.add_argument("--small-edit-power", type=float, default=0.5)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=4487)
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--smoke-cpu", action="store_true")
    args = parser.parse_args()

    if args.smoke_cpu:
        m = SwinV2MaSeg(pretrained=True, grad_checkpoint=False).eval()
        x = torch.randint(0, 256, (1, 3, 256, 256), dtype=torch.uint8)
        with torch.inference_mode():
            y = m(x)
        assert y.shape == (1, 1, 256, 256), y.shape
        print(f"SwinV2 CPU smoke OK: out={tuple(y.shape)} params={sum(p.numel() for p in m.parameters())/1e6:.1f}M", flush=True)
        return

    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    train_examples, val_examples = native_examples(args.data, args.split)
    train_set = D4NativeTiles(train_examples, args.tile_size, True)
    val_set = D4NativeTiles(val_examples, args.tile_size, False)
    sampler = None
    if args.small_edit_power > 0:
        weights = small_edit_weights(train_examples, args.small_edit_power)
        sampler = WeightedRandomSampler(weights, len(train_examples), replacement=True)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=(sampler is None),
                              sampler=sampler, num_workers=args.workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=1, shuffle=False,
                            num_workers=min(args.workers, 2), pin_memory=True)

    model = SwinV2MaSeg(pretrained=True, grad_checkpoint=True).to(device)
    backbone_params = list(model.backbone.parameters())
    backbone_ids = {id(p) for p in backbone_params}
    head_params = [p for p in model.parameters() if id(p) not in backbone_ids]
    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": args.lr * args.encoder_lr_scale},
        {"params": head_params, "lr": args.lr},
    ], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda")

    args.output.mkdir(parents=True, exist_ok=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config["native_tiles"] = {"size": args.tile_size, "overlap": args.tile_overlap}
    (args.output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    best_score = -1.0
    history = []
    warmup_steps = args.warmup_epochs * len(train_loader)
    scheduled = [g["lr"] for g in optimizer.param_groups]
    tiles = (args.tile_size, args.tile_overlap, args.batch_size)

    for epoch in range(1, args.epochs + 1):
        t0 = time.monotonic()
        model.train()
        running = 0.0
        for step, (images, masks) in enumerate(train_loader, 1):
            done = (epoch - 1) * len(train_loader) + step
            if done <= warmup_steps:
                for g, rate in zip(optimizer.param_groups, scheduled):
                    g["lr"] = rate * done / warmup_steps
            images = images.to(device, non_blocking=True)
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
            if step == 1 or step % 250 == 0:
                print(f"epoch={epoch} step={step}/{len(train_loader)} loss={running/step:.4f} "
                      f"{time.monotonic()-t0:.0f}s", flush=True)
        for g, rate in zip(optimizer.param_groups, scheduled):
            g["lr"] = rate
        scheduler.step()
        scheduled = [g["lr"] for g in optimizer.param_groups]
        train_loss = running / len(train_loader)
        record = {"epoch": epoch, "train_loss": train_loss, "train_s": time.monotonic() - t0}

        if epoch % args.eval_every == 0 or epoch == args.epochs:
            val_loss, best, _ = validate(model, val_loader, device, True, report_groups=True, tiles=tiles)
            record.update(val_loss=val_loss, **best)
            print(f"epoch={epoch} train_loss={train_loss:.4f} val_score={best['score']:.5f} "
                  f"thr={best['threshold']:.2f} ({time.monotonic()-t0:.0f}s)", flush=True)
            if best["score"] > best_score:
                best_score = best["score"]
                save_checkpoint(args.output / "model.pth", {
                    "model": model.state_dict(), "config": config, "epoch": epoch, "val": best,
                })
        else:
            print(f"epoch={epoch} train_loss={train_loss:.4f} ({time.monotonic()-t0:.0f}s)", flush=True)

        history.append(record)
        save_history(args.output, history)
        save_checkpoint(args.output / "last.pth", {
            "model": model.state_dict(), "config": config, "epoch": epoch,
        })


if __name__ == "__main__":
    main()
