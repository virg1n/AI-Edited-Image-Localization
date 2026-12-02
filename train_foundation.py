"""Fine-tune pretrained forgery and vision models on the shared CS4487 split."""

import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from data import CachedDataset
from train import save_checkpoint, train_epoch, validate


class Detective(nn.Module):
    def __init__(self, package):
        super().__init__()
        sys.path.insert(0, str(package.resolve()))
        from detectivesam_inference.dataset import build_streams
        from detectivesam_inference.runtime import DetectiveSAMRunner
        from torchvision.transforms.functional import to_tensor

        runner = DetectiveSAMRunner(device="cpu")
        self.detector = runner.model
        self.transform = self.detector.transforms.transforms
        self.stream_type = runner.config.perturbation_type
        self.intensity = runner.config.perturbation_intensity
        self.build_streams = build_streams
        self.to_tensor = to_tensor
        self.detector.requires_grad_(False)
        for module in (self.detector.adapters, self.detector.evidence_builder,
                       self.detector.mask_adapter):
            module.requires_grad_(True)

    def train(self, mode=True):
        super().train(mode)
        for module in (self.detector.encoder, self.detector.decoder,
                       self.detector.sam_prompt_encoder):
            module.eval()
        return self

    def forward(self, images):
        original, disturbances = [], []
        for array in images.detach().permute(0, 2, 3, 1).contiguous().cpu().numpy():
            image = Image.fromarray(array)
            seed = int(array.sum()) % (2**31)
            original.append(self.transform(self.to_tensor(image)))
            streams = self.build_streams(image, self.stream_type, self.intensity, seed)
            disturbances.append([self.transform(stream) for stream in streams])
        original = torch.stack(original).to(images.device)
        streams = [torch.stack(items).to(images.device) for items in zip(*disturbances)]
        return self.detector(original, streams)


class DINO(nn.Module):
    def __init__(self, checkpoint):
        super().__init__()
        from transformers import AutoModel

        self.backbone = AutoModel.from_pretrained(checkpoint, attn_implementation="sdpa")
        config = self.backbone.config
        self.patch_size = config.patch_size
        self.prefix = 1 + config.num_register_tokens
        self.decoder = nn.Sequential(
            nn.Conv2d(config.hidden_size, 128, 3, padding=1), nn.GroupNorm(8, 128), nn.GELU(),
            nn.ConvTranspose2d(128, 64, 4, stride=4), nn.GroupNorm(8, 64), nn.GELU(),
            nn.Conv2d(64, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, 1, 1),
        )
        self.register_buffer("mean", torch.tensor([.485, .456, .406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([.229, .224, .225])[None, :, None, None])

    def forward(self, images):
        pixels = (images.float().div(255) - self.mean) / self.std
        tokens = self.backbone(pixel_values=pixels).last_hidden_state[:, self.prefix:]
        height, width = images.shape[-2:]
        grid = tokens.transpose(1, 2).reshape(images.size(0), -1, height // self.patch_size,
                                             width // self.patch_size)
        return F.interpolate(self.decoder(grid), (height, width), mode="bilinear", align_corners=False)


def main(args):
    device = torch.device("cuda")
    torch.set_num_threads(2)
    torch.manual_seed(4487)
    train_set = CachedDataset(args.cache, training=True)
    val_set = CachedDataset(args.cache, training=False)
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "last.pth").exists():
        raise SystemExit("Choose a fresh output directory")
    if args.model == "detective":
        model = Detective(args.package)
        groups = [{"params": (p for p in model.parameters() if p.requires_grad), "lr": 3e-5}]
    else:
        model = DINO(args.dino_checkpoint)
        groups = [{"params": model.backbone.parameters(), "lr": 1e-5},
                  {"params": model.decoder.parameters(), "lr": 3e-4}]
    model.to(device)
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    scaler = torch.amp.GradScaler("cuda")
    options = {"batch_size": args.batch_size, "num_workers": 3, "pin_memory": True}
    validation = DataLoader(val_set, **options)
    history, best_score = [], -1
    print(f"{args.model} | {torch.cuda.get_device_name()} | 512px FP16 | "
          f"{len(train_set)}/{len(val_set)} | {args.epochs} epochs", flush=True)
    for epoch in range(1, args.epochs + 1):
        generator = torch.Generator().manual_seed(4487 + epoch)
        batches = DataLoader(train_set, shuffle=True, generator=generator, **options)
        loss = train_epoch(model, batches, optimizer, scaler, device, True, epoch, 100)
        validation_loss, best, sweep = validate(model, validation, device, True)
        scheduler.step()
        row = {"epoch": epoch, "train_loss": loss, "val_loss": validation_loss,
               **best, "thresholds": sweep}
        history.append(row)
        checkpoint = {"model": model.state_dict(), "epoch": epoch, "metrics": best}
        if best["score"] > best_score:
            best_score = best["score"]
            save_checkpoint(args.output / "model.pth", checkpoint)
        save_checkpoint(args.output / "last.pth", checkpoint)
        temporary = args.output / "history.tmp"
        temporary.write_text(json.dumps(history, indent=2))
        temporary.replace(args.output / "history.json")
        print(json.dumps({key: value for key, value in row.items() if key != "thresholds"}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("detective", "dinov3"))
    parser.add_argument("--cache", type=Path, default=Path("cache-512"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--package", type=Path, default=Path("foundation/detective"))
    parser.add_argument("--dino-checkpoint", default="facebook/dinov3-vits16-pretrain-lvd1689m")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=1)
    main(parser.parse_args())
