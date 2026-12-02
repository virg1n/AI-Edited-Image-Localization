"""Train one of the three CS4487 segmentation experiments."""

import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler

from data import CachedDataset, read_csv
from diffusion_maps import open_maps, split_hash
from forensic_features import within_tile_ranking
from model import (
    DIFFUSION_VARIANTS, SEGFORMER_CHECKPOINT, SEGFORMER_MA_VARIANT, VARIANTS,
    BinarySegFormer, UNetResNet34,
)
from native_tiles import NativeTiles, native_examples, tiled_logits


IGNORE = 255  # label value excluded from the loss (pseudo-label uncertainty band)
THRESHOLDS = (0.15, 0.20, 0.30, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70, 0.80, 0.90)


def lovasz_hinge(logits, target):
    """Binary Lovász hinge per sample, a convex surrogate of 1 - IoU.

    Berman et al., "The Lovász-Softmax loss", CVPR 2018, Eq. 9 and Alg. 1.
    """
    losses = []
    for sample_logits, sample_target in zip(logits.flatten(1), target.flatten(1)):
        errors = 1 - sample_logits * (2 * sample_target - 1)
        errors, order = errors.sort(descending=True)
        labels = sample_target[order]
        positives = labels.sum()
        intersection = positives - labels.cumsum(0)
        union = positives + (1 - labels).cumsum(0)
        jaccard = 1 - intersection / union
        gradient = torch.cat((jaccard[:1], jaccard[1:] - jaccard[:-1]))
        losses.append(torch.dot(F.relu(errors), gradient))
    return torch.stack(losses).mean()


def segmentation_loss(logits, mask, lovasz_weight=0, score_weight=0):
    target = mask.float()
    logits = logits.float()
    probabilities = logits.sigmoid()
    if score_weight:
        # Soft version of the competition metric per tile: 0.7 * IoU + 0.3 * recall.
        intersection = (probabilities * target).sum(dim=(1, 2, 3))
        predicted, actual = probabilities.sum(dim=(1, 2, 3)), target.sum(dim=(1, 2, 3))
        iou = (intersection + 1) / (predicted + actual - intersection + 1)
        recall = (intersection + 1) / (actual + 1)
        score_loss = (1 - (0.7 * iou + 0.3 * recall)).mean()
        bce = F.binary_cross_entropy_with_logits(logits, target)
        return (1 - score_weight) * bce + score_weight * score_loss
    if (mask == IGNORE).any():
        # Pseudo labels mark uncertain teacher pixels as IGNORE: drop them from BCE and Dice.
        valid = (mask != IGNORE).float()
        target = target * valid
        bce = (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * valid).sum() \
            / valid.sum().clamp_min(1)
        probabilities = probabilities * valid
    else:
        bce = F.binary_cross_entropy_with_logits(logits, target)
    intersection = (probabilities * target).sum(dim=(1, 2, 3))
    size = (probabilities + target).sum(dim=(1, 2, 3))
    dice_loss = (1 - (2 * intersection + 1) / (size + 1)).mean()
    loss = bce + dice_loss
    if lovasz_weight:
        loss = loss + lovasz_weight * lovasz_hinge(logits, target)
    return loss


def image_metrics(prediction, coverage):
    """Per-image IoU and recall at native size after nearest mask upsampling."""
    foreground, area = coverage.unbind(dim=1)
    true_positive = (prediction * foreground).sum(dim=(1, 2), dtype=torch.int64)
    predicted = (prediction * area).sum(dim=(1, 2), dtype=torch.int64)
    actual = foreground.sum(dim=(1, 2), dtype=torch.int64)
    union = predicted + actual - true_positive
    iou = torch.where(union > 0, true_positive / union.clamp_min(1), 1.0)
    recall = torch.where(actual > 0, true_positive / actual.clamp_min(1), predicted == 0)
    return torch.stack((iou, recall), dim=0)


def train_epoch(model, loader, optimizer, scaler, device, amp, epoch, log_every, primary=True,
                ranking_weight=0, clip_grad=0, warmup_epochs=0, lovasz_weight=0, score_weight=0,
                ema=None, ema_decay=0.999):
    model.train()
    running = torch.zeros((), device=device)
    samples = 0
    # Linear per-step warmup on top of the epoch-level cosine schedule. The scheduled
    # rates are restored afterwards because CosineAnnealingLR updates them recursively.
    scheduled = [group["lr"] for group in optimizer.param_groups]
    warmup_steps = warmup_epochs * len(loader)
    # One FP16 overflow in a forward pass would leave inf/NaN in the batch-norm running
    # statistics even though GradScaler skips the step. Keep a copy and roll back.
    norms = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    skipped = 0
    for step, batch in enumerate(loader, start=1):
        done = (epoch - 1) * len(loader) + step
        if done <= warmup_steps:
            for group, rate in zip(optimizer.param_groups, scheduled):
                group["lr"] = rate * done / warmup_steps
        images, masks, *context = batch
        images = images.to(device, non_blocking=True, memory_format=torch.channels_last)
        masks = masks.to(device, non_blocking=True)
        extra = {}
        if context:
            scene, boxes = context
            extra = {"scene": scene.to(device, non_blocking=True, memory_format=torch.channels_last),
                     "boxes": boxes.to(device, non_blocking=True)}
        optimizer.zero_grad(set_to_none=True)
        saved = [(m.running_mean.clone(), m.running_var.clone()) for m in norms]
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logits = model(images, **extra)
        loss = segmentation_loss(logits, masks, lovasz_weight, score_weight)
        if not torch.isfinite(loss):
            with torch.no_grad():
                for m, (mean, var) in zip(norms, saved):
                    m.running_mean.copy_(mean)
                    m.running_var.copy_(var)
            skipped += 1
            if primary:
                print(f"epoch={epoch} step={step}: non-finite loss, step skipped "
                      f"and batch-norm statistics restored ({skipped} this epoch)", flush=True)
            continue
        if ranking_weight:
            loss = loss + ranking_weight * within_tile_ranking(logits, masks)
        scaler.scale(loss).backward()
        if clip_grad:
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
        scaler.step(optimizer)
        scaler.update()
        if ema is not None:
            with torch.no_grad():
                source = model.module if hasattr(model, "module") else model
                for averaged, current in zip(ema.parameters(), source.parameters()):
                    averaged.lerp_(current, 1 - ema_decay)
                for averaged, current in zip(ema.buffers(), source.buffers()):
                    averaged.copy_(current)
        running += loss.detach() * images.size(0)
        samples += images.size(0)
        if primary and (step == 1 or step % log_every == 0):
            extra = f" grad_norm={grad_norm.item():.3f}" if clip_grad else ""
            print(f"epoch={epoch} step={step}/{len(loader)} loss={loss.item():.5f}"
                  f" lr={optimizer.param_groups[-1]['lr']:.2e}{extra}", flush=True)
    for group, rate in zip(optimizer.param_groups, scheduled):
        group["lr"] = rate
    aggregate = torch.stack((running, running.new_tensor(samples)))
    if dist.is_initialized():
        dist.all_reduce(aggregate)
    return (aggregate[0] / aggregate[1]).item()


@torch.inference_mode()
def validate(model, loader, device, amp, report_groups=False, tiles=None, distributed=False):
    model.eval()
    group_names = ("all", "clean", "small") if report_groups else ("all",)
    totals = torch.zeros((len(THRESHOLDS), 2, len(group_names)), device=device, dtype=torch.float64)
    counts = torch.zeros(len(group_names), dtype=torch.int64, device=device)
    loss_total = torch.zeros((), device=device)
    for images, masks, coverage, *scene in loader:
        images = images.to(device, non_blocking=True, memory_format=torch.channels_last)
        masks = masks.to(device, non_blocking=True)
        coverage = coverage.to(device, non_blocking=True)
        scene = scene[0].to(device, non_blocking=True) if scene else None
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            if tiles is None:
                logits = model(images)
            else:
                logits = tiled_logits(model, images, *tiles, scene=scene)
        loss_total += segmentation_loss(logits, masks) * images.size(0)
        probabilities = logits[:, 0].float().sigmoid()
        weights = torch.ones((images.size(0), 1), device=device, dtype=torch.bool)
        if report_groups:
            edited, area = coverage.sum(dim=(2, 3), dtype=torch.int64).unbind(dim=1)
            weights = torch.cat((weights, (edited == 0)[:, None],
                                 ((edited > 0) & (edited * 100 <= area))[:, None]), dim=1)
        counts += weights.sum(dim=0)
        weights = weights.to(torch.float64)
        for index, threshold in enumerate(THRESHOLDS):
            metrics = image_metrics(probabilities >= threshold, coverage)
            totals[index] += metrics.to(torch.float64) @ weights
    if distributed:
        for tensor in (totals, counts, loss_total):
            dist.all_reduce(tensor)
    means = (totals / counts.clamp_min(1)).tolist()
    group_sizes = counts.tolist()
    results = []
    for threshold, (ious, recalls) in zip(THRESHOLDS, means):
        iou, recall = ious[0], recalls[0]
        result = {"threshold": threshold, "miou": iou, "mrecall": recall,
                  "score": 0.7 * iou + 0.3 * recall}
        if report_groups:
            result["groups"] = {
                name: {"count": group_sizes[index], "miou": ious[index], "mrecall": recalls[index],
                       "score": 0.7 * ious[index] + 0.3 * recalls[index] if group_sizes[index] else None}
                for index, name in enumerate(group_names) if name != "all"
            }
        results.append(result)
    best = max(results, key=lambda row: (row["score"], -abs(row["threshold"] - 0.5)))
    return loss_total.item() / group_sizes[0], best, results


def small_edit_weights(examples, power, cap=4.0):
    """Sampling weight per image proportional to (edited area fraction)^-power.

    Weights are capped at `cap` times their median so a few tiny masks cannot dominate.
    """
    import numpy as np

    fractions = []
    for _, height, width, annotation in examples:
        lengths = np.fromstring(annotation, sep=" ", dtype=np.int64)[1::2] if annotation else []
        fractions.append(max(int(np.sum(lengths)) / (height * width), 1e-4))
    weights = np.asarray(fractions) ** -power
    weights = np.minimum(weights, cap * np.median(weights))
    return torch.as_tensor(weights / weights.sum(), dtype=torch.double)


def save_checkpoint(path, payload):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def save_history(directory, history):
    temporary = directory / "history.tmp"
    temporary.write_text(json.dumps(history, indent=2), encoding="utf-8")
    temporary.replace(directory / "history.json")


def run(args):
    device = torch.device(args.device)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = world_size > 1
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the V100 FP16 runs")
    if distributed:
        if device.type != "cuda":
            raise ValueError("Distributed training requires CUDA")
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
        backend = os.environ.get("DISTRIBUTED_BACKEND", "nccl")
        options = {"device_id": device} if backend == "nccl" else {}
        dist.init_process_group(backend=backend, **options)
    try:
        run_training(args, device, world_size)
    finally:
        if distributed:
            dist.destroy_process_group()


def run_training(args, device, world_size):
    amp = device.type == "cuda"
    distributed = world_size > 1
    rank = dist.get_rank() if distributed else 0
    primary = rank == 0
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    use_ma = args.variant == SEGFORMER_MA_VARIANT
    segformer = use_ma or args.variant in DIFFUSION_VARIANTS
    feature_channels = DIFFUSION_VARIANTS.get(args.variant, 0)
    feature_path = feature_settings = None
    if bool(feature_channels) != (args.features is not None):
        raise ValueError("--features is required only for the SegFormer VAE and diffusion variants")
    if feature_channels:
        split = json.loads((args.cache / "split.json").read_text(encoding="utf-8"))
        feature_path, feature_settings = open_maps(
            args.features, args.cache, len(split["train"]) + len(split["val"]), split["size"]
        )
    tiles = None
    if args.vae_maps is not None and (args.native_data is None or not use_ma or args.context_size):
        raise ValueError("--vae-maps requires native SegFormer + Ma without scene context")
    if args.native_data is not None:
        if not use_ma:
            raise ValueError("--native-data is supported by segformer-ma")
        if args.tile_size < 32 or args.tile_size % 32 or not 0 <= args.tile_overlap < args.tile_size:
            raise ValueError("Tile size must be a positive multiple of 32 with smaller nonnegative overlap")
        train_examples, val_examples = native_examples(args.native_data, args.cache / "split.json")
        if args.pseudo_labels:
            sizes = {row["ID"]: (int(row["height"]), int(row["width"]))
                     for row in read_csv(args.pseudo_sizes or args.native_data / "test.csv")}
            pseudo_dir = args.pseudo_images or args.native_data / "test" / "images"
            pseudo = [(pseudo_dir / f"{row['ID']}.webp",
                       *sizes[row["ID"]], row["Predicted"])
                      for row in read_csv(args.pseudo_labels) if row["Predicted"]]
            train_examples = list(train_examples) + pseudo * args.pseudo_repeat
            print(f"pseudo labels: {len(pseudo)} test images x{args.pseudo_repeat}", flush=True)
        if args.pseudo_masks:
            if args.pseudo_labels:
                raise ValueError("Use --pseudo-labels or --pseudo-masks, not both")
            sizes = {row["ID"]: (int(row["height"]), int(row["width"]))
                     for row in read_csv(args.pseudo_sizes or args.native_data / "test.csv")}
            pseudo_dir = args.pseudo_images or args.native_data / "test" / "images"
            pseudo = [(pseudo_dir / f"{path.stem}.webp", *sizes[path.stem], path)
                      for path in sorted(args.pseudo_masks.glob("*.png"))]
            train_examples = list(train_examples) + pseudo * args.pseudo_repeat
            print(f"pseudo masks (0/1/255): {len(pseudo)} test images x{args.pseudo_repeat}", flush=True)
        extra = []
        if args.extra_labels:
            # Synthetic Step1X edits (synth_edits.py): label = paste mask + 8 px, composed on the fly.
            root = args.extra_labels.parent
            for row in read_csv(args.extra_labels):
                source = ("synth", str(root / "originals" / f"{row['ID']}.jpg"),
                          str(root / "edited" / f"{row['ID']}.webp"), row["paste"])
                extra.append((source, int(row["height"]), int(row["width"]), row["annotation"]))
            print(f"synthetic: {len(extra)} images x{args.extra_repeat} for epochs 1-{args.extra_epochs}", flush=True)
        if args.vae_maps is not None:
            from native_vae import map_settings
            settings = map_settings(args.vae_maps)
            split = json.loads((args.cache / "split.json").read_text(encoding="utf-8"))
            if settings["csv_sha256"] != split["csv_sha256"]:
                raise ValueError("Native VAE maps were produced from a different dataset")
            missing = [path.stem for path, *_ in (*train_examples, *val_examples)
                       if not (args.vae_maps / f"{path.stem}.png").is_file()]
            if missing:
                raise FileNotFoundError(f"{len(missing)} missing VAE maps, first: {missing[0]}")
        train_set = NativeTiles(train_examples, args.tile_size, True, args.context_size,
                                args.jpeg_maps, args.vae_maps)
        mixed_set = NativeTiles(list(train_examples) + extra * args.extra_repeat, args.tile_size, True,
                                args.context_size, args.jpeg_maps, args.vae_maps) if extra else None
        val_set = NativeTiles(val_examples, args.tile_size, False, args.context_size,
                              args.jpeg_maps, args.vae_maps)
        sample_weights = None
        if args.small_edit_power:
            if world_size > 1:
                raise ValueError("--small-edit-power supports single-GPU training")
            sample_weights = small_edit_weights(train_examples, args.small_edit_power)
        tiles = (args.tile_size, args.tile_overlap, args.batch_size)
    else:
        if args.extra_labels:
            raise ValueError("--extra-labels requires --native-data")
        mixed_set = None
        train_set = CachedDataset(args.cache, True, feature_path, feature_channels)
        val_set = CachedDataset(args.cache, False, feature_path, feature_channels)
    args.output.mkdir(parents=True, exist_ok=True)
    last_path = args.output / "last.pth"
    config = {
        "variant": args.variant, "size": train_set.size, "epochs": args.epochs,
        "batch_size": args.batch_size, "seed": args.seed, "learning_rate": args.lr,
        "imagenet_pretrained": not args.from_scratch, "fp16_amp": amp,
        "split_sha256": split_hash(args.cache),
    }
    if distributed:
        config["world_size"] = world_size
    if tiles:
        config["native_tiles"] = {"size": args.tile_size, "overlap": args.tile_overlap}
    if segformer:
        del config["imagenet_pretrained"]
        config["segformer_checkpoint"] = None if args.from_scratch else args.segformer_checkpoint
        config["feature_maps"] = feature_settings
    if args.forensic or args.ranking_weight or args.warm_start:
        if not tiles:
            raise ValueError("Forensic training and warm start require native SegFormer + Ma")
        config["forensic"] = args.forensic
        config["ranking_weight"] = args.ranking_weight
        config["warm_start"] = str(args.warm_start) if args.warm_start else None
    if args.detail_head or args.context_size or args.encoder_lr_scale != 1:
        if not tiles:
            raise ValueError("The full-resolution head and scene context require native tiles")
        config["detail_head"] = args.detail_head
        config["context_size"] = args.context_size
        config["encoder_lr_scale"] = args.encoder_lr_scale
    if args.clip_grad or args.warmup_epochs:
        config["clip_grad"] = args.clip_grad
        config["warmup_epochs"] = args.warmup_epochs
    if args.lovasz_weight:
        config["lovasz_weight"] = args.lovasz_weight
    if args.foundation:
        if not tiles:
            raise ValueError("Foundation features require native tiles")
        config["foundation"] = args.foundation
    if args.small_edit_power:
        config["small_edit_power"] = args.small_edit_power
    if args.score_loss_weight or args.ema:
        config["score_loss_weight"] = args.score_loss_weight
        config["ema"] = args.ema
    if args.jpeg_maps:
        if not tiles:
            raise ValueError("--jpeg-maps requires native tiles")
        config["jpeg_maps"] = str(args.jpeg_maps)
    if args.vae_maps is not None:
        config["vae_maps"] = settings
    if args.pseudo_labels:
        config["pseudo_labels"] = str(args.pseudo_labels)
        config["pseudo_repeat"] = args.pseudo_repeat
    if args.pseudo_masks:
        config["pseudo_masks"] = str(args.pseudo_masks)
        config["pseudo_repeat"] = args.pseudo_repeat
    if args.extra_labels:
        config["extra_labels"] = str(args.extra_labels)
        config["extra_epochs"] = args.extra_epochs
        config["extra_repeat"] = args.extra_repeat
    if args.detail_head_wide:
        if not args.detail_head:
            raise ValueError("--detail-head-wide requires --detail-head")
        config["detail_head_wide"] = True
    if args.fuse_scale != 1:
        if not (args.detail_head or args.context_size or args.foundation):
            raise ValueError("--fuse-scale applies to the full-resolution head path")
        config["fuse_scale"] = args.fuse_scale
    history = []
    if args.resume and not last_path.is_file():
        raise ValueError(f"No saved checkpoint to resume at {last_path}")
    state = torch.load(last_path, map_location="cpu", weights_only=True) if args.resume else None
    if state is not None and state["config"] != config:
        raise ValueError("Resume settings differ from the original run")
    if state is None and (last_path.exists() or (args.output / "model.pth").exists()):
        raise ValueError(f"{args.output} already has checkpoints. Use --resume or a new directory")

    initial = None
    if state is None and args.warm_start:
        initial = torch.load(args.warm_start, map_location="cpu", weights_only=True)
        keys = ("variant", "split_sha256") + (() if args.warm_start_any_tiles else ("native_tiles",))
        for key in keys:
            if initial["config"][key] != config[key]:
                raise ValueError(f"Warm-start checkpoint differs in {key}")
    pretrained = state is None and initial is None and not args.from_scratch
    if segformer:
        model = BinarySegFormer(
            feature_channels, args.segformer_checkpoint if pretrained else None,
            config=(state or initial or {}).get("architecture"),
            use_ma=use_ma,
            forensic=args.forensic,
            detail_head=args.detail_head,
            context_size=args.context_size,
            foundation=args.foundation,
            fuse_scale=args.fuse_scale,
            detail_head_wide=args.detail_head_wide,
            jpeg=args.jpeg_maps is not None,
            vae=args.vae_maps is not None,
        )
    else:
        model = UNetResNet34(args.variant, pretrained=pretrained)
    if initial is not None:
        missing, unexpected = model.load_state_dict(initial["model"], strict=False)
        allowed_missing = {key for key in model.state_dict()
                           if any(branch in key for branch in (".proj.forensic.", ".proj.jpeg.", ".proj.vae."))}
        if set(missing) - allowed_missing or unexpected:
            raise ValueError(f"Incompatible warm-start parameters: {missing}, {unexpected}")
        del initial
    if args.grad_checkpoint:
        model.enable_encoder_checkpointing()
    model.to(device, memory_format=torch.channels_last)
    if args.encoder_lr_scale == 1:
        parameter_groups = model.parameters()
    else:
        # Pretrained MiT blocks move slower; the new Ma, head and context layers use --lr.
        pretrained_encoder, other = [], []
        for name, parameter in model.named_parameters():
            new_in_encoder = (".proj.detail." in name or ".proj.forensic." in name
                              or ".proj.jpeg." in name or ".proj.vae." in name)
            in_encoder = name.startswith("network.segformer.") and not new_in_encoder
            (pretrained_encoder if in_encoder else other).append(parameter)
        parameter_groups = [{"params": pretrained_encoder, "lr": args.lr * args.encoder_lr_scale},
                            {"params": other, "lr": args.lr}]
    optimizer = torch.optim.AdamW(parameter_groups, lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    if state is not None:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        history = state["history"]
        if primary:
            save_history(args.output, history)
        del state
    if primary:
        (args.output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    training_model = DistributedDataParallel(model, device_ids=[device.index]) if distributed else model
    ema_model = None
    if args.ema:
        if distributed:
            raise ValueError("--ema supports single-GPU training")
        import copy
        ema_model = copy.deepcopy(model).eval().requires_grad_(False)
    sampler = DistributedSampler(train_set, seed=args.seed) if distributed else None

    loader_options = {"batch_size": args.batch_size, "num_workers": args.workers,
                      "pin_memory": amp}
    if tiles:
        shard = Subset(val_set, range(rank, len(val_set), world_size))
        validation_loader = DataLoader(
            shard, batch_size=1, num_workers=min(2, args.workers), pin_memory=amp,
            persistent_workers=args.workers > 0,
        )
    elif primary:
        validation_loader = DataLoader(val_set, **loader_options)
    best_score = max((row["score"] for row in history), default=-1.0)
    gpu = torch.cuda.get_device_name(device) if amp else str(device)
    if primary:
        resolution = f"{train_set.size}px native tiles" if tiles else f"{train_set.size}px"
        print(f"{args.variant} | {world_size} x {gpu} | AMP={amp} | "
              f"train={len(train_set)} val={len(val_set)} | {resolution} | "
              f"{args.epochs} epochs", flush=True)
    for epoch in range(len(history) + 1, args.epochs + 1):
        start = time.monotonic()
        epoch_seed = args.seed + epoch + rank * args.epochs
        torch.manual_seed(epoch_seed)
        generator = torch.Generator().manual_seed(epoch_seed)
        epoch_set = mixed_set if mixed_set is not None and epoch <= args.extra_epochs else train_set
        if distributed:
            sampler = DistributedSampler(epoch_set, seed=args.seed)
        if sampler is not None:
            sampler.set_epoch(epoch)
        epoch_sampler = sampler
        if tiles and sample_weights is not None:
            epoch_sampler = torch.utils.data.WeightedRandomSampler(
                sample_weights, len(train_set), replacement=True, generator=generator)
        if primary and mixed_set is not None:
            print(f"epoch {epoch}: {len(epoch_set)} training images "
                  f"({'with' if epoch_set is mixed_set else 'without'} synthetic)", flush=True)
        train_loader = DataLoader(
            epoch_set, shuffle=epoch_sampler is None, sampler=epoch_sampler, generator=generator,
            **loader_options
        )
        lr = optimizer.param_groups[0]["lr"]
        loss = train_epoch(training_model, train_loader, optimizer, scaler, device, amp, epoch,
                           args.log_every, primary, args.ranking_weight, args.clip_grad,
                           args.warmup_epochs, args.lovasz_weight, args.score_loss_weight,
                           ema_model, args.ema or 0.999)
        scheduler.step()
        if not primary and not tiles:
            dist.barrier()
            continue

        validation_start = time.monotonic()
        distributed_validation = tiles is not None and distributed
        if distributed_validation:
            for buffer in model.buffers():
                dist.broadcast(buffer, src=0)
        scored = ema_model if ema_model is not None else model
        val_loss, metrics, sweep = validate(scored, validation_loader, device, amp, report_groups=segformer,
                                            tiles=tiles, distributed=distributed_validation)
        if not primary:
            dist.barrier()
            continue
        row = {"epoch": epoch, "train_loss": loss, "val_loss": val_loss, "lr": lr,
               "seconds": round(time.monotonic() - start, 2), **metrics, "thresholds": sweep}
        if args.vae_maps is not None and amp:
            row["peak_gpu_gib"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 3)
        if segformer:
            row["validation_seconds"] = round(time.monotonic() - validation_start, 2)
        history.append(row)
        payload = {"config": config, "model": scored.state_dict(), "metrics": metrics,
                   "epoch": epoch}
        if segformer:
            payload["architecture"] = model.network.config.to_dict()
        if metrics["score"] > best_score:
            best_score = metrics["score"]
            save_checkpoint(args.output / "model.pth", payload)
        save_checkpoint(last_path, {**payload, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                   "scheduler": scheduler.state_dict(),
                                   "scaler": scaler.state_dict(), "history": history})
        save_history(args.output, history)
        print(json.dumps({key: value for key, value in row.items() if key != "thresholds"}),
              flush=True)
        if distributed:
            dist.barrier()
    if primary:
        print(f"Finished {args.variant}. Best score {best_score:.6f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=(*VARIANTS, *DIFFUSION_VARIANTS, SEGFORMER_MA_VARIANT),
                        required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--features", type=Path)
    parser.add_argument("--native-data", type=Path)
    parser.add_argument("--tile-size", type=int, default=768)
    parser.add_argument("--tile-overlap", type=int, default=192)
    parser.add_argument("--segformer-checkpoint", default=SEGFORMER_CHECKPOINT)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=4487)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--from-scratch", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--warm-start", type=Path)
    parser.add_argument("--forensic", action="store_true")
    parser.add_argument("--ranking-weight", type=float, default=0)
    parser.add_argument("--detail-head", action="store_true",
                        help="Refine the SegFormer output with a native-resolution conv branch")
    parser.add_argument("--context-size", type=int, default=0,
                        help="Square whole-image thumbnail size for scene context (0 disables)")
    parser.add_argument("--encoder-lr-scale", type=float, default=1.0,
                        help="Learning-rate multiplier for the pretrained MiT encoder")
    parser.add_argument("--clip-grad", type=float, default=0,
                        help="Max global gradient norm after unscaling (0 disables)")
    parser.add_argument("--warmup-epochs", type=int, default=0,
                        help="Linear per-step learning-rate warmup length in epochs")
    parser.add_argument("--foundation", default=None,
                        help="Hugging Face id of a frozen ViT (e.g. facebook/dinov2-base) "
                             "whose features are added to SegFormer stages 3 and 4")
    parser.add_argument("--warm-start-any-tiles", action="store_true",
                        help="Allow --warm-start from a checkpoint trained with another tile size")
    parser.add_argument("--grad-checkpoint", action="store_true",
                        help="Recompute MiT encoder blocks in backward to fit larger tiles")
    parser.add_argument("--small-edit-power", type=float, default=0,
                        help="Sample images with probability ~ (edited area)^-power (0 = uniform)")
    parser.add_argument("--detail-head-wide", action="store_true",
                        help="Wider full-resolution head with Ma residuals and stage-1 features")
    parser.add_argument("--fuse-scale", type=float, default=1.0,
                        help="Scale the decoder fuse-conv input (batch norm follows, so the "
                             "function is unchanged); e.g. 0.0625 for 16x FP16 headroom")
    parser.add_argument("--lovasz-weight", type=float, default=0,
                        help="Weight of the per-tile Lovász hinge IoU loss added to BCE + Dice")
    parser.add_argument("--score-loss-weight", type=float, default=0,
                        help="Replace Dice by a soft 0.7*IoU + 0.3*recall loss with this weight "
                             "(BCE gets 1 - weight)")
    parser.add_argument("--ema", type=float, default=0,
                        help="EMA decay of the weights (e.g. 0.999); validation and model.pth use the EMA")
    parser.add_argument("--jpeg-maps", type=Path,
                        help="Directory of jpeg_maps.py outputs; adds a zero-initialized JPEG "
                             "consistency branch to the first patch projection")
    parser.add_argument("--vae-maps", type=Path,
                        help="Directory of native_vae.py outputs for native SegFormer + Ma")
    parser.add_argument("--pseudo-labels", type=Path,
                        help="Submission-style CSV (ID,Predicted) for test/images; non-empty "
                             "masks are added to the training set as pseudo labels")
    parser.add_argument("--pseudo-masks", type=Path,
                        help="Directory of <ID>.png pseudo masks for test images with values 0, 1 "
                             "and 255 (= ignored in the loss)")
    parser.add_argument("--extra-labels", type=Path,
                        help="Synthetic labels CSV (ID,annotation,paste,height,width) inside a synth_edits.py "
                             "root with originals/ and edited/; images are composed on the fly")
    parser.add_argument("--extra-epochs", type=int, default=10, help="Use the synthetic images in epochs 1..N")
    parser.add_argument("--extra-repeat", type=int, default=1)
    parser.add_argument("--pseudo-images", type=Path, help="Pseudo image dir (default test/images)")
    parser.add_argument("--pseudo-sizes", type=Path, help="CSV with ID,height,width (default test.csv)")
    parser.add_argument("--pseudo-repeat", type=int, default=1,
                        help="How many times each pseudo-labeled image appears per epoch")
    run(parser.parse_args())
