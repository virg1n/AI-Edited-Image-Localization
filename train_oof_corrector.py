"""Train the mask corrector on all OOF maps and compare on the pilot holdout."""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import ConcatDataset, DataLoader, DistributedSampler

from correct_masks import CorrectionData, MaskCorrector, correction_loss, pack_pixels, read_image
from data import decode_rle
from evaluate_inference import THRESHOLDS, gather, load_case, predictions, score_thresholds, summarize
from model import BinarySegFormer
from native_tiles import native_examples, tiled_logits
from train import save_checkpoint


@torch.inference_mode()
def prepare_cases(examples, cache, base, old, tiles, crop, device, group, rank):
    cases = []
    old_cut = torch.tensor([.4], device=device).logit()
    for number, example in enumerate(examples, 1):
        path, height, width, annotation = example
        if (cache / f"{path.stem}.npz").is_file():
            rgb, target, cached = load_case(example, cache, device)
        else:
            rgb = torch.from_numpy(read_image(example)).permute(2, 0, 1)[None].to(device)
            target = torch.from_numpy(decode_rle(annotation, height, width)).bool().to(device)
            with torch.autocast("cuda", dtype=torch.float16):
                original = tiled_logits(base, rgb, tiles["size"], tiles["overlap"], 4)
            cached = original.half().float()
        _, logits, old_refined = next(predictions(rgb, cached, base, old, tiles, crop, ("mean",)))
        previous = score_thresholds(old_refined, target, old_cut)[0].cpu().tolist()
        cases.append((example[0].stem, rgb.cpu(), target.cpu(), logits.half().cpu(), previous))
        if number % 20 == 0:
            print(f"{group} rank={rank} prepared={number}", flush=True)
    return cases


@torch.inference_mode()
def evaluate(cases, model, crop, thresholds, rank, world, device):
    cuts = torch.tensor(thresholds, device=device).logit()
    rows = []
    for image_id, rgb, target, logits, old_metrics in cases:
        pixels = pack_pixels(rgb[0].to(device), logits[0].to(device))[None]
        scene = F.adaptive_avg_pool2d(pixels, (96, 96)).half()

        def correct(patches):
            return model(patches, scene.expand(len(patches), -1, -1, -1))

        with torch.autocast("cuda", dtype=torch.float16):
            result = tiled_logits(correct, pixels, crop, crop // 4, 4)
        scores = score_thresholds(result, target.to(device), cuts).cpu().tolist()
        rows.append(dict(id=image_id, area=target.float().mean().item(),
                         metrics=[old_metrics, *scores]))
    return gather(rows, rank, world)


def get_oof_data(args, examples, original_train, crop):
    groups, seen = [], set()
    for folder in (args.oof / "fold-0", args.oof / "fold-1"):
        split = json.loads((folder / "split.json").read_text())
        complete = json.loads((folder / "complete.json").read_text())
        ids = split["oof"]
        if (len(ids) != complete["count"] or len(set(ids)) != len(ids)
                or set(ids) & (set(split["train"]) | seen)):
            raise ValueError(f"Invalid or incomplete held-out IDs in {folder}")
        cache = folder / "logits"
        if any(not (cache / f"{image_id}.npz").is_file() for image_id in ids):
            raise ValueError(f"Missing OOF map in {folder}")
        groups.append(CorrectionData([examples[image_id] for image_id in ids],
                                     cache, crop, .6, True))
        seen.update(ids)
    if seen != original_train or len(seen) != 4500:
        raise ValueError("OOF IDs must cover exactly the original 4,500 training images")
    return ConcatDataset(groups)


def run(args, rank, world, device):
    torch.set_num_threads(2)
    torch.manual_seed(4523 + rank)
    train, validation = native_examples(args.data, args.split)
    by_id = {example[0].stem: example for example in train + validation}
    original_train = {example[0].stem for example in train}
    state = torch.load(args.base, map_location="cpu", weights_only=True)
    previous = torch.load(args.pilot / "corrector.pth", map_location="cpu", weights_only=True)
    split = json.loads((args.pilot / "split.json").read_text())
    stat = args.base.stat()
    if (split != previous["metadata"] or stat.st_size != split["base_bytes"]
            or stat.st_mtime_ns != split["base_mtime_ns"]):
        raise ValueError("Base and old corrector must match the original pilot")
    if original_train & set(split["calibration"] + split["test"]):
        raise ValueError("Training IDs overlap the pilot holdout")
    crop, tiles = split["crop"], split["base_tiles"]
    dataset = get_oof_data(args, by_id, original_train, crop)
    sampler = DistributedSampler(dataset, seed=4523)
    loader = DataLoader(dataset, sampler=sampler, batch_size=args.batch_size,
                        num_workers=args.workers, persistent_workers=True, pin_memory=True)
    base = BinarySegFormer(0, config=state["architecture"], use_ma=True)
    base.load_state_dict(state["model"])
    base.to(device, memory_format=torch.channels_last).eval()
    old = MaskCorrector().to(device).eval()
    old.load_state_dict(previous["model"])
    cache = args.pilot / "logits"
    print(f"rank={rank} examples={len(dataset)} GPU={torch.cuda.get_device_name(device)}", flush=True)

    def cases(group):
        return prepare_cases([by_id[image_id] for image_id in split[group][rank::world]],
                             cache, base, old, tiles, crop, device, group, rank)

    calibration = cases("calibration")
    base.cpu()
    old.cpu()
    model = MaskCorrector().to(device)
    training = DistributedDataParallel(model, device_ids=[device.index])
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    scaler = torch.amp.GradScaler("cuda")
    best = -1.
    history = []
    checkpoint = args.output / "corrector.pth"
    for epoch in range(1, args.epochs + 1):
        started = time.monotonic()
        sampler.set_epoch(epoch)
        model.train()
        total_loss = 0.
        for step, batch in enumerate(loader, 1):
            pixels, scene, target, valid = [tensor.flatten(0, 1).to(device, non_blocking=True)
                                           for tensor in batch]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                prediction = training(pixels, scene)
            loss = correction_loss(prediction, target, valid)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item()
            if rank == 0 and (step == 1 or step % 50 == 0):
                print(f"epoch={epoch} step={step}/{len(loader)} loss={loss.item():.5f} "
                      f"seconds={time.monotonic()-started:.1f}", flush=True)

        records = evaluate(calibration, model.eval(), crop, THRESHOLDS, rank, world, device)
        if rank == 0:
            scores = [dict(threshold=t, **summarize(records, i))
                      for i, t in enumerate(THRESHOLDS, 1)]
            selected = max(scores, key=lambda row: row["score"])
            result = dict(epoch=epoch, loss_rank0=total_loss / len(loader),
                          seconds=round(time.monotonic() - started, 2), **selected)
            history.append(result)
            print(json.dumps(result), flush=True)
            if result["score"] > best:
                save_checkpoint(checkpoint, dict(model=model.state_dict(), metrics=result,
                                                training_count=len(dataset), metadata=split))
                best = result["score"]
        dist.barrier()

    selected = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(selected["model"])
    base.to(device)
    old.to(device)
    test = cases("test")
    records = evaluate(test, model.eval(), crop, [selected["metrics"]["threshold"]],
                       rank, world, device)
    if rank == 0:
        previous_result, new_result = (summarize(records, i) for i in range(2))
        delta = np.array([r["metrics"][1][0] - r["metrics"][0][0] for r in records])
        report = dict(old=previous_result, new=new_result, delta=float(delta.mean()),
                      improved=int((delta > 1e-8).sum()), worse=int((delta < -1e-8).sum()),
                      old_threshold=.4, training_count=len(dataset), selected=selected["metrics"],
                      history=history)
        temporary = args.output / "results.tmp"
        temporary.write_text(json.dumps(dict(**report, by_image=sorted(records, key=lambda row: row["id"])),
                                        indent=2), encoding="utf-8")
        temporary.replace(args.output / "results.json")
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("data", "split", "base", "pilot", "oof", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("gloo")
    try:
        run(args, dist.get_rank(), dist.get_world_size(), torch.device("cuda", local_rank))
    finally:
        dist.destroy_process_group()
