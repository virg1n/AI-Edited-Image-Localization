"""Build a self-made, test-like benchmark: CC-BY photos edited locally by Step1X-Edit, masks from the pixel diff.

The organisers' masks look like a thresholded |edited - original| difference pasted back onto the original
(untouched pixels keep the original JPEG grid; ragged mask edges). This reproduces that recipe on photos we
pick ourselves from CommonCatalog CC-BY, so we get labelled Step1X-style edits without touching the test set.

Stages (each resumable, one directory per stage under --root):
  sources  parquet shard(s) -> originals/<id>.jpg (original JPEG bytes) + sources.jsonl (caption, size)
  prompts  Qwen2.5-VL-7B   -> prompts-<shard>.jsonl: one local edit instruction per photo
  edit     Step1X-Edit     -> edited/<id>.png at the model resolution (see step1x_edit.py)
  compose  diff + paste    -> images/<id>.webp (lossless) + train.csv-style RLE labels (labels.csv)
"""
import argparse
import csv
import hashlib
import io
import json
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from data import encode_rle

EDIT_KINDS = [
    "replace one clearly visible object with a different object of similar size",
    "change the color or material of one clearly visible object",
    "add one new small object that fits the scene",
    "remove one small object and fill the background naturally",
    "change the clothing or accessory of one person",
    "replace the text or pattern on one sign, label or surface",
]

PROMPT = ("You are writing an instruction for an image editing model. Look at the photo and write ONE short "
          "imperative instruction (max 20 words) to {kind}. Name the object precisely and say where it is. "
          "Keep everything else in the photo unchanged. Reply with the instruction only.")


def _pick(names, preferred, fallback=None):
    for name in preferred:
        if name in names:
            return name
    return fallback


def sources(args):
    """Stream up to --per-file photos from each parquet file (spreads aspect buckets / resolutions)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    out = args.root / "originals"
    out.mkdir(parents=True, exist_ok=True)
    meta = args.root / "sources.jsonl"
    have = {json.loads(line)["id"] for line in meta.open()} if meta.exists() else set()
    written = len(have)
    fs = None
    with meta.open("a") as log:
        for shard in args.parquet:
            if written >= args.count:
                break
            if shard.startswith("hf://"):  # HTTP range reads: only the row groups we touch are fetched
                from huggingface_hub import HfFileSystem
                fs = fs or HfFileSystem()
                table = pq.ParquetFile(fs.open(shard[len("hf://"):], "rb", block_size=8 << 20))
            else:
                table = pq.ParquetFile(shard)
            schema = table.schema_arrow
            names = schema.names
            binary = [f.name for f in schema if pa.types.is_binary(f.type) or pa.types.is_large_binary(f.type)
                      or pa.types.is_struct(f.type)]
            image_col = _pick(names, ["jpg", "image", "img", "jpeg"], binary[0] if binary else None)
            key_col = _pick(names, ["key", "photoid", "id", "url", "downloadurl"])
            caption_col = _pick(names, ["blip2_caption", "caption", "title"])
            if image_col is None:
                raise ValueError(f"no image column in {shard}: {names}")
            print(f"{shard.split('/')[-3:]} rows {table.metadata.num_rows} image={image_col} key={key_col}",
                  flush=True)
            taken = 0
            columns = [c for c in (image_col, key_col, caption_col) if c]
            for batch in table.iter_batches(batch_size=32, columns=columns):
                if taken >= args.per_file or written >= args.count:
                    break
                for row in batch.to_pylist():
                    if taken >= args.per_file or written >= args.count:
                        break
                    blob = row[image_col]
                    if isinstance(blob, dict):
                        blob = blob.get("bytes")
                    if not blob:
                        continue
                    key = str(row.get(key_col)) if key_col else hashlib.sha1(blob).hexdigest()
                    image_id = "cc" + hashlib.sha1(key.encode()).hexdigest()[:12]
                    if image_id in have:
                        continue
                    try:
                        with Image.open(io.BytesIO(blob)) as im:
                            if im.format != "JPEG" or im.mode != "RGB":
                                continue
                            w, h = im.size
                    except Exception:
                        continue
                    if min(w, h) < args.min_side or max(w, h) > args.max_side:
                        continue
                    (out / f"{image_id}.jpg").write_bytes(blob)
                    caption = row.get(caption_col) if caption_col else ""
                    log.write(json.dumps({"id": image_id, "key": key, "width": w, "height": h,
                                          "caption": caption or "", "source": shard.split("/")[-3:]}) + "\n")
                    log.flush()
                    have.add(image_id)
                    written += 1
                    taken += 1
    print(f"{written} originals in {out}")


def prompts(args):
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    rows = [json.loads(line) for line in (args.root / "sources.jsonl").open()]
    done = set()
    for old in args.root.glob("prompts-*.jsonl"):
        done |= {json.loads(line)["id"] for line in old.open()}
    rows = [r for r in rows if r["id"] not in done][args.shard::args.shards]
    path = args.root / f"prompts-{args.shard}.jsonl"
    processor = AutoProcessor.from_pretrained(args.qwen, min_pixels=256 * 28 * 28, max_pixels=640 * 28 * 28)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(  # bf16: Qwen2.5 can overflow fp16
        args.qwen, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
    rng = random.Random(4487 + args.shard)
    with path.open("a") as log:
        for n, r in enumerate(rows, 1):
            kind = rng.choice(EDIT_KINDS)
            image = Image.open(args.root / "originals" / f"{r['id']}.jpg").convert("RGB")
            messages = [{"role": "user", "content": [{"type": "image"},
                                                     {"type": "text", "text": PROMPT.format(kind=kind)}]}]
            text = processor.apply_chat_template(messages, add_generation_prompt=True)
            inputs = processor(text=[text], images=[image], return_tensors="pt").to("cuda")
            with torch.inference_mode():
                ids = model.generate(**inputs, max_new_tokens=48, do_sample=True, temperature=0.7, top_p=0.9)
            answer = processor.batch_decode(ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
            answer = answer.strip().strip('"').split("\n")[0]
            log.write(json.dumps({"id": r["id"], "kind": kind, "prompt": answer}) + "\n")
            log.flush()
            if n % 20 == 0 or n <= 3:
                print(f"{n}/{len(rows)} {r['id']}: {answer}", flush=True)


def quota_free_gb():
    from step1x_edit import quota_free_gb as free
    return free()


def lowpass_reference(original, work_size):
    """The original through the same resolution round trip as the edit (Step1X works at ~work_size^2 pixels,
    sides multiple of 16, and the result is upscaled back). Texture lost to that round trip is then not 'edited'."""
    h, w = original.shape[:2]
    scale = (work_size * work_size / (h * w)) ** 0.5
    small = (max(16, int(round(w * scale / 16)) * 16), max(16, int(round(h * scale / 16)) * 16))
    image = Image.fromarray(original).resize(small, Image.LANCZOS).resize((w, h), Image.LANCZOS)
    return np.asarray(image)


def fill_holes(mask):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros(mask.shape, np.uint8)
    cv2.drawContours(filled, contours, -1, 1, -1)
    return filled.astype(bool)


def smooth_mask(mask, close=0, fill=False, dilate=0):
    """Organiser-like shape: train masks are single filled blobs with smooth edges (morphological close + fill),
    and our train-fitted models put the edge a fixed ~8 px outside the visible change at every image size."""
    if close:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close, close))
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(bool)
    if fill:
        mask = fill_holes(mask)
    if dilate:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate + 1, 2 * dilate + 1))
        mask = cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)
    return mask


def diff_mask(original, edited, threshold, blur, min_area, reference=None, rel_area=0.0):
    """|edited - reference| (max over RGB, lightly blurred) > threshold; drops specks smaller than min_area
    pixels or rel_area x the largest component. reference defaults to the original itself."""
    base = original if reference is None else reference
    diff = np.abs(edited.astype(np.int16) - base.astype(np.int16)).max(2).astype(np.float32)
    if blur:
        diff = cv2.GaussianBlur(diff, (0, 0), blur)
    mask = (diff > threshold).astype(np.uint8)
    if min_area or rel_area:
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        areas = stats[1:, cv2.CC_STAT_AREA]
        limit = max(min_area, rel_area * (areas.max() if len(areas) else 0))
        keep = np.zeros(n, bool)
        keep[1:] = areas >= limit
        mask = keep[labels].astype(np.uint8)
    return mask.astype(bool)


def compose(args):
    out = args.root / (f"images-t{args.threshold:g}-b{args.blur:g}-w{args.work_size}"
                       + (f"-c{args.close}" if args.close else "") + ("-f" if args.fill else "")
                       + (f"-d{args.dilate}" if args.dilate else ""))
    out.mkdir(parents=True, exist_ok=True)
    labels = []
    rejected = {"area": 0, "background": 0}
    saved = 0
    edited_files = {p.stem: p for p in (args.root / "edited").iterdir()
                    if p.suffix in (".png", ".webp") and ".tmp" not in p.name}
    ids = sorted(edited_files)
    for n, image_id in enumerate(ids, 1):
        original = np.asarray(Image.open(args.root / "originals" / f"{image_id}.jpg").convert("RGB"))
        h, w = original.shape[:2]
        edited = Image.open(edited_files[image_id]).convert("RGB")
        if edited.size != (w, h):  # the model works at ~1 MP: back to the photo's size
            edited = edited.resize((w, h), Image.LANCZOS)
        edited = np.asarray(edited)
        reference = lowpass_reference(original, args.work_size) if args.work_size else original
        mask = diff_mask(original, edited, args.threshold, args.blur, args.min_area, reference, args.rel_area)
        mask = smooth_mask(mask, args.close, args.fill, args.dilate)
        area = mask.mean()
        if not (args.min_frac <= area <= args.max_frac):  # failed or global edit: not a local edit
            rejected["area"] += 1
            continue
        background = np.abs(edited.astype(np.int16) - reference.astype(np.int16)).max(2)[~mask]
        if np.median(background) > args.max_bg_diff:  # whole frame redrawn / shifted: diff mask is garbage
            rejected["background"] += 1
            continue
        if saved < args.max_images and (saved % 20 or quota_free_gb() > args.min_free_gb):
            composite = np.where(mask[..., None], edited, original)  # others: rebuild from originals + edited
            Image.fromarray(composite).save(out / f"{image_id}.webp", lossless=True, quality=100, method=4)
            saved += 1
        labels.append({"ID": image_id, "annotation": encode_rle(mask), "height": h, "width": w})
        if n % 50 == 0:
            print(f"{n}/{len(ids)} kept {len(labels)}", flush=True)
    with (out / "labels.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["ID", "annotation", "height", "width"])
        writer.writeheader()
        writer.writerows(labels)
    print(f"kept {len(labels)}/{len(ids)} rejected {rejected}; {saved} composites saved -> {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    sub = parser.add_subparsers(required=True)
    s = sub.add_parser("sources")
    s.add_argument("--parquet", nargs="+", required=True, help="local paths or hf://datasets/... URLs")
    s.add_argument("--count", type=int, default=400)
    s.add_argument("--per-file", type=int, default=25)
    s.add_argument("--min-side", type=int, default=768)
    s.add_argument("--max-side", type=int, default=3300)
    s.set_defaults(func=sources)
    p = sub.add_parser("prompts")
    p.add_argument("--qwen", required=True)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.set_defaults(func=prompts)
    c = sub.add_parser("compose")
    c.add_argument("--threshold", type=float, default=24)
    c.add_argument("--blur", type=float, default=1.0)
    c.add_argument("--min-area", type=int, default=64)
    c.add_argument("--rel-area", type=float, default=0.01, help="drop components < this x the largest")
    c.add_argument("--work-size", type=int, default=512, help="edit resolution for the low-pass reference (0 = off)")
    c.add_argument("--min-frac", type=float, default=0.002)
    c.add_argument("--max-frac", type=float, default=0.6)
    c.add_argument("--max-images", type=int, default=300, help="composites written to disk (quota)")
    c.add_argument("--min-free-gb", type=float, default=4.0)
    c.add_argument("--max-bg-diff", type=float, default=8.0, help="median |diff| outside the mask")
    c.add_argument("--close", type=int, default=0, help="morphological close kernel (px), organiser-like shape")
    c.add_argument("--fill", action="store_true", help="fill holes in the mask")
    c.add_argument("--dilate", type=int, default=0, help="grow the mask by this many px (organiser margin ~7-8)")
    c.set_defaults(func=compose)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
