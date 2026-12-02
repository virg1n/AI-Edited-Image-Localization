# AI-edited region localization (CS4487): final solution

Given one RGB photo in which a region was edited by an image model (Grok or Step1X-Edit), predict the binary
mask of the edited region. Metric: per image `0.7 * IoU + 0.3 * recall`, averaged over images.

| Submission | Public LB |
|---|---|
| `final1024-full5000-thr0.3-emptyfull.csv`: 1024 base model, empty mask -> full image | 0.96530 |
| `final1536pseudo-edge48-b6-emptyfull.csv`: 1536 fine-tune + pseudo labels + edge refiner | 0.97905 |
| **`pseudo3-s2-flip-edge48-b6-emptyfull.csv`**: round-3 student + flip TTA + edge refiner | **0.97999** |
| `pseudo3-s2-flip-edge48full-b6-emptyfull.csv`: same, refiner trained on all 5000 | not scored |
| `*-open4.csv`: the two above + morphological opening r=4 (val +0.0002) | not scored |

## Pipeline

```
train 5000 ──► base1024 (MiT-B3 SegFormer + Ma + full-res head, 1024 native tiles, 25 ep)
                 │ predict public test (thr 0.3) = pseudo round 1
                 ├──► ft1536            (1536 tiles, 6 ep)
                 ├──► ft1536-pseudo1    (1536 tiles, 6 ep, + round 1)  ── LB 0.96794
                 └──► ft1024-pseudo1 ─► predict = round 2 ─► ft1024-pseudo2 (x2)
teacher = {ft1536-pseudo1, ft1536, ft1024-pseudo2} x h-flip ─► round-3 masks 0/1/255
                                                    (0.15 < p < 0.6 ignored in the loss)
student-s2 = ft1536-pseudo1 + round-3 masks x2, 3 ep   ─► test probs (h-flip TTA)
edge refiner (small UNet, native res, RGB + Laplacian + JPEG maps) replaces the probabilities
within 6 px of the predicted edge ─► empty mask -> full image ─► (optional) opening r=4
```

Everything runs on one V100 32 GB per stage; `scripts/run_pipeline.sh` has every stage with the exact
hyper-parameters (copied from the runs' `config.json`); stage `splits` regenerates the exact
4500/500 split (sha256 `a9f565d6...`) and the all-5000 split (`75bbaef4...`):

```bash
cd final_solution
DATA=/path/to/student_package_webp WORK=/path/to/work GPU=0 bash scripts/run_pipeline.sh all
# or stage by stage: splits maps base round1 ft1536 round2 teacher student refiner submit
```

Inference only (the 0.97999 submission) with the two Hugging Face checkpoints:

```bash
cd src
python dump_probs.py --checkpoints student-s2-1536-final.pth --rows $DATA/sample_submission.csv   --images $DATA/test/images --output probs-s2 --flip
python jpeg_maps.py --data $DATA --output jpeg_maps
python edge_refiner.py apply --checkpoint edge-refiner-w48-split4500.pth --rows $DATA/sample_submission.csv   --images $DATA/test/images --maps jpeg_maps --probs probs-s2 --submission out.csv --band 6 --mix 1.0
python postprocess_open.py --submission out.csv --rows $DATA/test.csv --output out-open4.csv --radius 4  # optional
```

## What mattered (validation = fixed 500 of the 5000 train images)

| Step | Val | LB |
|---|---|---|
| 1024-tile base model (4500 train) | 0.9745 | |
| + 1536-tile fine-tune | 0.9761 | |
| base on all 5000, empty -> full image | | 0.9653 |
| + 1536 fine-tune with pseudo round 1 | (pseudo labels: no gain on val) | 0.9679 |
| **+ edge refiner** (band 6 px) | 0.9750 -> **0.9845** | **0.9791** |
| round-3 student + flip TTA instead | | **0.9800** |
| + opening r=4 | 0.9847 | not scored |

* **84% of the remaining error pixels were within 1 px of the label edge.** Untouched pixels of an edited photo
  keep the original JPEG 8x8 quantisation grid; pasted pixels lose it (`src/jpeg_maps.py`). The edge refiner
  sees RGB, a Laplacian and these JPEG maps at native resolution and re-predicts only a thin band around the
  predicted edge.
* **How the organisers built the labels** (`extras/`): a smoothed, hole-filled diff mask was used to paste the
  edit in, and the **label is that paste mask grown by a fixed ~8 px** at every image size. Evidence: in train
  images the JPEG-consistent (untouched) pixels continue ~6-7 px inside the label edge, and on our own Step1X
  edits the models score 0.80 against a raw diff mask, 0.90 against the smoothed paste mask and 0.993 against
  the paste mask + 8 px (sharp peak: +7 px 0.990, +9 px 0.975). The Step1X half is therefore nearly solved;
  most of the remaining LB error should come from the Grok half.
* Every test image contains an edit, so an empty prediction is replaced by the full image.
* Tried without gain: MiT-B5, Lovász loss, scene context, DINOv2/v3 branches, ensembles, shifted-grid TTA,
  SAM2 snapping, OOF correctors, JPEG maps as an input channel of the main model, and pre-training on 1001
  self-generated Step1X edits (val 0.9741 vs 0.9745).

## Contents

| Path | What |
|---|---|
| `src/` | training (`train.py`, `model.py`, `native_tiles.py`, `data.py`), inference (`predict_submission.py`, `dump_probs.py`), pseudo labels (`make_pseudo.py`), JPEG maps (`jpeg_maps.py`), edge refiner (`edge_refiner.py`), opening (`postprocess_open.py`) |
| `scripts/run_pipeline.sh` | all stages with exact commands |
| `extras/` | synthetic Step1X benchmark (CommonCatalog CC-BY photos, Qwen2.5-VL prompts, Step1X-Edit FP8 on V100), label-recipe analysis, adversarial validation |

Only code: the dataset, pseudo labels, maps and checkpoints are not in the repository.

## Checkpoints (Hugging Face)

https://huggingface.co/Virg1n/ai-edited-region-localization

| File | Run | Role |
|---|---|---|
| `student-s2-1536-final.pth` | pseudo3-s2-from1536pseudo-t1536-e3 | final segmentation model (use with `--flip`) |
| `edge-refiner-w48-split4500.pth` | edge-refiner-w48-b4-e20 | final edge refiner (band 6, mix 1.0) |

Together they give the 0.97999 submission. The checkpoints hold `config`, `architecture`, `model` and `epoch`
(no optimizer state); `dump_probs.py` / `edge_refiner.py` load them directly. The intermediate models of the
pipeline (base1024, ft1536, ft1536-pseudo1, ft1024-pseudo1/2, refiner on all 5000) are reproducible with
`scripts/run_pipeline.sh`.

## Requirements

Python 3.12, a CUDA build of PyTorch with torchvision, `transformers>=4.57,<5`, `numpy`, `pillow`,
`opencv-python`. SegFormer weights `nvidia/segformer-b3-finetuned-ade-512-512` are fetched from the HF Hub
for the base model. `extras/` additionally needs Step1X-Edit, Qwen2.5-VL-7B, `pyarrow` and `huggingface_hub`.
