#!/usr/bin/env bash
# Full training + inference pipeline of the final submission, stage by stage, exactly as it was run.
#
#   DATA=/path/student_package_webp  WORK=/path/work  GPU=0  bash scripts/run_pipeline.sh <stage>...
#   stages: splits maps base round1 ft1536 round2 teacher student refiner submit   (or: all)
#
# Run from final_solution/. Hours are for one V100 32 GB. Every stage writes into $WORK; a stage can be skipped
# by downloading its checkpoint from Hugging Face into the path it would have written (see README).
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
DATA=${DATA:?set DATA to the student package root (train.csv, test.csv, train/images, test/images)}
WORK=${WORK:-$HERE/work}
GPU=${GPU:-0}
PY=${PY:-python}
R=$WORK/runs
SPLIT=$WORK/cache/512px-s4487-val500     # 4500 train / 500 val (all ablations, refiner)
FULL=$WORK/cache/full5000-sanity50       # all 5000 train images (final models); val = 50 of them, sanity only
MAPS=${MAPS:-$WORK/jpeg_maps}            # JPEG-grid consistency maps for train + test (stage "maps")
export CUDA_VISIBLE_DEVICES=$GPU
cd "$HERE/src"
mkdir -p "$R" "$WORK/pseudo" "$WORK/probs" "$WORK/submissions"

train() {  # name args...  (refuses to overwrite a finished run)
  local name=$1; shift
  mkdir -p "$R/$name"
  $PY -u train.py --variant segformer-ma --native-data "$DATA" --workers 6 --threads 2 --log-every 200 \
    --detail-head --encoder-lr-scale 0.3 --clip-grad 1.0 "$@" --output "$R/$name" 2>&1 | tee -a "$R/$name/train.log"
}

stage_splits() {  # deterministic (seed 4487); sha256 a9f565d6... (4500/500) and 75bbaef4... (all 5000)
  mkdir -p "$SPLIT" "$FULL"
  $PY - "$DATA" "$SPLIT/split.json" "$FULL/split.json" <<'EOF'
import hashlib, json, sys
from pathlib import Path
import numpy as np
from data import read_csv
labels = Path(sys.argv[1]) / "train.csv"
ids = [r["ID"] for r in sorted(read_csv(labels), key=lambda r: r["ID"])]
perm = np.random.default_rng(4487).permutation(len(ids))
split = {"version": 1, "csv_sha256": hashlib.sha256(labels.read_bytes()).hexdigest(), "size": 512, "seed": 4487,
         "train": [ids[i] for i in np.sort(perm[500:]).tolist()], "val": [ids[i] for i in np.sort(perm[:500]).tolist()]}
Path(sys.argv[2]).write_text(json.dumps(split, indent=2), encoding="utf-8")
full = dict(split, train=sorted(set(split["train"]) | set(split["val"])), val=sorted(split["val"])[:50],
            note="all 5000 train; val is a subset of train")
Path(sys.argv[3]).write_text(json.dumps(full, indent=1))
for p in sys.argv[2:]:
    print(p, hashlib.sha256(Path(p).read_bytes()).hexdigest()[:8])
EOF
}

stage_maps() {  # JPEG-grid consistency maps for train + test, ~15 min on 20 CPU cores
  $PY jpeg_maps.py --data "$DATA" --output "$MAPS" --workers 20
}

stage_base() {  # MiT-B3 SegFormer + Ma patch projection + full-res detail head, 1024 native tiles, 25 ep (~9 h)
  train base1024-full5000 --cache "$FULL" --segformer-checkpoint nvidia/segformer-b3-finetuned-ade-512-512 \
    --tile-size 1024 --tile-overlap 256 --batch-size 3 --epochs 25 --lr 0.0001 --warmup-epochs 1
}

stage_round1() {  # pseudo labels round 1 = base model on the public test, thr 0.3
  $PY -u predict_submission.py --checkpoint "$R/base1024-full5000/model.pth" --data "$DATA" --threshold 0.3 \
    --output "$WORK/pseudo/round1.csv"
}

stage_ft1536() {  # 1536-tile fine-tunes, 6 ep each (~7.5 h each): plain and + round-1 pseudo labels
  local common=(--cache "$FULL" --tile-size 1536 --tile-overlap 384 --batch-size 2 --epochs 6 --lr 0.00003
                --grad-checkpoint --warm-start-any-tiles --warm-start "$R/base1024-full5000/model.pth")
  train ft1536-full5000 "${common[@]}"
  train ft1536-pseudo1-full5000 "${common[@]}" --pseudo-labels "$WORK/pseudo/round1.csv"
}

stage_round2() {  # 1024 fine-tune on round 1 -> its predictions = round 2 -> second 1024 fine-tune (x2 repeat)
  local common=(--cache "$FULL" --tile-size 1024 --tile-overlap 256 --batch-size 3 --epochs 6 --lr 0.00003
                --warmup-epochs 1 --warm-start "$R/base1024-full5000/model.pth")
  train ft1024-pseudo1-full5000 "${common[@]}" --pseudo-labels "$WORK/pseudo/round1.csv"
  $PY -u predict_submission.py --checkpoint "$R/ft1024-pseudo1-full5000/model.pth" --data "$DATA" --threshold 0.3 \
    --output "$WORK/pseudo/round2.csv"
  train ft1024-pseudo2-full5000 "${common[@]}" --pseudo-labels "$WORK/pseudo/round2.csv" --pseudo-repeat 2
}

stage_teacher() {  # round 3: 3-model ensemble x horizontal flip -> 0/1/255 masks (0.15 < p < 0.6 ignored in the loss)
  $PY -u dump_probs.py --checkpoints "$R/ft1536-pseudo1-full5000/model.pth" "$R/ft1536-full5000/model.pth" \
    "$R/ft1024-pseudo2-full5000/model.pth" --rows "$DATA/test.csv" --images "$DATA/test/images" \
    --output "$WORK/probs/test-teacher3-flip" --flip
  $PY -u make_pseudo.py --probs "$WORK/probs/test-teacher3-flip" --rows "$DATA/test.csv" \
    --masks "$WORK/pseudo/round3-masks" --submission "$WORK/submissions/teacher3-flip-thr0.3-emptyfull.csv"
}

stage_student() {  # final segmentation model: continue ft1536-pseudo1 on round-3 masks x2, 3 ep (~4 h)
  train student-s2-1536 --cache "$FULL" --tile-size 1536 --tile-overlap 384 --batch-size 2 --epochs 3 \
    --lr 0.000015 --grad-checkpoint --warm-start "$R/ft1536-pseudo1-full5000/model.pth" \
    --pseudo-masks "$WORK/pseudo/round3-masks" --pseudo-repeat 2
  $PY -u dump_probs.py --checkpoints "$R/student-s2-1536/last.pth" --rows "$DATA/sample_submission.csv" \
    --images "$DATA/test/images" --output "$WORK/probs/test-s2-flip" --flip
}

stage_refiner() {  # edge refiner: small native-res UNet on RGB + Laplacian + JPEG maps, 20 ep (~2 h each)
  $PY -u edge_refiner.py train --data "$DATA" --split "$SPLIT/split.json" --maps "$MAPS" \
    --output "$R/edge-refiner-w48-split4500" --band 4 --width 48 --epochs 20 --workers 6
  $PY -u edge_refiner.py train --data "$DATA" --split "$FULL/split.json" --maps "$MAPS" \
    --output "$R/edge-refiner-w48-full5000" --band 4 --width 48 --epochs 20 --workers 6
}

stage_submit() {  # refine within 6 px of the predicted edge, empty -> full image, optional opening r4
  for ref in split4500 full5000; do
    out=$WORK/submissions/student-s2-flip-edge48-$ref-b6-emptyfull.csv
    $PY -u edge_refiner.py apply --checkpoint "$R/edge-refiner-w48-$ref/model.pth" --rows "$DATA/sample_submission.csv" \
      --images "$DATA/test/images" --maps "$MAPS" --probs "$WORK/probs/test-s2-flip" --submission "$out" --band 6 --mix 1.0
    $PY postprocess_open.py --submission "$out" --rows "$DATA/test.csv" --output "${out%.csv}-open4.csv" --radius 4
  done
}

[ $# -eq 0 ] && { sed -n '2,9p' "$0"; exit 1; }
[ "$1" = all ] && set -- splits maps base round1 ft1536 round2 teacher student refiner submit
for s in "$@"; do echo "== stage $s ($(date))"; "stage_$s"; done
