#!/usr/bin/env bash
# Three overnight native-tile SegFormer + Ma + full-resolution head runs on the 4,500/500
# split, with the stable optimizer settings (grad clipping, 1-epoch warmup):
#   B5        MiT-B5 encoder, 768 tiles
#   Lovasz    MiT-B3, 768 tiles, BCE + Dice + Lovász hinge
#   Tile1024  MiT-B3, 1024 tiles (batch 3)
# Usage: GPUS="2 6 7" bash run_night_v100.sh [--check]
set -euo pipefail

project="${PROJECT:-/public/$USER/Alima_diffusion}"
code="$project/bigctx-code"
data="${DATA:-/public/$USER/cs4487-unet-20261119/data/student_package_webp}"
cache="${CACHE:-$project/cache/512px-s4487-val500}"
runs="$project/runs"
epochs="${EPOCHS:-25}"
export HF_HOME="${HF_HOME:-$project/huggingface}"
python="$project/.venv/bin/python"
read -r -a gpus <<< "${GPUS:-2 6 7}"
b3=nvidia/segformer-b3-finetuned-ade-512-512
b5=nvidia/segformer-b5-finetuned-ade-640-640

common=(--variant segformer-ma --native-data "$data" --cache "$cache" --epochs "$epochs"
        --workers 6 --threads 2 --log-every 200 --detail-head
        --lr 0.0001 --encoder-lr-scale 0.3 --clip-grad 1.0 --warmup-epochs 1)

if [[ "${1:-}" == "--check" ]]; then
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
    quota -s
    exit 0
fi

cd "$code"
launch() {
    local gpu="$1" name="$2"; shift 2
    local out="$runs/$name"
    mkdir -p "$out"
    CUDA_VISIBLE_DEVICES="$gpu" nohup "$python" -u train.py "${common[@]}" "$@" \
        --output "$out" >> "$out/train.log" 2>&1 &
    echo $! > "$out/active.pid"
    echo "$name on GPU $gpu, PID $(cat "$out/active.pid"), log $out/train.log"
}

launch "${gpus[0]}" "native768-b5-detail-stable-e$epochs" \
    --segformer-checkpoint "$b5" --tile-size 768 --tile-overlap 192 --batch-size 4
launch "${gpus[1]}" "native768-b3-detail-lovasz-stable-e$epochs" \
    --segformer-checkpoint "$b3" --tile-size 768 --tile-overlap 192 --batch-size 4 \
    --lovasz-weight 1.0
launch "${gpus[2]}" "native1024-b3-detail-stable-e$epochs" \
    --segformer-checkpoint "$b3" --tile-size 1024 --tile-overlap 256 --batch-size 3
