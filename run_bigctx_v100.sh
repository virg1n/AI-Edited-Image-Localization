#!/usr/bin/env bash
# Two native-tile SegFormer + Ma experiments on the 4,500/500 split, one GPU each:
#   E1  MiT-B3 + full-resolution head
#   E2  E1 + whole-image scene context (512px thumbnail)
# Usage: GPU_E1=1 GPU_E2=4 bash run_bigctx_v100.sh [--check]
set -euo pipefail

project="${PROJECT:-/public/$USER/Alima_diffusion}"
code="$project/bigctx-code"
data="${DATA:-/public/$USER/cs4487-unet-20261119/data/student_package_webp}"
cache="${CACHE:-$project/cache/512px-s4487-val500}"
runs="$project/runs"
epochs="${EPOCHS:-25}"
checkpoint="${SEGFORMER_WEIGHTS:-nvidia/segformer-b3-finetuned-ade-512-512}"
export HF_HOME="${HF_HOME:-$project/huggingface}"
python="$project/.venv/bin/python"

common=(--variant segformer-ma --native-data "$data" --cache "$cache"
        --segformer-checkpoint "$checkpoint" --tile-size 768 --tile-overlap 192
        --epochs "$epochs" --batch-size 4 --workers 6 --threads 2 --log-every 200
        --lr "${LR:-0.0002}" --encoder-lr-scale "${ENCODER_LR_SCALE:-0.3}" --detail-head
        --clip-grad "${CLIP_GRAD:-0}" --warmup-epochs "${WARMUP_EPOCHS:-0}")
suffix="${SUFFIX:-}"

cd "$code"
"$python" - "$cache" <<'PY'
import json, sys
from pathlib import Path
from diffusion_maps import split_hash
cache = Path(sys.argv[1])
split = json.loads((cache / "split.json").read_text())
print(f"split train={len(split['train'])} val={len(split['val'])} sha={split_hash(cache)}")
PY

if [[ "${1:-}" == "--check" ]]; then
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
    exit 0
fi

launch() {
    local gpu="$1" name="$2"; shift 2
    local out="$runs/$name"
    mkdir -p "$out"
    local resume=()
    if [[ -n "${RESUME:-}" ]]; then
        resume=(--resume)
        rm -f "$out/model.tmp" "$out/last.tmp"
    fi
    CUDA_VISIBLE_DEVICES="$gpu" nohup "$python" -u train.py "${common[@]}" "$@" "${resume[@]}" \
        --output "$out" >> "$out/train.log" 2>&1 &
    echo $! > "$out/active.pid"
    echo "$name on GPU $gpu, PID $(cat "$out/active.pid"), log $out/train.log"
}

launch "${GPU_E1:-1}" "native768-b3-detail$suffix-e$epochs"
launch "${GPU_E2:-4}" "native768-b3-detail-ctx512$suffix-e$epochs" --context-size 512
