#!/usr/bin/env bash
set -euo pipefail

check_only=0
if [[ ${1:-} == --check ]]; then
    check_only=1
    shift
fi
if (( $# > 2 )); then
    echo "Usage: bash run_v100.sh [--check] [data-directory] [results-directory]" >&2
    exit 2
fi

source_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
public_dir="${PUBLIC_DIR:-/public/${USER:?}/Alima_diffusion}"
data_dir="${1:-$public_dir/data}"
if [[ -z ${1:-} && ! -f "$data_dir/train.csv" && -f "$data_dir/student_package_webp/train.csv" ]]; then
    data_dir="$data_dir/student_package_webp"
fi
epochs="${EPOCHS:-30}"
size="${SIZE:-512}"
seed="${SEED:-4487}"
timestep="${TIMESTEP:-200}"
cache_dir="$public_dir/cache/${size}px-s${seed}-val500"
maps_dir="$cache_dir/sd15-t${timestep}"
run_dir="${2:-$public_dir/runs/abc-${size}px-s${seed}-t${timestep}-e${epochs}}"
python_bin="${PYTHON:-python3}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export HF_HOME="${HF_HOME:-$public_dir/huggingface}"

"$python_bin" - "$source_dir" "$data_dir" "$size" "$epochs" <<'PY'
import sys
import os
from pathlib import Path
sys.path.insert(0, sys.argv[1])

import torch
from data import read_csv
from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
from transformers import CLIPTextModel, SegformerForSemanticSegmentation

root = Path(sys.argv[2])
size, epochs = map(int, sys.argv[3:])
if size < 32 or size % 32 or epochs < 1:
    raise SystemExit("SIZE must be a positive multiple of 32 and EPOCHS must be positive")
if not (root / "train.csv").is_file() or not (root / "train" / "images").is_dir():
    raise SystemExit(f"Expected {root / 'train.csv'} and {root / 'train' / 'images'}")
rows = read_csv(root / "train.csv")
columns = {"ID", "width", "height", "annotation"}
if len(rows) != 5000 or not columns.issubset(rows[0]):
    raise SystemExit("Expected 5000 labeled rows with ID, width, height and annotation")
ids = {row["ID"] for row in rows}
files = {path.stem for path in (root / "train" / "images").iterdir()
         if path.is_file() and path.suffix.lower() == ".webp"}
if len(ids) != 5000 or ids != files:
    raise SystemExit("The 5000 unique label IDs must match the WebP files")
backend = os.environ.get("DISTRIBUTED_BACKEND", "nccl")
available = {"nccl": torch.distributed.is_nccl_available, "gloo": torch.distributed.is_gloo_available}
if torch.cuda.device_count() < 3 or backend not in available or not available[backend]():
    raise SystemExit(f"Expected three visible CUDA GPUs and a Torch build with {backend}")
for index in range(3):
    device = torch.cuda.get_device_properties(index)
    print(f"CUDA {index}: {device.name}, {device.total_memory / 2**30:.1f} GiB")
    torch.ones(1, device=f"cuda:{index}", dtype=torch.float16).add_(1).item()
print(f"Dataset OK: 4500 train / 500 val, {size}px, {epochs} epochs per experiment")
PY

if (( check_only )); then
    printf 'Cache: %s\nResults: %s\n' "$cache_dir" "$run_dir"
    exit 0
fi

mkdir -p -- "$run_dir"
"$python_bin" "$source_dir/data.py" --data "$data_dir" --cache "$cache_dir" \
    --size "$size" --seed "$seed" --expected-count 5000 --val-count 500 \
    --workers "${PREP_WORKERS:-8}"

distributed=("$python_bin" -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=3)
train_variant() {
    local variant="$1"
    shift
    local destination="$run_dir/$variant"
    local restart=()
    if [[ ${RESUME:-0} == 1 && -f "$destination/last.pth" ]]; then
        restart=(--resume)
    fi
    "${distributed[@]}" "$source_dir/train.py" --variant "$variant" --cache "$cache_dir" \
        --output "$destination" --epochs "$epochs" --seed "$seed" \
        --batch-size "${BATCH_PER_GPU:-8}" --workers "${DATALOADER_WORKERS:-3}" \
        --segformer-checkpoint "${SEGFORMER_WEIGHTS:-nvidia/segformer-b0-finetuned-ade-512-512}" \
        "${restart[@]}" "$@" 2>&1 | tee -a "$run_dir/$variant.log"
}

train_variant segformer-rgb
"${distributed[@]}" "$source_dir/diffusion_maps.py" --cache "$cache_dir" --output "$maps_dir" \
    --checkpoint "${SD_WEIGHTS:-stable-diffusion-v1-5/stable-diffusion-v1-5}" \
    --timestep "$timestep" --seed "$seed" --batch-size "${MAP_BATCH_PER_GPU:-4}" \
    2>&1 | tee -a "$run_dir/diffusion-maps.log"
train_variant segformer-vae --features "$maps_dir"
train_variant segformer-diffusion --features "$maps_dir"

"$python_bin" "$source_dir/compare_runs.py" "$run_dir" "$epochs"
