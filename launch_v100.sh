#!/usr/bin/env bash
# Run from the project directory on the CityU CSLab V100 server.
set -euo pipefail
cd -- "$(dirname -- "$0")"
project=$(pwd -P)
export PYTHONUNBUFFERED=1
export TORCH_HOME="$project/torch-cache"
export XDG_CACHE_HOME="$project/cache"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export CUDA_DEVICE_ORDER=PCI_BUS_ID
unset CUDA_VISIBLE_DEVICES
mkdir -p data runs

python="$project/.venv/bin/python"
data="${DATA_DIR:-$project/data/student_package_webp}"
cache="$project/cache-512"
drive_id='1vIUdH1bnQhC1QU9fDSz09GhY9FnhGnb2'

fetch_data() {
    if [[ -f "$data/train.csv" ]] &&
        [[ $(find "$data/train/images" -maxdepth 1 -type f -name '*.webp' -printf '.' | wc -c) -eq 5000 ]]; then
        echo "Dataset already present at $data"
        return
    fi
    if [[ "$data" != "$project/data/student_package_webp" ]]; then
        echo "DATA_DIR is missing the complete student package: $data"
        return 1
    fi
    if ! python3 -c 'from zipfile import is_zipfile; assert is_zipfile("data/cs4487-webp.zip")' 2>/dev/null; then
        if [[ -f data/cs4487-webp.zip ]]; then
            mv data/cs4487-webp.zip "data/invalid-download-$(date +%s)"
        fi
        python3 -m venv .download-venv
        .download-venv/bin/python -m pip install --disable-pip-version-check --no-cache-dir gdown==6.5.2
        if ! .download-venv/bin/python -m gdown --continue "$drive_id" -O data/cs4487-webp.zip; then
            echo 'Retrying Drive download without a byte range'
            .download-venv/bin/python -m gdown "$drive_id" -O data/cs4487-webp.zip
        fi
    fi
    python3 -m zipfile -e data/cs4487-webp.zip data
    test -f "$data/train.csv"
    echo "Dataset ready at $data"
}

prepare_env() {
    if [[ ! -x "$python" ]]; then
        python3 -m venv .venv
    fi
    if ! "$python" -c 'import torch, torchvision; assert "sm_70" in torch.cuda.get_arch_list()'; then
        "$python" -m pip install --disable-pip-version-check --timeout 120 --retries 5 --upgrade pip
        "$python" -m pip install --disable-pip-version-check --timeout 120 --retries 5 --resume-retries 8 \
            torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
    fi
    "$python" -c 'import torch, torchvision; print(torch.__version__, torchvision.__version__); assert torch.cuda.is_available() and "sm_70" in torch.cuda.get_arch_list()'
    if [[ "${FROM_SCRATCH:-0}" != 1 ]]; then
        "$python" -c 'from torchvision.models import ResNet34_Weights; ResNet34_Weights.DEFAULT.get_state_dict(progress=True, check_hash=True)'
    fi
}

if [[ "${1:-}" == download ]]; then
    exec 8>data/download.lock
    flock -n 8 || { echo 'Another download is active'; exit 1; }
    fetch_data
    exit
fi

exec 9>runs/launcher.lock
flock -n 9 || { echo 'A launcher is already active in this project'; exit 1; }
fetch_pid=
if [[ -z "${PREPARED_CACHE:-}" ]]; then
    bash "$project/launch_v100.sh" download >data/download.log 2>&1 &
    fetch_pid=$!
else
    cache="$PREPARED_CACHE"
    python3 - "$cache" <<'PY'
import json
import sys
from pathlib import Path
cache = Path(sys.argv[1])
split = json.loads((cache / "split.json").read_text())
train, val = split["train"], split["val"]
if split["size"] != 512 or split["seed"] != 4487 or len(train) != 4500 or len(val) != 500:
    raise SystemExit("Prepared cache has unexpected settings")
if len(set(train + val)) != 5000:
    raise SystemExit("Prepared cache contains duplicated IDs")
for name in ("images.npy", "masks.npy", "val_coverage.npy"):
    if not (cache / name).is_file():
        raise SystemExit(f"Prepared cache is missing {name}")
PY
    echo "Using transferred 512x512 cache at $cache"
fi
prepare_env >runs/environment.log 2>&1 &
env_pid=$!
echo "Environment PID $env_pid"
if [[ -n "$fetch_pid" ]]; then
    echo "Dataset PID $fetch_pid"
    wait "$fetch_pid" || { echo 'Dataset preparation failed, see data/download.log'; exit 1; }
fi
wait "$env_pid" || { echo 'Environment preparation failed, see runs/environment.log'; exit 1; }
if [[ -z "${PREPARED_CACHE:-}" ]]; then
    "$python" data.py --data "$data" --cache "$cache" --size 512 --val-count 500 \
        --workers "${PREP_WORKERS:-8}"
fi

# Recheck shared cards after I/O and use UUIDs to avoid index remapping.
available=$(nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu --format=csv,noheader,nounits |
    awk -F ', *' '$3 ~ /V100/ && $4 >= 32000 && $5 <= 128 && $6 <= 2 {print $1, $2}')
mapfile -t gpus <<<"$available"
if [[ -z "$available" || ${#gpus[@]} -lt 3 ]]; then
    echo 'Fewer than three idle V100 32 GB GPUs are available'
    exit 1
fi

variants=(rgb gaussian ma)
for variant in "${variants[@]}"; do
    if [[ -e "runs/$variant/last.pth" || -e "runs/$variant/model.pth" ]]; then
        echo "Existing checkpoint in runs/$variant. Resume explicitly with train.py."
        exit 1
    fi
done

extra=()
if [[ "${FROM_SCRATCH:-0}" == 1 ]]; then
    extra+=(--from-scratch)
fi
children=()
for i in "${!variants[@]}"; do
    variant=${variants[i]}
    read -r index uuid <<<"${gpus[i]}"
    mkdir -p "runs/$variant"
    CUDA_VISIBLE_DEVICES="$uuid" "$python" -u train.py --variant "$variant" --cache "$cache" \
        --output "runs/$variant" --epochs 30 --batch-size "${BATCH_SIZE:-8}" \
        --workers "${LOADER_WORKERS:-3}" "${extra[@]}" >"runs/$variant/train.log" 2>&1 &
    children+=("$!")
    printf '%s gpu=%s uuid=%s pid=%s\n' "$variant" "$index" "$uuid" "$!"
done

status=0
for i in "${!children[@]}"; do
    if ! wait "${children[i]}"; then
        echo "${variants[i]} failed, see runs/${variants[i]}/train.log"
        status=1
    fi
done
exit "$status"
