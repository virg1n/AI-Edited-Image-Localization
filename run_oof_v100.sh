#!/usr/bin/env bash
set -euo pipefail

data_dir="${1:?Usage: run_oof_v100.sh DATA_DIR ORIGINAL_SPLIT OUTPUT_DIR}"
split="${2:?Missing original split.json}"
output="${3:?Missing output directory}"
python="${PYTHON:-.venv/bin/python}"
epochs="${EPOCHS:-20}"
export HF_HOME="${HF_HOME:-$PWD/huggingface}"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
: "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES to two assigned GPU indices}"
IFS=, read -r first second extra <<< "$CUDA_VISIBLE_DEVICES"
if [[ -z "$first" || -z "$second" || -n "$extra" || "$first" == "$second" ]]; then
    echo "Expected two distinct GPU indices" >&2
    exit 1
fi
mkdir -p "$output"
"$python" -u collect_oof.py prepare --original "$split" --output "$output"

run_fold() (
    export CUDA_VISIBLE_DEVICES="$1"
    fold="$output/fold-$2"
    "$python" -u train.py --variant segformer-ma --native-data "$data_dir" \
        --cache "$fold" --output "$fold/training" --epochs "$epochs" --batch-size 8 \
        --seed "$((4487 + $2))"
    "$python" -u collect_oof.py collect --data "$data_dir" --fold "$fold"
)

run_fold "$first" 0 > "$output/fold-0/run.log" 2>&1 &
pid_first=$!
run_fold "$second" 1 > "$output/fold-1/run.log" 2>&1 &
pid_second=$!
echo "Started fold 0 PID $pid_first on GPU $first, fold 1 PID $pid_second on GPU $second"
status=0
wait "$pid_first" || status=1
wait "$pid_second" || status=1
if (( status == 0 )); then
    echo "Completed both folds and all out-of-fold predictions"
fi
exit "$status"
