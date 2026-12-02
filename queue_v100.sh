#!/usr/bin/env bash
# Wait for an idle GPU, then run one training command on it.
# Usage: queue_v100.sh RUN_DIR -- train.py args...
# A GPU counts as idle when it uses under 500 MiB in two checks 60 s apart.
# SKIP_GPUS=4,5 leaves those GPUs alone.
set -euo pipefail

out="$1"; shift
[[ "$1" == "--" ]] && shift
project="${PROJECT:-/public/$USER/Alima_diffusion}"
export HF_HOME="${HF_HOME:-$project/huggingface}"
mkdir -p "$out"

idle_gpus() {
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits |
        awk -F', ' -v skip=",${SKIP_GPUS:-}," '$2 < 500 && index(skip, "," $1 ",") == 0 {print $1}'
}

echo "$(date +%T) queued $out" >> "$out/queue.log"
while true; do
    first=$(idle_gpus)
    sleep 60
    second=$(idle_gpus)
    gpu=$(comm -12 <(echo "$first" | sort) <(echo "$second" | sort) | head -1)
    [[ -n "$gpu" ]] && break
done

echo "$(date +%T) starting on GPU $gpu" >> "$out/queue.log"
cd "$project/bigctx-code"
CUDA_VISIBLE_DEVICES="$gpu" "$project/.venv/bin/python" -u train.py "$@" --output "$out" \
    >> "$out/train.log" 2>&1 &
echo $! > "$out/active.pid"
status=0
wait "$(cat "$out/active.pid")" || status=$?
echo "$(date +%T) exited with status $status" >> "$out/queue.log"
# A finished run no longer needs optimizer state; a crashed one keeps it for --resume.
if [[ $status -eq 0 ]] && grep -q "Finished segformer-ma" "$out/train.log"; then
    rm -f "$out/last.pth"
    echo "$(date +%T) removed last.pth" >> "$out/queue.log"
fi
