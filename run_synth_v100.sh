#!/bin/bash
# Self-made Step1X benchmark: CommonCatalog CC-BY photos -> Qwen edit instructions -> Step1X-Edit -> diff masks.
# Single-GPU processes on whatever GPUs are free (memory < 500 MiB) at each stage; never touches other jobs.
set -u
P=/public/bsuvernev2/Alima_diffusion
S=$P/step1x
R=$S/Step1X-Edit
W=$S/weights/model
ROOT=$S/synth
PY=$P/.venv/bin/python
export HF_HOME=$P/huggingface PYTHONPATH=$S/pylib
COUNT=${COUNT:-1100}
HOURS=${HOURS:-9}
SIZE=${SIZE:-512}
cd $P/jpeg-code
mkdir -p $ROOT $P/logs
free_gpus() { nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2<500 {print $1}'; }

echo "== $(date) sources"
$PY - > $ROOT/parquet-list.txt <<'EOF'
import random
from huggingface_hub import HfFileSystem
fs = HfFileSystem()
base = "datasets/common-canvas/commoncatalog-cc-by"
# least-side mix close to the train set: ~9% <768, 17% 768-1024, 56% 1024-2048, 18% 2048-4096
ranges = {"512-768": 1, "768-1024": 2, "1024-2048": 6, "2048-4096": 2}
buckets = ["13-18", "18-13", "17-14", "14-17", "15-16", "16-15", "1-1", "9-7", "7-9", "17-15", "15-17"]
files = []
for top in ["0", "1", "2", "3"]:
    for rng, weight in ranges.items():
        avail = [b for b in buckets if fs.exists(f"{base}/{top}/least_dim_range={rng}/aspect_ratio_bucket={b}")]
        for b in random.Random(f"{top}{rng}").sample(avail, min(weight, len(avail))):
            parts = fs.ls(f"{base}/{top}/least_dim_range={rng}/aspect_ratio_bucket={b}", detail=False)
            files += ["hf://" + p for p in parts if p.endswith(".parquet")][:1]
random.Random(4487).shuffle(files)
print("\n".join(files))
EOF
echo "$(wc -l < $ROOT/parquet-list.txt) parquet files"
$PY synth_edits.py --root $ROOT sources --parquet $(cat $ROOT/parquet-list.txt) --count $COUNT --per-file 25 \
  --min-side 640 > $P/logs/synth-sources.log 2>&1 || { echo "sources FAILED"; tail -n 20 $P/logs/synth-sources.log; exit 1; }
tail -n 3 $P/logs/synth-sources.log

echo "== $(date) prompts"
G=($(free_gpus)); G=(${G[@]:0:2}); echo "gpus ${G[*]}"
pids=()
for i in "${!G[@]}"; do
  CUDA_VISIBLE_DEVICES=${G[$i]} $PY synth_edits.py --root $ROOT prompts --qwen $S/weights/qwen25vl7b \
    --shard $i --shards ${#G[@]} > $P/logs/synth-prompts-$i.log 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait $p || { echo "prompts FAILED"; tail -n 20 $P/logs/synth-prompts-*.log; exit 1; }; done
cat $ROOT/prompts-*.jsonl > $ROOT/pairs.jsonl
echo "$(wc -l < $ROOT/pairs.jsonl) prompts"; head -n 5 $ROOT/pairs.jsonl

echo "== $(date) edits at size $SIZE"
G=($(free_gpus)); G=(${G[@]:0:6}); echo "gpus ${G[*]}"
pids=()
for i in "${!G[@]}"; do
  CUDA_VISIBLE_DEVICES=${G[$i]} $PY step1x_edit.py --repo $R --weights $W --root $ROOT --pairs $ROOT/pairs.jsonl \
    --size-level $SIZE --offload --hours $HOURS --shard $i --shards ${#G[@]} > $P/logs/synth-edit-$i.log 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait $p || echo "an edit shard exited non-zero (see logs/synth-edit-*.log)"; done
echo "$(ls $ROOT/edited | wc -l) edited"

echo "== $(date) compose"
$PY synth_edits.py --root $ROOT compose > $P/logs/synth-compose.log 2>&1; tail -n 2 $P/logs/synth-compose.log
echo "== $(date) SYNTH DONE"
