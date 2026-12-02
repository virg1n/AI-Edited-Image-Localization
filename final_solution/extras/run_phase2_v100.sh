#!/bin/bash
# When the current Step1X edits finish: 2 free GPUs -> evaluation chain, the other free GPUs -> ~2.5 h more
# synthetic edits (new CommonCatalog photos -> Qwen prompts -> Step1X). Own processes only.
set -u
P=/public/bsuvernev2/Alima_diffusion
S=$P/step1x
ROOT=$S/synth
PY=$P/.venv/bin/python
export HF_HOME=$P/huggingface PYTHONPATH=$S/pylib
cd $P/jpeg-code
echo "$(date) waiting for the current edits"
while pgrep -u "$USER" -f "step1x_edit.py --repo" > /dev/null; do sleep 60; done
T0=$(date +%s)
sleep 30
F=($(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2<500 {print $1}'))
echo "$(date) edits done ($(ls $ROOT/edited | grep -vc tmp)); free gpus: ${F[*]}"
[ ${#F[@]} -lt 3 ] && { echo "fewer than 3 free gpus, eval only"; EVAL_GPUS="${F[*]}" exec bash run_eval_synth_v100.sh; }
EV="${F[0]} ${F[1]}"; GEN=(${F[@]:2})
echo "eval on $EV; generation on ${GEN[*]}"
EVAL_GPUS="$EV" nohup bash run_eval_synth_v100.sh > $P/logs/synth-eval.log 2>&1 < /dev/null &

echo "$(date) more sources"
$PY synth_edits.py --root $ROOT sources --parquet $(cat $ROOT/parquet-list.txt) --count 1900 --per-file 20 \
  --min-side 640 > $P/logs/synth-sources2.log 2>&1 || { tail -n 5 $P/logs/synth-sources2.log; exit 1; }
tail -n 1 $P/logs/synth-sources2.log
echo "$(date) prompts on ${GEN[0]} ${GEN[1]:-}"
pids=()
for i in 0 1; do
  [ -z "${GEN[$i]:-}" ] && continue
  CUDA_VISIBLE_DEVICES=${GEN[$i]} $PY synth_edits.py --root $ROOT prompts --qwen $S/weights/qwen25vl7b \
    --shard $i --shards 2 > $P/logs/synth-prompts2-$i.log 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait $p || echo "a prompt shard failed"; done
cat $ROOT/prompts-*.jsonl > $ROOT/pairs.jsonl
echo "$(date) $(wc -l < $ROOT/pairs.jsonl) prompts"
LEFT=$(( (T0 + 9000 - $(date +%s)) ))   # 2.5 h budget from the end of the first batch
HOURS=$(awk -v s=$LEFT 'BEGIN {h = s / 3600 - 0.1; print (h > 0.2 ? h : 0.2)}')
echo "$(date) edits for $HOURS h on ${GEN[*]}"
TAG=4 GPUS="${GEN[*]}" HOURS=$HOURS bash run_edits_v100.sh
echo "$(date) PHASE2 GENERATION DONE: $(ls $ROOT/edited | grep -vc tmp) edited"
