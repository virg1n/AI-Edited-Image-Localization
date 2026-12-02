#!/bin/bash
# Step1X edits without CPU offload (the user cgroup has a 64 GB RAM cap; offload keeps ~30 GB per process in RAM).
# Processes start one at a time: the next one only after the previous finished loading and cgroup RAM is low.
# The first process must finish one image (GPU memory check) before the others start.
set -u
P=/public/bsuvernev2/Alima_diffusion
S=$P/step1x
ROOT=$S/synth
PY=$P/.venv/bin/python
HOURS=${HOURS:-7}
export HF_HOME=$P/huggingface PYTHONPATH=$S/pylib
cd $P/jpeg-code
CG=/sys/fs/cgroup/user.slice/user-$(id -u).slice
G=(${GPUS:-$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2<500 {print $1}')})
START=${START:-0}            # first shard index (to add processes next to running ones)
N=${SHARDS:-$(( START + ${#G[@]} ))}
echo "$(date) gpus: ${G[*]} shards $START.. of $N"
anon_gb() { awk '$1=="anon" {print int($2 / 1073741824)}' $CG/memory.stat; }  # page cache is reclaimable
pids=()
for i in "${!G[@]}"; do
  while [ $(anon_gb) -gt 30 ]; do sleep 20; done
  k=$(( START + i ))
  log=$P/logs/synth-edit${TAG:-3}-$k.log
  ( CUDA_VISIBLE_DEVICES=${G[$i]} $PY step1x_edit.py --repo $S/Step1X-Edit --weights $S/weights/model --root $ROOT \
      --pairs $ROOT/pairs.jsonl --size-level 512 --hours $HOURS --shard $k --shards $N > $log 2>&1
    echo "EXIT $?" >> $log ) &
  pids+=($!)
  want="^loaded"; [ $k -eq 0 ] && want="seconds"
  for t in $(seq 1 90); do
    grep -q -E "$want|EXIT" $log 2>/dev/null && break; sleep 20
  done
  echo "$(date) gpu ${G[$i]} shard $k: $(grep -E "loaded|EXIT|Error" $log | tail -n 1) | anon $(anon_gb) GB"
  if [ $k -eq 0 ] && grep -q "EXIT" $log; then echo "first process died, not starting others"; tail -n 5 $log; exit 1; fi
done
wait
echo "$(date) EDITS${TAG:-3} DONE; edited $(ls $ROOT/edited | grep -vc tmp)"
