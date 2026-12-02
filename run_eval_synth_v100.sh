#!/bin/bash
# After the Step1X edits finish: masks -> JPEG maps -> our models' probabilities -> refiner -> scores on the
# synthetic benchmark, for the same pipelines whose leaderboard scores we know.
set -u
P=/public/bsuvernev2/Alima_diffusion
S=$P/step1x
ROOT=$S/synth
PY=$P/.venv/bin/python
export HF_HOME=$P/huggingface PYTHONPATH=$S/pylib
cd $P/jpeg-code
echo "$(date) waiting for edits"
while pgrep -u "$USER" -f "step1x_edit.py --repo" > /dev/null; do sleep 120; done
echo "$(date) edits finished: $(ls $ROOT/edited | grep -vc tmp)"

T=${TAG:-}   # suffix for maps/probs/preds of this mask recipe
$PY synth_edits.py --root $ROOT compose --max-images 400 ${COMPOSE_ARGS:-} > $P/logs/synth-compose$T.log 2>&1 || { tail $P/logs/synth-compose$T.log; exit 1; }
tail -n 1 $P/logs/synth-compose$T.log
OUT=$(tail -n 1 $P/logs/synth-compose$T.log | sed "s/.*-> //")
ls $OUT/*.webp | sed 's#.*/##; s#\.webp$##' > $ROOT/eval-ids$T.txt
echo "$(wc -l < $ROOT/eval-ids$T.txt) composites for evaluation"
$PY jpeg_maps.py --images $OUT --output $ROOT/jpegmaps$T --workers 12 > $P/logs/synth-maps$T.log 2>&1; tail -n 1 $P/logs/synth-maps$T.log

$PY - <<EOF
import csv, sys
csv.field_size_limit(sys.maxsize)
ids = set(open("$ROOT/eval-ids$T.txt").read().split())
rows = [r for r in csv.DictReader(open("$OUT/labels.csv")) if r["ID"] in ids]
with open("$ROOT/eval-rows$T.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["ID", "height", "width"]); w.writeheader()
    w.writerows({"ID": r["ID"], "height": r["height"], "width": r["width"]} for r in rows)
EOF
G=(${EVAL_GPUS:-$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2<500 {print $1}')})
echo "gpus ${G[*]}"
[ ${#G[@]} -lt 1 ] && { echo "no free gpu"; exit 1; }
g() { echo ${G[$(( $1 % ${#G[@]} ))]}; }
dump() {  # gpu name flip checkpoints...
  local gpu=$1 name=$2 flip=$3; shift 3
  CUDA_VISIBLE_DEVICES=$gpu $PY dump_probs.py --checkpoints "$@" --rows $ROOT/eval-rows$T.csv \
    --images $OUT --output $ROOT/probs-$name$T $flip > $P/logs/synth-dump-$name$T.log 2>&1
}
dump $(g 0) final1536pseudo "" $P/runs/final1536-ft-full5000-pseudo-e6/last.pth &
dump $(g 1) s2flip --flip $P/runs/pseudo3-s2-from1536pseudo-t1536-e3/last.pth &
dump $(g 2) control1024 "" $P/runs/jpegablation-control-1024-e6/last.pth &
wait
refine() {  # gpu probs-name refiner-run out-name
  CUDA_VISIBLE_DEVICES=$1 $PY edge_refiner.py apply --checkpoint $P/runs/$3/model.pth --rows $ROOT/eval-rows$T.csv \
    --images $OUT --maps $ROOT/jpegmaps$T --probs $ROOT/probs-$2$T --submission $ROOT/pred-$4$T.csv --band 6 --mix 1.0 \
    > $P/logs/synth-refine-$4$T.log 2>&1
}
refine $(g 0) final1536pseudo edge-refiner-w48-b4-e20 final1536pseudo-edge48 &
refine $(g 1) s2flip edge-refiner-w48-b4-e20 s2flip-edge48 &
refine $(g 2) control1024 edge-refiner-w48-b4-e20 control1024-edge48 &
refine $(g 3) s2flip edge-refiner-w48-b4-e20-full5000 s2flip-edge48full &
wait
echo "== SCORES on the synthetic Step1X set (leaderboard / val for reference)"
echo "   final1536pseudo: LB 0.96794 (user's best before);  +edge48: LB 0.97905;  s2flip+edge48: LB 0.97999"
echo "   control1024: val 0.9750 -> +edge48 val 0.9845"
$PY eval_synth.py --labels $OUT/labels.csv \
  --probs $ROOT/probs-final1536pseudo$T $ROOT/probs-s2flip$T $ROOT/probs-control1024$T \
  --submissions $ROOT/pred-final1536pseudo-edge48$T.csv $ROOT/pred-s2flip-edge48$T.csv \
                $ROOT/pred-control1024-edge48$T.csv $ROOT/pred-s2flip-edge48full$T.csv | tee $P/logs/synth-scores$T.txt
echo "$(date) EVAL DONE"
