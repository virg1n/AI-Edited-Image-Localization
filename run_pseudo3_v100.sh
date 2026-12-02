#!/usr/bin/env bash
# Pseudo-label round 3: ensemble teacher (3 full-5000 models x h-flip) -> 0/1/255 masks
# (uncertain band ignored in the loss) -> three students on GPUs 2, 3, 4.
#   S1: from the final 1024 model, 1536 tiles, 4 epochs, pseudo x2
#   S2: continue from final1536-ft-full5000-pseudo-e6, 1536 tiles, 3 epochs, lr 1.5e-5, pseudo x2
#   S3: from the final 1024 model, 1024 tiles, 6 epochs, pseudo x2 (= pseudo-r2-fromfinal-x2-e6
#       but with ignore-band labels from the ensemble teacher)
set -uo pipefail
P=/public/bsuvernev2/Alima_diffusion; r=$P/runs; export HF_HOME=$P/huggingface
D=/public/bsuvernev2/cs4487-unet-20261119/data/student_package_webp; PY=$P/.venv/bin/python
TEACHER=$P/probs/test-teacher3-flip; MASKS=$P/probs/pseudo3-masks
cd $P/jpeg-code
until [ "$(ls $TEACHER | grep -vc tmp)" -ge 500 ]; do sleep 60; done
$PY -u make_pseudo.py --probs $TEACHER --rows $D/test.csv --masks $MASKS \
  --submission $P/submissions/teacher3-flip-ens-thr0.3-emptyfull.csv || { echo "make_pseudo failed"; exit 1; }
common="--variant segformer-ma --native-data $D --cache $P/cache/full5000-sanity50
  --workers 6 --threads 2 --log-every 200 --detail-head --encoder-lr-scale 0.3 --clip-grad 1.0
  --pseudo-masks $MASKS --pseudo-repeat 2"
go() {  # gpu name extra...
  local gpu=$1 name=$2; shift 2; local out=$r/$name
  if [ -e $out ]; then echo "$out exists, refusing to reuse it"; return 1; fi
  mkdir -p $out
  CUDA_VISIBLE_DEVICES=$gpu $PY -u train.py $common "$@" --output $out >> $out/train.log 2>&1 \
    || { echo "$name: training failed"; return 1; }
  CUDA_VISIBLE_DEVICES=$gpu $PY -u predict_submission.py --checkpoint $out/last.pth --data $D \
    --threshold 0.3 --output $P/submissions/$name-thr0.3.csv > $P/submissions/$name.log 2>&1 \
    || { echo "$name: prediction failed"; return 1; }
  echo "$name: done"
}
go 2 pseudo3-s1-from1024-t1536-e4 --tile-size 1536 --tile-overlap 384 --batch-size 2 --epochs 4 \
  --lr 0.00003 --grad-checkpoint --warm-start-any-tiles \
  --warm-start $r/final-native1024-b3-detail-stable-full5000-e25/model.pth & a=$!
go 3 pseudo3-s2-from1536pseudo-t1536-e3 --tile-size 1536 --tile-overlap 384 --batch-size 2 --epochs 3 \
  --lr 0.000015 --grad-checkpoint \
  --warm-start $r/final1536-ft-full5000-pseudo-e6/model.pth & b=$!
go 4 pseudo3-s3-from1024-t1024-e6 --tile-size 1024 --tile-overlap 256 --batch-size 3 --epochs 6 \
  --lr 0.00003 --warmup-epochs 1 \
  --warm-start $r/final-native1024-b3-detail-stable-full5000-e25/model.pth & c=$!
status=0
for job in $a $b $c; do wait $job || status=1; done
echo "all finished, status $status"
exit $status
