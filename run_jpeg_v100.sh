#!/usr/bin/env bash
# JPEG-consistency ablation on the 4500/500 split, warm start from the 1024 B3 + detail model.
# One GPU ($GPU, default 4), sequential: JPEG maps -> jpeg run -> control run.
#   jpeg    : + zero-initialized JPEG consistency branch
#   control : same fine-tune without maps
set -uo pipefail
P=/public/bsuvernev2/Alima_diffusion; r=$P/runs; export HF_HOME=$P/huggingface
D=/public/bsuvernev2/cs4487-unet-20261119/data/student_package_webp
GPU=${GPU:-4}
PY=$P/.venv/bin/python; MAPS=$P/jpegmaps-v2
cd $P/jpeg-code
common="--variant segformer-ma --native-data $D --cache /public/bsuvernev2/cs4487-unet-20261119/cache-512
  --tile-size 1024 --tile-overlap 256 --batch-size 3 --epochs 6 --workers 5 --threads 2 --log-every 200
  --detail-head --lr 0.00003 --encoder-lr-scale 0.3 --clip-grad 1.0
  --warm-start $r/native1024-b3-detail-stable-e25/model.pth"
go() {  # name extra...
  local name=$1; shift; local out=$r/$name
  if [ -e $out ]; then echo "$out exists, refusing to reuse it"; return 1; fi
  mkdir -p $out
  CUDA_VISIBLE_DEVICES=$GPU $PY -u train.py $common "$@" --output $out >> $out/train.log 2>&1 \
    || { echo "$name: training failed"; return 1; }
  CUDA_VISIBLE_DEVICES=$GPU $PY -u predict_submission.py --checkpoint $out/model.pth --data $D \
    --threshold 0.3 --output $P/submissions/$name-thr0.3.csv > $P/submissions/$name.log 2>&1 \
    || { echo "$name: prediction failed"; return 1; }
  echo "$name: done"
}
status=0
$PY -u jpeg_maps.py --data $D --output $MAPS --workers 18 > $P/jpegmaps-v2.log 2>&1   || { echo "jpeg_maps failed"; exit 1; }
go jpegablation-jpeg-1024-e6 --jpeg-maps $MAPS || status=1
go jpegablation-control-1024-e6 || status=1
echo "all finished, status $status"
exit $status
