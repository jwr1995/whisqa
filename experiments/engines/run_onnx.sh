#!/bin/bash
# usage: run_onnx.sh cuda:0 [providers] [dtype]
cd "$(dirname "$0")"
. ./env.sh
DEV="${1:-cuda:0}"
PROV="${2:-cuda}"
DT="${3:-fp32}"
export WHISQA_WAIT_QUIET_GPU="${WHISQA_WAIT_QUIET_GPU:-90}"
python bench_onnx.py --device "$DEV" --batches 1,4,8 \
  --variants stack13,multi13,fused --dtype "$DT" \
  --providers "$PROV" --iters 30 --acc-files 32 \
  --tag "onnx_${DEV/:/}_${PROV}_${DT}"
