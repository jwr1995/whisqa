#!/bin/bash
# usage: run_trt.sh cuda:0 [extra args]
cd "$(dirname "$0")"
. ./env.sh
DEV="${1:-cuda:0}"; shift || true
export WHISQA_WAIT_QUIET_GPU="${WHISQA_WAIT_QUIET_GPU:-15}"
python bench_trt.py --device "$DEV" --batches 1,4,8 \
  --variants stack13,multi13,fused --onnx-dtype fp32 \
  --precision fp16,fp32 --iters 50 --acc-files 32 "$@"
