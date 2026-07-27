#!/bin/bash
# Final confirmation pass: re-time only the headline configurations, waiting
# for the GPU to be genuinely quiet before each measurement. Everything is
# cached by this point (Inductor cache, TRT .plan files), so this is minutes,
# not hours -- it exists purely to replace contended numbers with clean ones.
#
# usage: run_clean_pass.sh cuda:0
cd "$(dirname "$0")"
. ./env.sh
DEV="${1:-cuda:0}"
export WHISQA_WAIT_QUIET_GPU="${WHISQA_WAIT_QUIET_GPU:-1200}"
TAGDEV="${DEV/:/}"

python bench_torch.py --device "$DEV" --batches 1,8 --iters 50 --acc-files 32 \
  --tag "clean_torch_${TAGDEV}"
python bench_trt.py --device "$DEV" --batches 1,8 --variants stack13,multi13,fused \
  --onnx-dtype fp32 --precision fp16 --iters 50 --acc-files 32 \
  --tag "clean_trt_${TAGDEV}"
python bench_onnx.py --device "$DEV" --batches 1,8 --variants stack13,multi13,fused \
  --dtype fp16 --providers cuda --iters 50 --acc-files 32 \
  --tag "clean_onnx_${TAGDEV}"
