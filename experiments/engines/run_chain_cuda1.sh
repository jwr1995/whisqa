#!/bin/bash
# Everything left to measure on cuda:1 (RTX 2080 Ti, sm_75), in sequence.
# Reduced grid: 11 GB and no bf16/TF32, so the questions are narrower --
# does TensorRT build and run at all on Turing, and what does fp16 buy.
set -x
cd "$(dirname "$0")"
. ./env.sh
export WHISQA_WAIT_QUIET_GPU="${WHISQA_WAIT_QUIET_GPU:-90}"

python breakdown.py  --device cuda:1 --batches 1,4,8 --iters 30
python bench_trt.py  --device cuda:1 --batches 1,4,8 --variants stack13,fused \
       --onnx-dtype fp32 --precision fp16,fp32 --iters 30 --acc-files 32
python bench_onnx.py --device cuda:1 --batches 1,4,8 --variants stack13,multi13,fused \
       --dtype fp16 --providers cuda --iters 30 --tag onnx_cuda1_cuda_fp16
python bench_onnx.py --device cuda:1 --batches 1,4,8 --variants stack13,fused \
       --dtype fp32 --providers cuda --iters 30 --tag onnx_cuda1_cuda_fp32
python bench_attn.py --device cuda:1 --batches 1,4 --dtype fp16 --iters 30
