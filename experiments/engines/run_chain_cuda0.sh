#!/bin/bash
# Everything left to measure on cuda:0 (RTX 3090, sm_86), in sequence.
set -x
cd "$(dirname "$0")"
. ./env.sh
export WHISQA_WAIT_QUIET_GPU="${WHISQA_WAIT_QUIET_GPU:-90}"

python breakdown.py  --device cuda:0 --batches 1,4,8 --iters 30
python bench_attn.py --device cuda:0 --batches 1,4 --dtype fp16 --iters 30
python bench_onnx.py --device cuda:0 --batches 1,4,8 --variants stack13,multi13,fused \
       --dtype fp16 --providers cuda --iters 30 --tag onnx_cuda0_cuda_fp16
python bench_onnx.py --device cuda:0 --batches 1,4,8 --variants stack13,multi13,fused \
       --dtype fp32 --providers cuda --iters 30 --tag onnx_cuda0_cuda_fp32
# TRT EP: reduced grid -- it duplicates native TensorRT and each cell costs an
# engine build, so only the two questions that matter (13 outputs vs fused).
python bench_onnx.py --device cuda:0 --batches 1,8 --variants multi13,fused \
       --dtype fp32 --providers trt --trt-fp16 --iters 30 --tag onnx_cuda0_trtep_fp16
python check_ct2.py --device cuda:0 --batches 1,4,8 --iters 30
python bench_trt.py --device cuda:0 --batches 1,8 --variants fused --onnx-dtype fp32 \
       --precision int8 --iters 30 --acc-files 32 --tag trt_cuda0_int8
python bench_torch.py --device cuda:0 --batches 1,4,8 --iters 30 --acc-files 32 --tag torch_cuda0
