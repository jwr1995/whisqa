#!/bin/bash
# Runs in the SEPARATE .venv-torchtrt (torch-tensorrt pins TensorRT 10.12,
# ONNX Runtime 1.22's TRT EP wants 10.9; they cannot share an environment).
cd "$(dirname "$0")"
ROOT="$(cd ../.. && pwd)"
export PYTHONPATH="$PWD:$PYTHONPATH"
export TOKENIZERS_PARALLELISM=false
export WHISQA_WAIT_QUIET_GPU="${WHISQA_WAIT_QUIET_GPU:-15}"
"$ROOT/.venv-torchtrt/bin/python" bench_torchtrt.py \
  --device "${1:-cuda:0}" --batches 1,8 --variants fused,stack13 \
  --precisions fp16 --iters 30 --acc-files 32
