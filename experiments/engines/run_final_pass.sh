#!/bin/bash
# The exact invocations behind every engine number in README.md.
#
# All of them ran on a quiet box with no other GPU job present, which is why
# no committed result row carries extra.contended_by_pids.
#
# /mnt/data was not mounted for this pass, so the corpus is generated locally
# from the two real speech clips in tests/audio. Regenerate it first; the
# audio is deterministic given the seeds baked into bench_io.py.
set -euo pipefail
cd "$(dirname "$0")"
. ./env.sh

AUD="${WHISQA_AUDIO_DIR:-$HOME/.cache/whisqa-engines/audio30}"
export WHISQA_AUDIO_DIR="$AUD"
export WHISQA_WAIT_QUIET_GPU=60

# ---- step 0: storage, before any GPU work -------------------------------
if [ ! -d "$AUD" ]; then
  python bench_io.py make --dir "$AUD"                              --n 400 --dur 30
  python bench_io.py make --dir "$HOME/.cache/whisqa-engines/audio03" --n 400 --dur 3
fi
python bench_io.py read --dir "$AUD" --tag io_ssd_30s --workers 1,4,8,16 --repeats 3
python bench_io.py read --dir "$HOME/.cache/whisqa-engines/audio03" \
  --tag io_ssd_3s --workers 1,4,8,16 --repeats 3

# ---- ONNX Runtime -------------------------------------------------------
# The ONNX files must already exist: ./run_export.sh (and run_export_fp16.sh).
python bench_onnx.py --device cuda:0 --batches 1,8 --variants stack13,multi13,fused \
  --dtype fp16 --providers cuda --iters 50 --acc-files 32 --tag onnx_cuda0_cuda_fp16
python bench_onnx.py --device cuda:1 --batches 1,8 --variants stack13,multi13,fused \
  --dtype fp16 --providers cuda --iters 50 --acc-files 32 --tag onnx_cuda1_cuda_fp16
python bench_onnx.py --device cuda:0 --batches 8 --variants fused \
  --dtype fp32 --providers trt --trt-fp16 --iters 50 --acc-files 32 --tag onnx_cuda0_trtep_fp32

# ---- native TensorRT ----------------------------------------------------
python bench_trt.py --device cuda:0 --batches 1,8 --variants stack13,multi13,fused \
  --onnx-dtype fp32 --precision fp16 --iters 50 --acc-files 32 --tag trt_cuda0_fp16
python bench_trt.py --device cuda:1 --batches 1,8 --variants stack13,multi13,fused \
  --onnx-dtype fp32 --precision fp16 --iters 50 --acc-files 32 --workspace-gb 4 \
  --tag trt_cuda1_fp16
python bench_trt.py --device cuda:0 --batches 1,8 --variants fused \
  --onnx-dtype fp32 --precision int8 --iters 50 --acc-files 32 --calib-batches 8 \
  --tag trt_cuda0_int8

# ---- CTranslate2 evidence ----------------------------------------------
python check_ct2.py --device cuda:0 --batches 1,8

# ---- torch-tensorrt: SEPARATE venv (it pins TensorRT 10.12, ORT wants 10.9)
TT="$(cd ../.. && pwd)/.venv-torchtrt/bin/python"
"$TT" bench_torchtrt.py --device cuda:0 --batches 1,8 --variants fused,stack13 \
  --precisions fp16 --iters 30 --acc-files 32 --tag torchtrt_cuda0_fp16
"$TT" bench_torchtrt.py --device cuda:1 --batches 1,8 --variants fused,stack13 \
  --precisions fp16 --iters 30 --acc-files 32 --tag torchtrt_cuda1_fp16

# ---- the ORT IOBinding lag, and the tables ------------------------------
python diag_trtep_sync.py --device cuda:0 --batch 8
python summarise.py --metric mean
