#!/bin/bash
cd "$(dirname "$0")"
. ./env.sh
export WHISQA_WAIT_QUIET_GPU="${WHISQA_WAIT_QUIET_GPU:-15}"
# --compile-set lite: max-autotune is dropped on Turing. Inductor's own
# autotune logs on this card show its Triton fp16 matmuls at 1-5% of cuBLAS
# (e.g. mm 0.147 ms vs best triton_mm 2.64 ms), so the search burns ~20 s per
# kernel and then selects the ATen fallback anyway.
python bench_torch.py --device cuda:1 --batches 1,4,8 --iters 50 --acc-files 32 \
  --compile-set lite --tag torch_cuda1
