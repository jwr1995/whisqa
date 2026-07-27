#!/bin/bash
cd "$(dirname "$0")"
. ./env.sh
export WHISQA_WAIT_QUIET_GPU="${WHISQA_WAIT_QUIET_GPU:-90}"
python bench_torch.py --device cuda:0 --batches 1,4,8 --iters 30 --acc-files 32 --tag torch_cuda0
