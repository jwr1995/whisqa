#!/bin/bash
cd "$(dirname "$0")"
. ./env.sh
export WHISQA_WAIT_QUIET_GPU="${WHISQA_WAIT_QUIET_GPU:-90}"
python check_ct2.py --device "${1:-cuda:0}" --batches 1,4,8 --iters 30
