#!/bin/bash
cd "$(dirname "$0")"
. ./env.sh
python export_onnx.py --variants stack13,multi13,fused --batches 1,4,8 --dtype fp16 --device "${1:-cpu}"
