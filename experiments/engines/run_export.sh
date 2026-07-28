#!/bin/bash
# Export on CPU on purpose: tracing is not timing-sensitive, and running it on
# a GPU would perturb whatever benchmark is running there.
cd "$(dirname "$0")"
. ./env.sh
python export_onnx.py --variants stack13,multi13,fused --batches 1,4,8 --dtype fp32 --device cpu
