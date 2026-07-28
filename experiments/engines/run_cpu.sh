#!/bin/bash
cd "$(dirname "$0")"
. ./env.sh
python bench_cpu.py --threads "${1:-8}" --batch 1 --iters "${2:-6}"
