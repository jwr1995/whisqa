#!/bin/bash
cd "$(dirname "$0")"
. ./env.sh
python graph_opt_check.py --provider "${1:-cpu}" --device-id "${2:-0}"
