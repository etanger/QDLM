#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export CONFIG=configs/qdlm_sandwich_w123_avg2_middle8.json
export RUN_NAME="${RUN_NAME:-humming_avg2_middle8_$(date +%Y%m%d_%H%M%S)_$$}"
exec bash run_dlm_humming_avg2_2gpu.sh "$@"
