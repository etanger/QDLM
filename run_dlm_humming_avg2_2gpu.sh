#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

HDD=/workspace/hdd/users/zwang97/QDLM
PYTHON_BIN=/home/zwang97/miniconda3/envs/qdlm/bin/python
RUN_NAME="${RUN_NAME:-humming_avg2_$(date +%Y%m%d_%H%M%S)_$$}"
MODE="${MODE:-full}"
CONFIG="${CONFIG:-configs/qdlm_sandwich_w123_avg2_middle12.json}"
if [[ ! "$RUN_NAME" =~ ^[a-zA-Z0-9_-]+$ ]]; then
    echo "RUN_NAME may contain only letters, digits, underscores, and hyphens."
    exit 2
fi
if [[ "$MODE" != full && "$MODE" != smoke ]]; then
    echo "MODE must be full or smoke."
    exit 2
fi
mkdir -p "$HDD/logs" "$HDD/results/humming_avg2"
# Hold this lock while waiting, too, so repeated launch commands do not queue duplicates.
exec 8>"$HDD/logs/humming_avg2.launch.lock"
if ! flock -n 8; then
    echo "An avg2 Humming launcher is already running or waiting. Launch cancelled."
    exit 1
fi
echo "$$" > "$HDD/logs/$RUN_NAME.pid"
child_pid=""
finish() {
    local code=$?
    printf '%s\n' "$code" > "$HDD/logs/$RUN_NAME.exitcode"
    printf 'Finished: %s | exit_code=%s\n' "$(date -Is)" "$code"
}
stop() {
    trap '' INT TERM
    if [[ -n "$child_pid" ]]; then
        kill -TERM -- "-$child_pid" 2>/dev/null || true
        wait "$child_pid" 2>/dev/null || true
    fi
    exit 130
}
trap finish EXIT
trap stop INT TERM
run_checked() {
    # Isolate startup checks/installers as well as the runner for clean termination.
    local code=0
    setsid "$@" &
    child_pid=$!
    wait "$child_pid" || code=$?
    child_pid=""
    return "$code"
}
export CUDA_VISIBLE_DEVICES=2,3
export PYTHONUNBUFFERED=1
printf 'Started: %s | PID: %s | Mode: %s\n' "$(date -Is)" "$$" "$MODE"
printf 'Config: %s\n' "$CONFIG"
printf 'Results: %s/results/humming_avg2/%s\n' "$HDD" "$RUN_NAME"
printf 'Monitor: tail -n 60 -F %s/logs/%s.log\n' "$HDD" "$RUN_NAME"

run_checked "$PYTHON_BIN" -u tools/test_humming_avg2.py
run_checked "$PYTHON_BIN" -u tools/test_humming_avg2_backend.py
if [[ ! -x .venv/qdlm-humming/bin/python ]]; then
    run_checked bash scripts/setup_qdlm_humming_samples.sh
fi
run_checked "$PYTHON_BIN" -u tools/bench_humming_avg2.py \
    --output "$HDD/results/humming_avg2/$RUN_NAME" \
    --config "$CONFIG" --mode "$MODE" \
    --repeats "${REPEATS:-1}" --wait-hours "${WAIT_HOURS:-3}" "$@"
