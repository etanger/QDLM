#!/usr/bin/env bash
# Usage: bash run_dream_2gpu.sh [probe|smoke|full] [probe options]
set -Eeuo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
HDD=/workspace/hdd/users/zwang97/QDLM
PY=/home/zwang97/miniconda3/envs/qdlm/bin/python
MODE="${1:-probe}"
if (($#)); then shift; fi
case "$MODE" in
    probe|smoke|full) ;;
    *) echo "Usage: bash run_dream_2gpu.sh [probe|smoke|full]"; exit 2 ;;
esac
test -x "$PY" || { echo "Missing qdlm interpreter: $PY"; exit 1; }
mkdir -p "$HDD/logs" "$HDD/results/dream" "$HDD/cache"
if [[ -z "${DREAM_CHILD_RUN:-}" ]]; then
    exec 8>"$HDD/logs/dream.launch.lock"
    flock -n 8 || { echo "A Dream job is already running or waiting."; exit 1; }
    run="dream_${MODE}_$(date +%Y%m%d_%H%M%S)_$$"
    log="$HDD/logs/$run.log"
    touch "$log"
    nohup env DREAM_CHILD_RUN="$run" CUDA_VISIBLE_DEVICES="" \
        bash ./run_dream_2gpu.sh "$MODE" "$@" > "$log" 2>&1 < /dev/null &
    pid=$!
    printf '%s\n' "$pid" > "$HDD/logs/$run.pid"
    printf 'PID: %s\nLog: %s\nResults: %s/results/dream/%s\n' "$pid" "$log" "$HDD" "$run"
    printf 'Monitor: tail -n 50 -F "%s"\nStop: kill -TERM %s\n' "$log" "$pid"
    exit 0
fi
run="$DREAM_CHILD_RUN"
[[ "$run" =~ ^dream_(probe|smoke|full)_[0-9_]+$ ]] || exit 2
unset DREAM_CHILD_RUN PYTHONPATH
child=""
finish() {
    local code=$?
    printf '%s\n' "$code" > "$HDD/logs/$run.exitcode"
    printf 'Finished: %s | exit_code=%s\n' "$(date -Is)" "$code"
}
stop() {
    trap '' INT TERM
    if [[ -n "$child" ]]; then
        kill -TERM -- "-$child" 2>/dev/null || kill -TERM "$child" 2>/dev/null || true
        wait "$child" || true
    fi
    exit 130
}
run_child() {
    local status=0
    setsid "$@" &
    child=$!
    wait "$child" || status=$?
    child=""
    return "$status"
}
trap finish EXIT
trap stop INT TERM
printf 'Started: %s | Dream %s | authorized GPUs: 2,3\n' "$(date -Is)" "$MODE"
export CUDA_VISIBLE_DEVICES="" PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export PIP_CACHE_DIR="$HDD/cache/pip" HF_DATASETS_CACHE="$HDD/cache/hf_datasets"
export HF_MODULES_CACHE="$HDD/cache/dream_modules_cpu" HUMMING_CACHE_DIR="$HDD/cache/humming"
export HUMMING_TMP_DIR="$HDD/cache/humming_tmp" TORCH_EXTENSIONS_DIR="$HDD/cache/torch_extensions_humming"
export MAX_JOBS=2 HUMMING_DISABLE_PARALLEL_BUILD=1 HUMMING_USE_TORCH_STABLE_API=0
if [[ "$MODE" != probe && ! -x .venv/qdlm-humming/bin/python ]]; then
    run_child bash scripts/setup_qdlm_humming_samples.sh
fi
# Pin Dream dependencies outside the existing LLaDA and Humming environments.
deps="$HDD/cache/dream_py310_transformers_4462"
if [[ ! -f "$deps/.ready" ]]; then
    run_child "$PY" -m pip install --target "$deps" --upgrade --no-deps \
        transformers==4.46.2 tokenizers==0.20.3 huggingface-hub==0.33.0
    touch "$deps/.ready"
fi
export PYTHONPATH="$deps"
run_child "$PY" -m unittest discover -s tools -p 'test_dream*.py'
default="$HDD/models/Dream-v0-Instruct-7B"
existing=/workspace/hdd/datasets/zwang97/models/Dream-v0-Instruct-7B
if [[ -f "$existing/config.json" ]]; then default="$existing"; fi
model="${DREAM_MODEL:-$default}"
run_child "$PY" -u tools/dream_checkpoint.py --model "$model"
run_child "$PY" -u tools/run_dream.py "$MODE" --output "$HDD/results/dream/$run" \
    --model "$model" --wait-hours "${WAIT_HOURS:-3}" "$@"
