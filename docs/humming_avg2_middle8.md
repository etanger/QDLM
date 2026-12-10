# Middle-8 avg2 comparison

This experiment changes only the depth allocation relative to the completed
middle-12 Humming run. Humming conversion, GPTQ calibration, the saved MMLU
requests, generation and the timing/scoring protocol remain the same.

| Blocks | Weight bits |
| --- | --- |
| 0-3 | 1 |
| 4-11 | 2 |
| 12-19 | 3 |
| 20-27 | 2 |
| 28-31 | 1 |

There are 8 W1 blocks, 16 W2 blocks and 8 W3 blocks. For the same four
selected linears per block, the parameter-weighted mean remains exactly
2 bits: `(8*1 + 16*2 + 8*3)/32 = 2`.
The expected quantized-module histogram is 32 W1, 64 W2 and 32 W3.

Use `configs/qdlm_sandwich_w123_avg2_middle8.json` and the dedicated launcher
`run_dlm_humming_avg2_middle8_2gpu.sh`. The shared runner derives validation,
cache identity and summary labels from the selected config. It also retains
support for the prior middle-12 configuration; the original launcher's
default is unchanged.

New middle-8 caches are written to:

```
/workspace/hdd/users/zwang97/QDLM/cache/gptq_avg2_middle8/
```

Existing caches and result files are retained. The new run needs fresh GPTQ
calibration for the changed allocation. Source fingerprints are part of cache
identity; a changed runner is never treated as the original cached experiment.

## Background launch

```bash
cd /workspace/nvme/zwang97/QDLM
RUN_NAME="humming_avg2_middle8_$(date +%Y%m%d_%H%M%S)_$BASHPID"
LOG="/workspace/hdd/users/zwang97/QDLM/logs/$RUN_NAME.log"
mkdir -p "$(dirname "$LOG")"
nohup env RUN_NAME="$RUN_NAME" MODE=full WAIT_HOURS=3 \
    bash run_dlm_humming_avg2_middle8_2gpu.sh \
    > "$LOG" 2>&1 < /dev/null &
printf 'PID: %s\nLog: %s\n' "$!" "$LOG"
```

Only physical GPUs 2 and 3 are permitted. If either is busy, the runner waits
and checks every three hours. It runs numerical preflight, calibration,
4560 paired prompts, then CPU scoring for both models. All results are under
`/workspace/hdd/users/zwang97/QDLM/results/humming_avg2/<RUN_NAME>/`.

Monitor:

```bash
LOG=$(ls -1t /workspace/hdd/users/zwang97/QDLM/logs/humming_avg2_middle8_*.log | head -n 1)
tail -n 60 -F "$LOG"
```

Ctrl+C stops the log viewer, not the background experiment. A complete full
run requires `complete.json` with 4560 paired prompts and both accuracy files.
Compare its accuracy and speedup with the previous middle-12 result
(53.75% and 1.1586x on the user's completed 4560-request run). Improvement is
an experiment outcome, not assumed by this allocation change.
