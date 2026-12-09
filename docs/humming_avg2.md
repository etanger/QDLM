# Average-2-bit sandwich inference with Humming

The default experiment tests a less extreme allocation than the earlier
W1/W3/W1 run. It uses the same selected linear modules, GPTQ calibration,
generation procedure and saved MMLU requests. It does not assume that the new
allocation will improve accuracy or achieve a speedup.

| Blocks | Weight precision | Number of blocks |
| --- | --- | --- |
| 0-5 and 26-31 | W1 | 12 |
| 6-9 and 22-25 | W2 | 8 |
| 10-21 | W3 | 12 |

`configs/qdlm_sandwich_w123_avg2_middle12.json` selects this allocation.
The selected weight budget is `(12*1 + 8*2 + 12*3)/32 = 2.0` bits.
Embeddings, output head and other unselected parameters remain floating point.
Scales and other metadata are reported separately; average 2 bits is not the
effective size of the entire stored model.

## Humming integration

`tools/qdlm_humming_avg2_backend.py` converts the quantized weights without
refitting them. W2 and W3 use the existing GPTQ-to-Humming route. W1 uses
Humming's native unsigned 1-bit representation and floating zero points:

```
source:  w = (2*q - 1) * alpha, q in {0, 1}
Humming: w = (q - 0.5) * (2*alpha)
```

The sign codes remain packed at one bit. The conversion adds per-group
floating zero points and rearranges tensors for the kernel. It does not
promote W1 weights to W2. There is no silent reference-backend fallback.
Dequantization happens inside the Humming kernel during inference, with
FP16 operands for Tensor Core multiplication. All 128 denoising forwards
are retained, and activations remain FP16.

The runtime stays at the previously used Humming revision
`3f2fa2238cb87fe1ac77aa9d51d3929d143e3c61`, in `.venv/qdlm-humming`.
Calibration and CPU scoring use the absolute `qdlm` Python path, so activating
Conda in the interactive shell is optional.

## Execution

The launcher first runs CPU integrity checks. The runner waits for the shared
QDLM lock and idle physical GPUs 2 and 3, checking every three hours by default.
It then performs a GPU compilation/numerical preflight before spending time on
GPTQ calibration. A failed numerical check stops the experiment.

Calibration uses Wikitext-2 training data: 128 segments of 2048 tokens,
seed 0, group size 128, symmetric GPTQ and no activation ordering.
New cache files live under the HDD and are identified by the model,
configuration and source fingerprints. Existing W2/W3 caches are unchanged.

Full mode uses the saved requests from:

```
/workspace/hdd/users/zwang97/QDLM/results/humming_full/humming_full_20261106_110354_1541123
```

It runs 57 subjects times 80 requests, 5-shot, with 128 steps and
generation/block length 64. GPU 2 and GPU 3 each process half the requests.
For each request, FP16 and the new quantized model run on the same GPU;
their order alternates. Both accuracy scores are recomputed from the saved
outputs. No result from the old backend is relabeled as Humming accuracy.

Model loading, calibration, conversion, compilation, warmup and scoring are
outside steady-state latency. Per-request generation includes the decoder and
all model operations, including dequantization and layer dispatch. Request
latency additionally includes tokenization, transfers and output decoding.
Summed request latency is not the wall time of the two-GPU job.

## Start in the background

Run from the server checkout after fetching the new files:

```bash
cd /workspace/nvme/zwang97/QDLM
RUN_NAME="humming_avg2_$(date +%Y%m%d_%H%M%S)_$BASHPID"
LOG="/workspace/hdd/users/zwang97/QDLM/logs/$RUN_NAME.log"
mkdir -p "$(dirname "$LOG")"
nohup env RUN_NAME="$RUN_NAME" MODE=full WAIT_HOURS=3 \
    bash run_dlm_humming_avg2_2gpu.sh > "$LOG" 2>&1 < /dev/null &
printf 'PID: %s\nLog: %s\n' "$!" "$LOG"
```

Use `MODE=smoke` for a three-request paired check without an accuracy claim.
The first smoke run still needs calibration if no matching cache exists.
The full run itself always performs the small numerical preflight first.

Monitor:

```bash
tail -n 60 -F "$LOG"
```

Ctrl+C exits `tail` while the background experiment continues. To stop the
experiment, send SIGTERM to the launcher PID printed at startup. It forwards
termination to the runner, which stops its child process groups.

Logs and results are stored under:

```
/workspace/hdd/users/zwang97/QDLM/logs/
/workspace/hdd/users/zwang97/QDLM/results/humming_avg2/<RUN_NAME>/
```

Only a passing completion record after all paired predictions and both
accuracy files exist establishes a completed full run. Preflight success is
numerical/kernel compatibility evidence, not an accuracy or speedup result.
