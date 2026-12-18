# Dream-v0-Instruct-7B on QDLM

Run from the existing QDLM checkout on the L40S server. Each command starts
one background job and prints its PID, log, result directory and monitor/stop
commands. Only physical GPUs 2 and 3 are eligible. Both must be idle at launch
and the shared QDLM lock must be available (retry every three hours).
The launcher checks for other compute processes during GPU work and fails
instead of reporting a shared-GPU timing as a valid result.

```bash
bash run_dream_2gpu.sh probe
```

Follow the printed log using `tail -n 50 -F PATH`. Ctrl-C exits the viewer.
To stop the job, use the printed `kill -TERM PID` command. The launcher uses
`/home/zwang97/miniconda3/envs/qdlm/bin/python` directly. It installs a Dream
Transformers 4.46.2 overlay under the HDD cache; it does not replace packages in
qdlm. The Humming environment is only needed for timed modes.

The default model is `/workspace/hdd/datasets/zwang97/models/Dream-v0-Instruct-7B`
when available. Otherwise the launcher reuses or downloads the original
[Dream Instruct checkpoint](https://huggingface.co/Dream-org/Dream-v0-Instruct-7B/tree/05334cb9faaf763692dcf9d8737c642be2b2a6ae)
(~15.2 GB) to `/workspace/hdd/users/zwang97/QDLM/models/Dream-v0-Instruct-7B`.
To use another local copy, set `DREAM_MODEL=/absolute/path` before the command.
That path must include the original local model, tokenizer code, and four
safetensors shards. Custom checkpoint code is loaded with trust_remote_code.
Logs and results live in `/workspace/hdd/users/zwang97/QDLM/{logs,results/dream}`.

## Independent probes

The default pilot takes three short/medium/long prompts (10th/50th/90th
percentiles by Dream prompt length among doc 40 from each subject). GPU 2
captures pre-update FP16 states at steps 0, 96 and 120 via Dream's native
logits hook. Since 128 steps generate 64 slots, many initial updates transfer
zero tokens. The job checks for decreasing mask counts. Both GPUs calibrate
disjoint W2 target blocks with 128 WikiText-2 training samples of 2048 tokens,
seed 0, GPTQ group size 128, symmetric, no activation reordering.
Each probe restores the original weights before propagating calibration
inputs to the next block. GPU 2 analyzes the same saved states for every
intervention. The model is fully bidirectional; the position predicting a
mask at index j is j-1, as in Dream's shifted logits.

- `activations.jsonl`: top-1 and top-1% input-channel energy shares for
  all 28 blocks, both across all tokens and restricted to predictors.
- `preservation.jsonl`: relative weight-column errors on the most energetic
  1% of input channels versus the remaining columns, GPTQ vs matched W2 RTN.
- `perturbations.jsonl`: replace just one block's four selected matrices
  by their dense W2 reconstruction. Measure the relative hidden-state change
  from that block to the last, plus KL(FP16 || W2) and top-1 disagreement
  over masked predictions. No alternative sampling trajectory is generated.
- `probe_summary.json` keeps the detailed module results; `summary.json` is a
  compact table. Energy and preservation are equal module means in the table;
  gate/up share inputs. KL and drift use equal state means. The pilot is
  exploratory; it does not measure accuracy or end-to-end speed.

Default intervention blocks are 0, 5, 11, 16, 22 and 27. Run the following
individually if needed; the launcher rejects a second concurrent Dream job.

```bash
bash run_dream_2gpu.sh probe --all-layers --all-subjects
```

This uses 28 blocks, one prompt per subject and 171 states. To reduce only the
pilot calibration cost, use `--probe-samples 16` and disclose the changed
calibration size. Probe weights are run-specific and never used for timing.

## Paired Humming evaluation

```bash
bash run_dream_2gpu.sh smoke
```

This separately calibrates the entire W2/W3 model, not just three layers.
Before calibration it validates Humming for each real matrix shape at W2
and W3. The first smoke job includes setup and sequential GPTQ calibration.
It times three prompts, each repeated three times, without accuracy scoring.
A validated cache is reused by the following job if model and sources match:

```bash
bash run_dream_2gpu.sh full
```

Full mode uses 57 MMLU generative subjects x 80, five-shot, batch 1,
one timed pair per question. Each model uses Dream's own tokenizer and
`diffusion_generate` with deterministic `maskgit_plus`, 128 steps, 64 slots,
FP16 activations and zero temperature. This is our controlled comparison,
not a reproduction of the official Dream evaluation recipe. The checkpoint
originally stores BF16 weights; both variants use the same FP16 cast.
The harness requests use Dream's chat template; no LLaDA token IDs are used.

Fixed 2/3/2 split: blocks 0-6 W2, 7-20 W3, 21-27 W2. Quantize only
`self_attn.o_proj` and `mlp.{gate,up,down}_proj` (112 matrices, 6,062,866,432
weights). Q/K/V, embeddings and the LM head remain FP16. The 2.5-bit average
covers selected weights only, excluding metadata. It is a candidate layout,
not a claim that Dream has LLaDA's sensitivity profile. Calibration uses
sequential error propagation; the Humming adapter consumes the same codes
and validates numerical agreement with dense reconstruction.

Pairs stay on the same GPU, alternating order. Synchronized generation excludes
tokenization; request time includes tokenization, transfers and decoding.
Neither includes calibration, loading, conversion, warmup or CPU scoring.
Speedup is the ratio of sums of per-prompt medians, FP16 divided by Humming.
Only full mode scores the first timed output per variant. Per-GPU timings
remain under `gpu2/` and `gpu3/`. Check `complete.json` for status pass and
`summary.json` for results; failed runs must not be counted as completed.
