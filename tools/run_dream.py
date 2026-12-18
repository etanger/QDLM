"""Run Dream depth diagnostics or paired Dream W2/W3 inference on GPUs 2 and 3."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
from statistics import median, fmean
import subprocess
import sys
import time

from bench_flute_shape_ab import gpu_state, try_lock
from bench_humming_samples import BASE_PYTHON, HDD, ROOT, configure_torch, select_cases
from bench_humming_full import read_jsonl, split_cases, write_json
from bench_humming_avg2 import stop_children
import dream_cases as data
import dream_runtime as rt

HUMMING = ROOT / ".venv/qdlm-humming/bin/python"
GPUS = (2, 3)
PROBE_LAYERS = (0, 5, 11, 16, 22, 27)


def load(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checks(args):
    meta = load(args.output / "metadata.json")
    if (meta["identity"] != rt.fingerprint(args.model) or meta["mode"] != args.mode
            or meta["selected_sha256"] != sha(args.output / "selected.jsonl")
            or any(sha(ROOT / name) != digest for name, digest in meta["code"].items())):
        raise RuntimeError("Model, code or requests changed after launch")
    return meta


def validate_and_reduce(cases, rows, mode, repeats):
    if mode == "full":
        data.validate_cases(cases)
    elif mode != "smoke" or len(cases) != 3 or len({c["case_id"] for c in cases}) != 3:
        raise ValueError("Smoke mode requires three distinct prompts")
    shards = split_cases(cases)
    expected = {(gpu, c["case_id"], variant, rep): c for gpu, group in shards.items()
                for c in group for variant in data.VARIANTS for rep in range(repeats)}
    seen = {}
    for row in rows:
        key = (row["physical_gpu"], row["case_id"], row["variant"], row["repeat"])
        case = expected.get(key)
        if not case or key in seen or any(row[k] != case[k] for k in ("task", "doc_id")):
            raise ValueError(f"Repeated or mismatched Dream pair: {key}")
        if (len(row["tokens"]) != rt.SLOTS or not isinstance(row["response"], str)
                or any(type(t) is not int or not 0 <= t < 152064 for t in row["tokens"])):
            raise ValueError("Invalid generated tokens or text")
        gen, req = row["generation_seconds"], row["request_seconds"]
        if not 0 < gen <= req or not math.isfinite(req):
            raise ValueError("Invalid request timing")
        seen[key] = row
    if seen.keys() != expected.keys():
        raise ValueError(f"Incomplete paired measurements: {len(seen)}/{len(expected)}")

    def metrics(devices):
        result = {}
        for metric in ("generation_seconds", "request_seconds"):
            totals = {v: sum(median(seen[g, c["case_id"], v, i][metric] for i in range(repeats))
                             for g in devices for c in shards[g]) for v in data.VARIANTS}
            result[metric] = dict(fp16_seconds=totals["fp16"], humming_seconds=totals["humming"],
                                  speedup=totals["fp16"] / totals["humming"])
        return result

    return dict(mode=mode, paired_prompts=len(cases), repeats=repeats, layer_bits=rt.BITS,
                selected_weight_average_bits=2.5, selected_projections=list(rt.DIMS),
                latency=dict(combined=metrics(GPUS), by_device={str(g): metrics([g]) for g in GPUS},
                             aggregation="Ratio of sums of paired per-prompt medians"),
                score_note="First timed response per variant" if mode == "full"
                           else "Three-prompt smoke test; no accuracy computed")


def report_probe(args, meta):
    result = load(args.output / "probe_summary.json")
    layers = meta["probe_layers"]
    if (result["states"] != meta["prompts"] * len(rt.SNAPSHOTS)
            or [r["layer"] for r in result["perturbation"]] != layers
            or len(result["activation"]) != 28 * 4 or len(result["preservation"]) != len(layers) * 4):
        raise ValueError("Incomplete Dream diagnostics")
    print("Layer  top1% energy  salient W2 error (GPTQ / RTN)  local L2  final L2  masked KL  flips")
    report = []
    for row in result["perturbation"]:
        i = row["layer"]
        energy = fmean(x["top1pct_share"] for x in result["activation"] if x["layer"] == i)
        errors = [x["salient"] for x in result["preservation"] if x["layer"] == i]
        gptq = fmean(x["gptq_relative_l2"] for x in errors)
        rtn = fmean(x["rtn_relative_l2"] for x in errors)
        report.append(dict(**row, top1pct_energy=energy, salient_gptq=gptq, salient_rtn=rtn))
        print(f"{i:>5}  {energy:>12.2%}  {gptq:>14.4f} / {rtn:<10.4f}    "
              f"{row['local_relative_l2']:.4f}    {row['final_relative_l2']:.4f}    "
              f"{row['masked_kl_fp_to_quant']:.5f}    {row['masked_top1_flip_rate']:.2%}")
    return dict(mode="probe", prompts=meta["prompts"], states=result["states"], layers=report,
                note="Equal module means; gate/up share inputs. Diagnostics only, not accuracy or latency.")


def worker(args):
    meta = checks(args)
    devices, _ = gpu_state()
    if (args.gpu not in GPUS or devices[args.gpu] != os.environ["CUDA_VISIBLE_DEVICES"]
            or devices[args.gpu] != load(args.output / "devices.json")[str(args.gpu)]):
        raise RuntimeError("Expected exactly the assigned physical GPU UUID")
    torch = configure_torch()
    rt.setup_transformers()
    cases = read_jsonl(args.output / "selected.jsonl")
    folder = rt.cache_dir(meta["identity"])
    probes = args.output / "probe_weights"
    if args.phase == "preflight":
        rt.preflight(torch, args.output)
    elif args.phase == "benchmark":
        if load(folder / "complete.json") != meta["identity"]:
            raise RuntimeError("Missing or incompatible W2/W3 cache")
        rt.benchmark(torch, args, cases, folder)
    else:
        model, tokenizer = rt.load_model(args.model)
        if args.phase == "independent":
            if args.gpu == 2:
                # Verify the checkpoint and sampler before substantial GPTQ work.
                with torch.inference_mode():
                    states = rt.capture_states(model, cases)
                write_json(args.output / "states.json", [dict(s, input_ids=s["input_ids"].tolist())
                                                         for s in states])
            layers = meta["probe_layers"][GPUS.index(args.gpu)::2]
            rt.calibrate_to(model, tokenizer, probes, {i: 2 for i in layers},
                            independent=True, samples=meta["calibration_samples"])
        elif args.phase == "sequential":
            rt.calibrate_to(model, tokenizer, folder, dict(enumerate(rt.BITS)),
                            independent=False, samples=128)
            checks(args)
            write_json(folder / "complete.json", meta["identity"])
        elif args.phase == "diagnostics":
            from dream_probe import probe
            from qdlm_flute_backend import reference_weight

            def get_weights(index):
                return {name: reference_weight(src).T.contiguous()
                        for name, src in rt.read_block(probes, index, 2).items()}

            states = [dict(s, input_ids=torch.tensor(s["input_ids"], dtype=torch.long))
                      for s in load(args.output / "states.json")]
            if [(s["case_id"], s["step"]) for s in states] != [
                    (c["case_id"], step) for c in cases for step in rt.SNAPSHOTS]:
                raise ValueError("Saved Dream states do not match the selected prompts")
            probe(model, states, meta["probe_layers"], get_weights, args.output)
        else:
            raise ValueError("Invalid worker phase")
    rt.assert_idle_for_us()


def gpu_phases(args, meta):
    children = []
    devices = {}

    def interrupted(signum, frame):
        raise InterruptedError(f"Received signal {signum}")

    def run(phase, gpus, executable=BASE_PYTHON):
        children.clear()
        for gpu in gpus:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=devices[gpu],
                       HF_MODULES_CACHE=str(HDD / f"cache/dream_modules_gpu{gpu}"))
            cmd = [str(executable), "-u", str(Path(__file__).resolve()), args.mode,
                   "--phase", phase, "--gpu", str(gpu), "--model", args.model,
                   "--output", str(args.output), "--repeats", str(args.repeats)]
            child = subprocess.Popen(cmd, env=env, start_new_session=True)
            children.append(child)
            print(f"Phase {phase} | physical GPU {gpu} | PID {child.pid}", flush=True)
        write_json(args.output / "pids.json", dict(parent=os.getpid(), phase=phase,
                                                   children=[c.pid for c in children]))
        next_check = 0.0
        while any(c.poll() is None for c in children):
            if any(c.poll() not in (None, 0) for c in children):
                raise RuntimeError(f"Phase {phase} failed; stopping peer worker")
            if time.monotonic() >= next_check:
                current, busy = gpu_state()
                if devices != current or any(busy[devices[g]] - {c.pid for c in children} for g in gpus):
                    raise RuntimeError(f"Shared or changed GPU during {phase}; run discarded")
                next_check = time.monotonic() + 30
            time.sleep(2)
        if any(c.returncode for c in children):
            raise RuntimeError(f"Phase {phase} failed")
        children.clear()

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    lock = ROOT / "logs/dlm_sandwich_paired_2gpu.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a") as handle:
        try:
            while True:
                if try_lock(handle):
                    devices, busy = gpu_state()
                    if all(not busy[devices[g]] for g in GPUS):
                        break
                    fcntl.flock(handle, fcntl.LOCK_UN)
                if not args.wait_hours:
                    raise RuntimeError("Physical GPUs 2,3 or the shared QDLM lock are busy")
                print(f"Waiting for physical GPUs 2,3 and QDLM lock. Next check in {args.wait_hours:g} hours.",
                      flush=True)
                time.sleep(args.wait_hours * 3600)
            write_json(args.output / "devices.json", devices)
            if args.mode == "probe":
                run("independent", GPUS)
                run("diagnostics", (2,))
            else:
                run("preflight", (2,), HUMMING)
                folder = rt.cache_dir(meta["identity"])
                marker = folder / "complete.json"
                if marker.is_file() and load(marker) == meta["identity"] and all(
                        (folder / f"block_{i:02d}.pt").is_file() for i in range(28)):
                    print(f"Reusing packed Dream W2/W3 cache: {folder}")
                else:
                    marker.unlink(missing_ok=True)
                    run("sequential", (2,))
                run("benchmark", GPUS, HUMMING)
        except BaseException:
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            stop_children(children)
            raise


def launch(args):
    rt.setup_transformers()
    print("Preparing Dream chat prompts: MMLU 5-shot, 57 subjects x 80.", flush=True)
    pool = data.prepare(args.model, args.output)
    if args.mode == "full":
        cases = pool
    elif args.mode == "probe" and args.all_subjects:
        cases = [c for c in pool if c["latency_sample"]]
    else:
        cases = select_cases(args.output / "prompts.jsonl")
    if any(rt.MASK in c["input_ids"] for c in cases):
        raise ValueError("Unexpected Dream mask in prompt")
    with (args.output / "selected.jsonl").open("x") as handle:
        for case in cases:
            print(json.dumps(case), file=handle)
    src = [Path(__file__).resolve(), ROOT / "tools/dream_cases.py", ROOT / "tools/dream_probe.py"]
    meta = dict(mode=args.mode, identity=rt.fingerprint(args.model), prompts=len(cases),
                selected_sha256=sha(args.output / "selected.jsonl"), generation=rt.GENERATION,
                calibration_samples=args.probe_samples if args.mode == "probe" else 128,
                calibration_mode="independent W2 blocks" if args.mode == "probe" else "sequential W2/W3",
                probe_layers=list(range(28)) if args.all_layers else list(PROBE_LAYERS),
                physical_gpus=GPUS, repeats=args.repeats,
                code={str(p.relative_to(ROOT)): sha(p) for p in src})
    write_json(args.output / "metadata.json", meta)
    print(f"Mode={args.mode}, selected prompts={len(cases)}, calibration={meta['calibration_samples']} x 2048")
    if args.mode == "probe":
        print(f"Independent W2 blocks: {meta['probe_layers']}; snapshots: {rt.SNAPSHOTS}")
    gpu_phases(args, meta)
    checks(args)
    if args.mode == "probe":
        summary = report_probe(args, meta)
    else:
        rows = [r for g in GPUS for r in read_jsonl(args.output / f"gpu{g}/timings.jsonl")]
        summary = validate_and_reduce(cases, rows, args.mode, args.repeats)
        print("Paired latency:", json.dumps(summary["latency"]["combined"], indent=2))
        with (args.output / "outputs.jsonl").open("x") as handle:
            for row in rows:
                if row["repeat"] == 0:
                    print(json.dumps(row), file=handle)
        if args.mode == "full":
            summary["mmlu_accuracy"] = data.score(args.output)
            for label, value in summary["mmlu_accuracy"].items():
                print(f"{label} MMLU accuracy: {value:.2%} (4560 requests)")
    write_json(args.output / "summary.json", summary)
    write_json(args.output / "complete.json", dict(status="pass", mode=args.mode,
               prompts=len(cases), paired_prompts=summary.get("paired_prompts", 0),
               accuracy_computed=args.mode == "full"))
    print(f"Completion verified: {args.mode}. Results: {args.output}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("probe", "smoke", "full"))
    p.add_argument("--model", required=True)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--wait-hours", type=float, default=3)
    p.add_argument("--probe-samples", type=int, default=128)
    p.add_argument("--all-layers", action="store_true")
    p.add_argument("--all-subjects", action="store_true")
    p.add_argument("--repeats", type=int)
    p.add_argument("--phase", default="launch", choices=(
        "launch", "preflight", "independent", "sequential", "diagnostics", "benchmark"))
    p.add_argument("--gpu", type=int, choices=GPUS)
    args = p.parse_args()
    if args.repeats is None:
        args.repeats = 3 if args.mode == "smoke" else 1
    if not math.isfinite(args.wait_hours) or args.wait_hours < 0 or args.repeats < 1:
        p.error("Invalid wait time or repeat count")
    if not 1 <= args.probe_samples <= 128:
        p.error("Use 1-128 probe calibration samples")
    if args.mode != "probe" and (args.all_layers or args.all_subjects or args.probe_samples != 128):
        p.error("Probe-only options must not be used for timed evaluation")
    if args.mode == "probe" and args.repeats != 1:
        p.error("Repeats are for timing modes only")
    args.output = args.output.resolve()
    if args.output.parent != (HDD / "results/dream").resolve():
        p.error("Expected an isolated Dream result directory on HDD")
    if args.phase != "launch":
        worker(args)
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        launch(args)
    except BaseException as exc:
        write_json(args.output / "failure.json", dict(error=str(exc)))
        raise


if __name__ == "__main__":
    main()
