"""Independent avg2 W1/W2/W3 calibration and paired Humming evaluation.

The selected configuration uses either 12/8/12 or 8/16/8 W1/W2/W3 blocks.
Full mode replays all saved 57 x 80 MMLU prompts.
Smoke mode measures three saved prompts and does not compute accuracy.
Existing W2/W3 caches, scripts, quantizers, and generation code are untouched.
"""
import argparse
from collections import Counter
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import signal
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace

import bench_humming_samples as sample
from bench_humming_full import read_jsonl, split_cases, validate_cases, write_json

ROOT, HDD = sample.ROOT, sample.HDD
CONFIG = ROOT / "configs/qdlm_sandwich_w123_avg2_middle12.json"
VARIANTS = ("fp16", "sandwich_w123")
BITS = (1,) * 6 + (2,) * 4 + (3,) * 12 + (2,) * 4 + (1,) * 6
MIDDLE8_BITS = (1,) * 4 + (2,) * 8 + (3,) * 8 + (2,) * 8 + (1,) * 4
SUPPORTED_ALLOCATIONS = {BITS: "middle12", MIDDLE8_BITS: "middle8"}
MODULES = {"attn_out": (4096, 4096), "ff_proj": (4096, 12288),
           "up_proj": (4096, 12288), "ff_out": (12288, 4096)}
SETUP = {"tasks": "mmlu_generative", "num_fewshot": 5, "limit": 80,
         "steps": 128, "gen_length": 64, "block_length": 64}


def check_specs(specs, bits=BITS):
    bits = tuple(bits)
    if bits not in SUPPORTED_ALLOCATIONS:
        raise ValueError("Unsupported avg2 layer allocation")
    expected_counts = {bit: count * 4 for bit, count in Counter(bits).items()}
    if len(specs) != 128 or Counter(s["bits"] for s in specs) != expected_counts:
        raise ValueError(f"Quantized linear histogram must match the configuration: {expected_counts}")
    if len({s["name"] for s in specs}) != 128:
        raise ValueError("Duplicate quantized module names")
    layers = {}
    for spec in specs:
        match = re.fullmatch(r"(model\.transformer\.)blocks\.(\d+)\.([^.]*)", spec["name"])
        if not match or not 0 <= int(match[2]) < 32:
            raise ValueError(f"Unknown quantized module: {spec['name']}")
        layer = int(match[2])
        if spec["bits"] != bits[layer] or spec["group_size"] != 128:
            raise ValueError(f"Wrong avg2 allocation: {spec}")
        if MODULES.get(match[3]) != (spec["infeatures"], spec["outfeatures"]):
            raise ValueError("Unexpected selected module name or dimensions")
        layers.setdefault(layer, []).append((match[3], spec["infeatures"],
                                            spec["outfeatures"], spec["has_bias"]))
    if set(layers) != set(range(32)) or any(len(v) != 4 for v in layers.values()):
        raise ValueError("Expected four quantized linears per block")
    if any(sorted(v) != sorted(layers[0]) for v in layers.values()):
        raise ValueError("Selected module coverage must match across all blocks")
    parameters = sum(s["infeatures"] * s["outfeatures"] for s in specs)
    bit_parameters = sum(s["bits"] * s["infeatures"] * s["outfeatures"] for s in specs)
    if parameters != 5368709120 or bit_parameters != 2 * parameters:
        raise ValueError("Expected the existing LLaDA selected weights at exact average 2 bits")


def validate_config(path):
    # Validate the resolved allocation before launching GPU work.
    import importlib.util
    module_path = ROOT / "AutoGPTQ/auto_gptq/mixed_precision/sandwich.py"
    name = "_qdlm_avg2_sandwich_validation"
    spec = importlib.util.spec_from_file_location(name, module_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    config = module.load_sandwich_config(path)
    plan = module.build_sandwich_plan(config=config, layer_weights=[1] * 32)
    bits = tuple(plan.current_bits)
    if bits not in SUPPORTED_ALLOCATIONS or plan.current_average_bits != 2.0:
        raise ValueError("Use the middle-12 (12/8/12) or middle-8 (8/16/8) avg2 allocation")
    return bits


def identity(model, config):
    bits = validate_config(config)
    sources = [Path(__file__), config, ROOT / "tools/qdlm_humming_avg2_backend.py",
               ROOT / "tools/bench_humming_samples.py", ROOT / "tools/bench_humming_full.py",
               ROOT / "tools/qdlm_benchmark_core.py", ROOT / "tools/qdlm_flute_backend.py"]
    for directory in ("mixed_precision", "modeling", "quantization", "nn_modules/qlinear"):
        sources.extend(sorted((ROOT / "AutoGPTQ/auto_gptq" / directory).glob("*.py")))
    model_files = []
    for path in sorted(Path(model).iterdir()):
        if path.is_file() and path.suffix in (".json", ".py", ".safetensors", ".bin", ".model"):
            info = path.stat()
            model_files.append([path.name, info.st_size, info.st_mtime_ns])
    if not model_files:
        raise ValueError("No source model files found")
    return {"format": "qdlm_humming_avg2_configured_v2", "model": str(Path(model).resolve()),
            "model_files": model_files, "layer_bits": list(bits),
            "allocation": SUPPORTED_ALLOCATIONS[bits],
            "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in sources},
            "humming_revision": sample.HUMMING_REV,
            "calibration": {"dataset": "wikitext-2-raw-v1", "samples": 128, "length": 2048,
                            "seed": 0, "group_size": 128, "desc_act": False}}


def cache_path(cache_identity):
    digest = hashlib.sha256(json.dumps(cache_identity, sort_keys=True).encode()).hexdigest()[:24]
    bits = tuple(cache_identity["layer_bits"])
    allocation = SUPPORTED_ALLOCATIONS[bits]
    if cache_identity["allocation"] != allocation:
        raise ValueError("Cache allocation label does not match its layer bits")
    return HDD / "cache" / f"gptq_avg2_{allocation}" / f"sandwich_w123_{digest}.pt"


def selected_cases(cases, mode):
    validate_cases(cases)
    if mode == "full":
        return cases
    if mode != "smoke":
        raise ValueError("Unknown benchmark mode")
    pool = sorted((c for c in cases if c.get("latency_sample")),
                  key=lambda c: (len(c["input_ids"]), c["case_id"]))
    if len(pool) != 57 or len({c["task"] for c in pool}) != 57:
        raise ValueError("Expected one saved latency prompt per MMLU subject")
    return [pool[round(p * (len(pool) - 1))] for p in (0.1, 0.5, 0.9)]


def validate_rows(cases, rows, repeats, mode):
    if mode == "full":
        validate_cases(cases)
    elif mode != "smoke" or len(cases) != 3 or len({c["case_id"] for c in cases}) != 3:
        raise ValueError("Smoke mode must contain exactly three unique prompts")
    if repeats < 1:
        raise ValueError("Repeats must be positive")
    shards = split_cases(cases)
    expected = {(c["case_id"], gpu, v, r): c for gpu, shard in shards.items()
                for c in shard for v in VARIANTS for r in range(repeats)}
    seen = {}
    for row in rows:
        key = (row["case_id"], row["physical_gpu"], row["variant"], row["repeat"])
        if key not in expected or key in seen:
            raise ValueError(f"Unexpected or duplicate timing row: {key}")
        case = expected[key]
        if row["task"] != case["task"] or row["doc_id"] != case["doc_id"]:
            raise ValueError("Timing row task or document mismatch")
        if row["prompt_tokens"] != len(case["input_ids"]) or row["generated_slots"] != 64:
            raise ValueError("Timing shape mismatch")
        if len(row["tokens"]) != 64 or any(type(t) is not int or t < 0 for t in row["tokens"]):
            raise ValueError("Expected 64 generated token IDs")
        if any(not math.isfinite(row[m]) or row[m] <= 0
               for m in ("generation_seconds", "request_seconds")):
            raise ValueError("Invalid latency value")
        if row["generation_seconds"] > row["request_seconds"] + 1e-6:
            raise ValueError("Generation time cannot exceed request time")
        seen[key] = row
    if set(seen) != set(expected):
        raise ValueError(f"Incomplete paired measurements: {len(seen)}/{len(expected)}")
    return shards, seen


def summarize(cases, rows, repeats, mode, bits=BITS):
    bits = tuple(bits)
    if bits not in SUPPORTED_ALLOCATIONS:
        raise ValueError("Unsupported summary allocation")
    shards, seen = validate_rows(cases, rows, repeats, mode)
    by_device, by_task = {}, {}
    for gpu, shard in shards.items():
        report = {"paired_prompts": len(shard)}
        for metric in ("generation_seconds", "request_seconds"):
            totals = dict.fromkeys(VARIANTS, 0.0)
            for case in shard:
                task = by_task.setdefault(case["task"], {}).setdefault(metric, dict.fromkeys(VARIANTS, 0.0))
                for variant in VARIANTS:
                    value = statistics.median(seen[case["case_id"], gpu, variant, r][metric]
                                              for r in range(repeats))
                    totals[variant] += value
                    task[variant] += value
            report[metric] = {"sum_of_prompt_medians": totals,
                              "speedup": totals["fp16"] / totals[VARIANTS[1]]}
        by_device[f"physical_gpu_{gpu}"] = report
    combined = {}
    for metric in ("generation_seconds", "request_seconds"):
        totals = {v: sum(r[metric]["sum_of_prompt_medians"][v] for r in by_device.values()) for v in VARIANTS}
        combined[metric] = {f"{v}_seconds": t for v, t in totals.items()}
        combined[metric]["speedup"] = totals["fp16"] / totals[VARIANTS[1]]
    for task in by_task.values():
        for values in task.values():
            values["speedup"] = values["fp16"] / values[VARIANTS[1]]
    return {"quant_backend": "humming", "variant": VARIANTS[1], "mode": mode,
            "paired_prompts": len(cases), "timing_rows": len(rows), "repeats": repeats,
            "layer_bits": list(bits), "allocation": SUPPORTED_ALLOCATIONS[bits],
            "selected_weight_average_bits": 2.0,
            "latency": {"aggregation": "ratio of sums of paired per-prompt medians",
                        "by_device": by_device, "combined": combined, "by_task": by_task},
            "timing_note": "Same-GPU pairs; excludes loading, calibration, conversion and warmup. Summed request latency is not job wall time.",
            "accuracy_note": "Pending CPU replay scoring" if mode == "full" else "Three-prompt smoke test only; no accuracy evaluation"}


def metadata(args):
    data = json.loads((args.output / "metadata.json").read_text())
    if data["model"] != args.model or data["mode"] != args.mode or data["repeats"] != args.repeats:
        raise ValueError("Run arguments differ from saved metadata")
    if data["cache_identity"] != identity(args.model, args.config):
        raise ValueError("Source model, configuration or implementation changed during this run")
    prompts = args.output / "prompts.jsonl"
    if hashlib.sha256(prompts.read_bytes()).hexdigest() != data["prompts_sha256"]:
        raise ValueError("Saved prompts changed during this run")
    return data


def load_payload(args, torch):
    meta = metadata(args)
    payload = torch.load(meta["cache"], map_location="cpu", weights_only=True, mmap=True)
    if payload["identity"] != meta["cache_identity"]:
        raise ValueError("Stale or incompatible avg2 cache")
    check_specs(payload["specs"], bits=meta["cache_identity"]["layer_bits"])
    packed = payload["packed_validation"]
    if packed["status"] != "pass" or packed["quantized_weight_average_bits"] != 2.0:
        raise ValueError("Packed weight validation failed")
    return payload


def check_gpu(args, humming=False):
    if int(os.environ.get("QDLM_PHYSICAL_GPU", "-1")) != args.gpu:
        raise ValueError("Physical GPU assignment changed")
    from bench_flute_shape_ab import gpu_state
    devices, _ = gpu_state()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != devices[args.gpu]:
        raise ValueError("Visible GPU UUID does not match the assigned physical GPU")
    torch = sample.configure_torch()
    if humming:
        from importlib.metadata import distribution
        dist = distribution("humming-kernels")
        revision = json.loads(dist.read_text("direct_url.json") or "{}").get("vcs_info", {}).get("commit_id")
        if str(torch.__version__) != "2.7.1+cu128" or torch.version.cuda != "12.8" or revision != sample.HUMMING_REV:
            raise ValueError("Use the tested Humming PyTorch 2.7.1/cu128 environment and revision")
    metadata(args)
    return torch


def preflight(args):
    torch = check_gpu(args, humming=True)
    from qdlm_humming_avg2_backend import preflight as backend_preflight
    backend_preflight(torch, args.output)
    sample.assert_idle_for_us()
    print("W1/W2/W3 Humming preflight passed before calibration.", flush=True)


def prepare(args):
    torch = check_gpu(args)
    meta = metadata(args)
    cache = Path(meta["cache"])
    if cache.is_file():
        payload = load_payload(args, torch)
        write_json(args.output / "sandwich_plan.json", payload["sandwich_plan"])
        write_json(args.output / "packed_validation.json", payload["packed_validation"])
        print(f"Reusing the validated avg2 cache: {cache}", flush=True)
        return
    sys.path.insert(0, str(ROOT / "AutoGPTQ"))
    import numpy as np
    from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig
    from datasets import load_dataset
    from transformers import AutoTokenizer
    os.environ["QDLM_SANDWICH_CONFIG"] = str(args.config)
    os.environ["QDLM_SANDWICH_PLAN_OUT"] = str(args.output / "sandwich_plan.json")
    os.environ["GPTQ_DUMP_CALIB_H"] = "0"
    print("Calibrating the new W1/W2/W3 allocation: WikiText2, 128 x 2048, seed 0. This is outside inference timing.", flush=True)
    qmodel = AutoGPTQForCausalLM.from_pretrained(args.model,
        BaseQuantizeConfig(bits=2, group_size=128, desc_act=False, sym=True),
        trust_remote_code=True, torch_dtype=torch.float16)
    try:
        tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=False, trust_remote_code=True)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True, trust_remote_code=True)
    train = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    encoded = tokenizer("\n\n".join(train["text"]), return_tensors="pt").input_ids
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    examples = []
    for _ in range(128):
        start = random.randint(0, encoded.shape[1] - 2048 - 1)
        ids = encoded[:, start:start + 2048]
        examples.append({"input_ids": ids, "attention_mask": torch.ones_like(ids)})
    sample.assert_idle_for_us()
    qmodel.quantize(examples)
    specs = []
    for name, module in qmodel.model.named_modules():
        if not hasattr(module, "qweight"):
            continue
        backend = "qlinear_binary" if module.bits == 1 else "qlinear_cuda_old"
        if not type(module).__module__.endswith(backend):
            raise ValueError(f"Unsupported packed source backend: {type(module)}")
        specs.append(dict(name=name, bits=module.bits, infeatures=module.infeatures,
                          outfeatures=module.outfeatures, group_size=module.group_size,
                          has_bias=module.bias is not None))
    check_specs(specs, bits=meta["cache_identity"]["layer_bits"])
    packed = qmodel._sandwich_packed_summary
    if packed["status"] != "pass" or packed["quantized_weight_average_bits"] != 2.0:
        raise ValueError("Packed avg2 validation failed")
    sample.assert_idle_for_us()
    plan = json.loads((args.output / "sandwich_plan.json").read_text())
    payload = {"identity": identity(args.model, args.config), "specs": specs,
               "state": qmodel.model.cpu().state_dict(), "packed_validation": packed,
               "sandwich_plan": plan}
    if payload["identity"] != meta["cache_identity"]:
        raise ValueError("Calibration sources changed while preparing weights")
    cache.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache.with_suffix(f".tmp.{os.getpid()}")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, cache)
    finally:
        temporary.unlink(missing_ok=True)
    write_json(args.output / "packed_validation.json", packed)
    print(f"New packed avg2 cache saved: {cache}", flush=True)


def source_attrs(spec, state):
    keys = ("qweight", "scales", "g_idx") if spec["bits"] == 1 else ("qweight", "qzeros", "scales", "g_idx")
    attrs = {k: state[spec["name"] + "." + k] for k in keys}
    attrs["bias"] = state[spec["name"] + ".bias"] if spec["has_bias"] else None
    prefix = spec["name"] + "."
    expected = set(keys) | ({"bias"} if spec["has_bias"] else set())
    actual = {k[len(prefix):] for k in state if k.startswith(prefix)}
    if actual != expected:
        raise ValueError(f"Unexpected packed state for {spec['name']}: {actual}")
    return attrs


def load_models(args, torch, out):
    from transformers import AutoModel
    from qdlm_humming_avg2_backend import convert_linear
    payload = load_payload(args, torch)
    specs, state = payload["specs"], payload["state"]
    model = AutoModel.from_pretrained(args.model, trust_remote_code=True,
        torch_dtype=torch.float16, low_cpu_mem_usage=True).eval()
    prefixes = tuple(s["name"] + "." for s in specs)
    unquant = {k: v for k, v in state.items() if not k.startswith(prefixes)}
    missing, unexpected = model.load_state_dict(unquant, strict=False)
    expected = {s["name"] + "." + k for s in specs
                for k in (["weight", "bias"] if s["has_bias"] else ["weight"])}
    if set(missing) != expected or unexpected:
        raise ValueError("Unquantized state does not match the cached model")
    reports = []
    for i, spec in enumerate(specs):
        sample.assert_idle_for_us()
        attrs = source_attrs(spec, state)
        layer, report = convert_linear(torch, SimpleNamespace(**spec, **attrs), spec["name"])
        parent, _, leaf = spec["name"].rpartition(".")
        setattr(model.get_submodule(parent), leaf, layer)
        reports.append(report)
        if (i + 1) % 16 == 0:
            print(f"GPU {args.gpu}: Humming conversion {i + 1}/128", flush=True)
    write_json(out / "conversion.json", reports)
    write_json(out / "packed_validation.json", payload["packed_validation"])
    write_json(out / "storage.json", {
        "humming_state_tensor_bytes": sum(v.numel() * v.element_size() for v in model.state_dict().values()),
        "note": "Stored tensors only; not runtime peak memory or a whole-model avg2 claim"})
    del payload, state, unquant, attrs, layer
    gc.collect()
    model.cuda().eval()
    fp16 = AutoModel.from_pretrained(args.model, trust_remote_code=True,
        torch_dtype=torch.float16, low_cpu_mem_usage=True).cuda().eval()
    torch.cuda.empty_cache()
    return {"fp16": fp16, VARIANTS[1]: model}


def worker(args):
    torch = check_gpu(args, humming=True)
    from transformers import AutoTokenizer
    from qdlm_benchmark_core import generate_clean
    cases = read_jsonl(args.output / "prompts.jsonl")
    shard = split_cases(cases)[args.gpu]
    out = args.output / f"gpu{args.gpu}"
    out.mkdir(exist_ok=False)
    write_json(out / "runtime.json", {"pid": os.getpid(), "physical_gpu": args.gpu,
        "uuid": os.environ["CUDA_VISIBLE_DEVICES"], "torch": str(torch.__version__),
        "cuda": torch.version.cuda, "humming_revision": sample.HUMMING_REV,
        "properties": str(torch.cuda.get_device_properties(0))})
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    for case in shard:
        if tokenizer(case["prompt"])["input_ids"] != case["input_ids"]:
            raise ValueError("Tokenization differs from the saved MMLU requests")
    models = load_models(args, torch, out)
    warmed = set()
    cumulative = dict.fromkeys(VARIANTS, 0.0)
    started = time.perf_counter()

    def generate(case, variant):
        torch.cuda.synchronize()
        request_start = time.perf_counter()
        ids = tokenizer(case["prompt"], return_tensors="pt")["input_ids"].cuda()
        torch.cuda.synchronize()
        gen_start = time.perf_counter()
        output = generate_clean(models[variant], ids, steps=128, gen_length=64, block_length=64)
        torch.cuda.synchronize()
        gen_seconds = time.perf_counter() - gen_start
        tokens = output[0, ids.shape[1]:].cpu().tolist()
        response = tokenizer.decode(tokens, skip_special_tokens=True)
        for stop in case["until"]:
            if stop:
                response = response.split(stop)[0]
        torch.cuda.synchronize()
        return {"generation_seconds": gen_seconds,
                "request_seconds": time.perf_counter() - request_start,
                "tokens": tokens, "response": response}

    def warm_shape(case, variant):
        if not warmed:
            generate(case, variant)
            return
        ids = tokenizer(case["prompt"], return_tensors="pt")["input_ids"].cuda()
        x = torch.full((1, ids.shape[1] + 64), 126336, dtype=torch.long, device="cuda")
        x[:, :ids.shape[1]] = ids
        for _ in range(2):
            logits = models[variant](x).logits
            predicted = torch.argmax(logits, dim=-1)
            probabilities = torch.softmax(logits, dim=-1)
            confidence = probabilities.gather(-1, predicted.unsqueeze(-1)).squeeze(-1)
            torch.topk(confidence[0], k=1)
            del logits, predicted, probabilities, confidence
        torch.cuda.synchronize()

    with torch.inference_mode(), (out / "timings.jsonl").open("x") as handle:
        for i, case in enumerate(shard):
            m = len(case["input_ids"]) + 64
            if m not in warmed:
                print(f"GPU {args.gpu}: warming M={m}; prompt {i + 1}/{len(shard)}", flush=True)
                for variant in VARIANTS:
                    sample.assert_idle_for_us()
                    warm_shape(case, variant)
                    sample.assert_idle_for_us()
                warmed.add(m)
            for repeat in range(args.repeats):
                order = VARIANTS if (i + repeat + args.gpu) % 2 == 0 else VARIANTS[::-1]
                for variant in order:
                    sample.assert_idle_for_us()
                    measurement = generate(case, variant)
                    sample.assert_idle_for_us()
                    row = {"case_id": case["case_id"], "task": case["task"], "doc_id": case["doc_id"],
                           "physical_gpu": args.gpu, "variant": variant, "repeat": repeat,
                           "prompt_tokens": len(case["input_ids"]), "generated_slots": 64, **measurement}
                    print(json.dumps(row), file=handle, flush=True)
                    cumulative[variant] += measurement["request_seconds"]
            progress = {"completed_pairs": i + 1, "total_pairs": len(shard), "gpu": args.gpu,
                        "elapsed_seconds_including_warmup": time.perf_counter() - started,
                        "measured_request_seconds": cumulative,
                        "running_speedup_ratio_of_all_repeats": cumulative["fp16"] / cumulative[VARIANTS[1]]}
            write_json(out / "progress.json", progress)
            if i == 0 or (i + 1) % 10 == 0 or i + 1 == len(shard):
                print(f"GPU {args.gpu}: paired {i + 1}/{len(shard)} | request speedup "
                      f"{progress['running_speedup_ratio_of_all_repeats']:.3f}x", flush=True)
    write_json(out / "complete.json", {"paired_prompts": len(shard), "repeats": args.repeats,
                                       "warmed_m": sorted(warmed)})


def score(args):
    meta = metadata(args)
    if args.mode != "full":
        raise ValueError("Smoke mode does not compute accuracy")
    sys.path.insert(0, str(ROOT / "lm-evaluation-harness"))
    from lm_eval import evaluator
    from lm_eval.api.model import LM
    from transformers import AutoTokenizer
    from benchmark_sandwich import request_key
    cases = read_jsonl(args.output / "prompts.jsonl")
    rows = read_jsonl(args.output / "timings.jsonl")
    summary = summarize(cases, rows, args.repeats, args.mode,
                        bits=meta["cache_identity"]["layer_bits"])
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    by_id = {c["case_id"]: c for c in cases}
    accuracies = {}
    for variant in VARIANTS:
        answers = {}
        for row in rows:
            if row["variant"] != variant or row["repeat"] != 0:
                continue
            case = by_id[row["case_id"]]
            answer = tokenizer.decode(row["tokens"], skip_special_tokens=False)
            for stop in case["until"]:
                if stop:
                    answer = answer.split(stop)[0]
            answer = tokenizer.decode(tokenizer(answer)["input_ids"], skip_special_tokens=True)
            answers[row["case_id"]] = answer

        class Replay(LM):
            def __init__(self):
                super().__init__()
                self.seen = set()

            def loglikelihood(self, requests):
                raise NotImplementedError("Generation tasks only")

            def loglikelihood_rolling(self, requests):
                raise NotImplementedError("Generation tasks only")

            def generate_until(self, requests):
                keys = [request_key(r) for r in requests]
                if len(set(keys)) != len(keys) or self.seen.intersection(keys):
                    raise ValueError("Repeated evaluation request")
                if not set(keys).issubset(answers):
                    raise ValueError("Evaluation requests changed; refusing mismatched scoring")
                self.seen.update(keys)
                return [answers[k] for k in keys]

        replay = Replay()
        result = evaluator.simple_evaluate(replay, tasks=["mmlu_generative"], num_fewshot=5,
            limit=80, random_seed=0, numpy_random_seed=1234, torch_random_seed=1234,
            fewshot_random_seed=1234, log_samples=False, confirm_run_unsafe_code=True)
        if replay.seen != set(answers) or len(answers) != 4560:
            raise ValueError("Accuracy replay did not cover all 4560 prompts")
        label = "fp16" if variant == "fp16" else "humming"
        accuracy = float(result["results"]["mmlu_generative"]["exact_match,get_response"])
        if not math.isfinite(accuracy) or not 0 <= accuracy <= 1:
            raise ValueError("Invalid MMLU accuracy")
        write_json(args.output / f"accuracy_{label}.json", result)
        accuracies[label] = accuracy
        print(f"{label} MMLU accuracy: {accuracy:.2%} (4560 requests)", flush=True)
    previous = json.loads((args.output / "summary.json").read_text())
    summary["gpu_job_wall_seconds_including_loading_and_warmup"] = previous["gpu_job_wall_seconds_including_loading_and_warmup"]
    summary["mmlu_accuracy"] = accuracies
    summary["accuracy_note"] = "First timed output per variant; identical saved prompts, generation and answer normalization to the prior full run."
    write_json(args.output / "summary.json", summary)


def stop_children(children):
    for child in children:
        # Kill the whole session, including compilation descendants.
        try:
            os.killpg(child.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 15
    for child in children:
        try:
            child.wait(timeout=max(0.01, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            pass
    for child in children:
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        child.wait()


def launch(args):
    import fcntl
    from bench_flute_shape_ab import gpu_state, try_lock
    bits = validate_config(args.config)
    print(f"Allocation: {SUPPORTED_ALLOCATIONS[bits]} | blocks by bit: {dict(Counter(bits))} | average selected weight bits: 2.0", flush=True)
    source = json.loads((args.source / "metadata.json").read_text())
    done = json.loads((args.source / "complete.json").read_text())
    if done.get("status") != "pass" or done.get("paired_prompts") != 4560:
        raise ValueError("The source full evaluation must have completed all 4560 pairs")
    if source["model"] != args.model or source["setup"] != SETUP:
        raise ValueError("Source model or evaluation setup differs from the matched standard")
    for filename in ("qdlm_benchmark_core.py",):
        if hashlib.sha256((ROOT / "tools" / filename).read_bytes()).hexdigest() != source["code_sha256"][filename]:
            raise ValueError(f"Generation implementation changed since the source run: {filename}")
    cases = selected_cases(read_jsonl(args.source / "prompts.jsonl"), args.mode)
    python = ROOT / ".venv/qdlm-humming/bin/python"
    if not python.is_file() or not Path(sample.BASE_PYTHON).is_file():
        raise FileNotFoundError("The existing qdlm and qdlm-humming Python environments are required")
    if not args.output.resolve().is_relative_to((HDD / "results").resolve()):
        raise ValueError("New experiment output must be under the HDD results directory")
    cache_identity = identity(args.model, args.config)
    cache = cache_path(cache_identity)
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "prompts.jsonl").open("x") as handle:
        for case in cases:
            print(json.dumps(case), file=handle)
    try:
        git = {"commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
               "status": subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True)}
    except (OSError, subprocess.CalledProcessError):
        git = {"note": "Git metadata unavailable"}
    write_json(args.output / "metadata.json", {"model": args.model, "source": str(args.source),
        "setup": SETUP, "mode": args.mode, "repeats": args.repeats, "cache": str(cache),
        "cache_identity": cache_identity, "config": str(args.config), "git": git,
        "humming_revision": sample.HUMMING_REV, "request_count": len(cases),
        "source_prompts_sha256": hashlib.sha256((args.source / "prompts.jsonl").read_bytes()).hexdigest(),
        "prompts_sha256": hashlib.sha256((args.output / "prompts.jsonl").read_bytes()).hexdigest(),
        "physical_gpus": [2, 3], "paired_on_same_gpu": True,
        "weight_scope": "128 selected linears, not every model parameter",
        "warmup": "One generation per model/GPU; two forwards and token selection for each later new M; excluded from timing"})
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    for key in list(env):
        if key.startswith(("QDLM_", "GPTQ_DUMP_", "LLADA_")):
            env.pop(key)
    env.update(HUMMING_DISABLE_PARALLEL_BUILD="1", HUMMING_USE_TORCH_STABLE_API="0",
        HUMMING_CACHE_DIR=str(HDD / "cache/humming"), HUMMING_TMP_DIR=str(HDD / "cache/humming_tmp"),
        TORCH_EXTENSIONS_DIR=str(HDD / "cache/torch_extensions_humming"),
        MAX_JOBS="2", OMP_NUM_THREADS="4", TOKENIZERS_PARALLELISM="false",
        HF_DATASETS_CACHE=str(HDD / "cache/hf_datasets"))
    common = [str(Path(__file__).resolve()), "--output", str(args.output), "--source", str(args.source),
              "--model", args.model, "--config", str(args.config), "--mode", args.mode,
              "--repeats", str(args.repeats)]
    children = []

    def interrupted(signum, frame):
        raise InterruptedError(f"Received signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)

    def run_phase(phase, gpus, executable):
        children.clear()
        for gpu in gpus:
            child_env = dict(env, CUDA_VISIBLE_DEVICES=devices[gpu], QDLM_PHYSICAL_GPU=str(gpu))
            child = subprocess.Popen([str(executable), "-u", *common, "--phase", phase, "--gpu", str(gpu)],
                env=child_env, start_new_session=True)
            children.append(child)
            print(f"Phase {phase}, physical GPU {gpu}: PID {child.pid}", flush=True)
        write_json(args.output / "pids.json", {"parent": os.getpid(), "phase": phase,
                                               "children": [c.pid for c in children]})
        next_gpu_check = 0.0
        while any(c.poll() is None for c in children):
            if any(c.poll() not in (None, 0) for c in children):
                raise RuntimeError(f"Phase {phase} failed; stopping all workers")
            if time.monotonic() >= next_gpu_check:
                current_devices, current_busy = gpu_state()
                if current_devices != devices:
                    raise RuntimeError("Physical GPU UUID mapping changed")
                allowed = {c.pid for c in children}
                others = {g: sorted(current_busy[devices[g]] - allowed) for g in (2, 3)}
                if any(others.values()):
                    raise RuntimeError(f"Other GPU compute processes appeared during {phase}: {others}")
                next_gpu_check = time.monotonic() + 30
            time.sleep(2)
        if any(c.returncode != 0 for c in children):
            raise RuntimeError(f"Phase {phase} failed")

    try:
        lockpath = ROOT / "logs/dlm_sandwich_paired_2gpu.lock"
        lockpath.parent.mkdir(parents=True, exist_ok=True)
        with lockpath.open("a") as lock:
            while True:
                if try_lock(lock):
                    devices, busy = gpu_state()
                    if all(not busy[devices[g]] for g in (2, 3)):
                        break
                    fcntl.flock(lock, fcntl.LOCK_UN)
                if args.wait_hours == 0:
                    raise RuntimeError("Physical GPUs 2,3 or the QDLM lock are busy")
                print(f"Waiting for physical GPUs 2,3 and the QDLM lock. Next check in {args.wait_hours:g} hours.", flush=True)
                time.sleep(args.wait_hours * 3600)
            write_json(args.output / "devices.json", devices)
            run_phase("preflight", (2,), python)
            run_phase("prepare", (2,), sample.BASE_PYTHON)
            started = time.perf_counter()
            run_phase("worker", (2, 3), python)
        rows = []
        for gpu, shard in split_cases(cases).items():
            finished = json.loads((args.output / f"gpu{gpu}/complete.json").read_text())
            if finished["paired_prompts"] != len(shard) or finished["repeats"] != args.repeats:
                raise ValueError("Worker completion count mismatch")
            rows.extend(read_jsonl(args.output / f"gpu{gpu}/timings.jsonl"))
        summary = summarize(cases, rows, args.repeats, args.mode,
                            bits=cache_identity["layer_bits"])
        summary["gpu_job_wall_seconds_including_loading_and_warmup"] = time.perf_counter() - started
        with (args.output / "timings.jsonl").open("x") as handle:
            for row in rows:
                print(json.dumps(row), file=handle)
        write_json(args.output / "summary.json", summary)
        print("Paired latency:", json.dumps(summary["latency"]["combined"], indent=2), flush=True)
        accuracy_files = []
        if args.mode == "full":
            print("Scoring both models on CPU using saved tokens; no extra generation.", flush=True)
            children.clear()
            scorer = subprocess.Popen([sample.BASE_PYTHON, "-u", *common, "--phase", "score"],
                env=dict(env, CUDA_VISIBLE_DEVICES=""), start_new_session=True)
            children.append(scorer)
            write_json(args.output / "pids.json", {"parent": os.getpid(), "phase": "score", "children": [scorer.pid]})
            if scorer.wait() != 0:
                raise RuntimeError("Accuracy scoring failed; saved timings and predictions are preserved")
            for label in ("fp16", "humming"):
                name = f"accuracy_{label}.json"
                result = json.loads((args.output / name).read_text())
                if not 0 <= result["results"]["mmlu_generative"]["exact_match,get_response"] <= 1:
                    raise ValueError("Missing or invalid final accuracy")
                accuracy_files.append(name)
        metadata(args)
        write_json(args.output / "complete.json", {"status": "pass", "mode": args.mode,
            "paired_prompts": len(cases), "repeats": args.repeats,
            "accuracy_computed": args.mode == "full", "accuracy_files": accuracy_files})
        print(f"Completion verified: {len(cases)} paired prompts; mode={args.mode}. Results: {args.output}", flush=True)
    except BaseException as exc:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        stop_children(children)
        write_json(args.output / "failure.json", {"error": str(exc)})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["launch", "preflight", "prepare", "worker", "score"], default="launch")
    parser.add_argument("--source", type=Path,
        default=HDD / "results/humming_full/humming_full_20261106_110354_1541123")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--model", default="/workspace/hdd/datasets/zwang97/models/LLaDA-8B-Instruct")
    parser.add_argument("--mode", choices=["full", "smoke"], default="full")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--gpu", type=int, choices=[2, 3])
    parser.add_argument("--wait-hours", type=float, default=3)
    args = parser.parse_args()
    if args.repeats < 1 or not math.isfinite(args.wait_hours) or args.wait_hours < 0:
        parser.error("Positive repeats and finite nonnegative wait-hours are required")
    if args.phase in ("preflight", "prepare", "worker") and args.gpu is None:
        parser.error("GPU phases require --gpu 2 or --gpu 3")
    os.chdir(ROOT)
    args.config = args.config.resolve()
    if not args.config.is_relative_to(ROOT):
        parser.error("The avg2 configuration must be inside the QDLM repository")
    args.source = args.source.resolve()
    args.output = args.output.resolve()
    {"launch": launch, "preflight": preflight, "prepare": prepare,
     "worker": worker, "score": score}[args.phase](args)


if __name__ == "__main__":
    main()
