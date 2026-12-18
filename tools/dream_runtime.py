"""Dream-v0-Instruct-7B: native decoding, matched probes and packed W2/W3."""
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

from bench_humming_samples import ROOT, HDD, HUMMING_REV, assert_idle_for_us
from bench_humming_full import write_json

DIMS = {"self_attn.o_proj": (3584, 3584), "mlp.gate_proj": (3584, 18944),
        "mlp.up_proj": (3584, 18944), "mlp.down_proj": (18944, 3584)}
BITS = (2,) * 7 + (3,) * 14 + (2,) * 7
MASK = 151666
SLOTS = 64
# The native sampler can transfer zero tokens for many initial steps when T > L.
SNAPSHOTS = (0, 96, 120)
GENERATION = dict(steps=128, max_new_tokens=SLOTS, alg="maskgit_plus", alg_temp=0.0,
                  temperature=0.0, top_p=None, top_k=None, mask_token_id=MASK,
                  output_history=False, return_dict_in_generate=False)


def setup_transformers():
    import transformers
    if transformers.__version__ != "4.46.2":
        raise RuntimeError("Use the Dream launcher with transformers 4.46.2")
    # Existing system-site-packages may include torchvision for a different
    # CUDA build. This is a text-only path; avoid importing vision kernels.
    transformers.utils.import_utils._torchvision_available = False


def load_model(path):
    import torch
    from transformers import AutoModel, AutoTokenizer
    options = dict(trust_remote_code=True, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(path, use_fast=False, **options)
    model = AutoModel.from_pretrained(path, torch_dtype=torch.float16,
                                      low_cpu_mem_usage=True, attn_implementation="sdpa", **options)
    model.config.use_cache = False
    model.requires_grad_(False).eval()
    if (not callable(getattr(model, "diffusion_generate", None))
            or model.config.mask_token_id != MASK or len(model.model.layers) != 28):
        raise ValueError("Expected the Dream-v0-Instruct-7B architecture")
    for block in model.model.layers:
        for name, (k, n) in DIMS.items():
            linear = block.get_submodule(name)
            if (tuple(linear.weight.shape) != (n, k) or linear.bias is not None
                    or linear.weight.dtype != torch.float16):
                raise ValueError(f"Unexpected Dream projection {name}")
    return model.cuda(), tokenizer


def native(model, ids, hook=None):
    if ids.ndim != 2 or ids.shape[0] != 1:
        raise ValueError("Expected a single unpadded Dream prompt")
    options = {} if hook is None else {"generation_logits_hook_func": hook}
    result = model.diffusion_generate(ids, **GENERATION, **options)
    if result.shape != (1, ids.shape[1] + SLOTS):
        raise ValueError("Unexpected Dream generation length")
    return result


def capture_states(model, cases):
    import torch
    states = []
    for case in cases:
        ids = torch.tensor([case["input_ids"]], dtype=torch.long, device=model.device)
        start = ids.size(1)
        seen = []

        def capture(step, x, logits):
            if step in SNAPSHOTS:
                copy = x.detach().to("cpu", copy=True)
                count = int((copy[0, start:] == MASK).sum())
                if not count or not torch.isfinite(logits[0, start-1:-1]).all():
                    raise ValueError("Invalid FP16 trajectory: nonfinite logits or no response masks")
                states.append(dict(case_id=case["case_id"], step=step, input_ids=copy,
                                   prompt_tokens=start, masked_slots=count))
                seen.append(step)
            return logits

        native(model, ids, capture)
        if tuple(seen) != SNAPSHOTS:
            raise ValueError("The checkpoint lacks the expected Dream logits hook")
        counts = [s["masked_slots"] for s in states[-len(SNAPSHOTS):]]
        if not counts[0] == SLOTS or not all(a > b for a, b in zip(counts, counts[1:])):
            raise ValueError(f"Expected distinct states with decreasing mask counts: {counts}")
        print(f"FP16 {case['task']}: steps={SNAPSHOTS}, masked slots={counts}", flush=True)
    return states


def fingerprint(model):
    folder = Path(model)
    files = {p.name: [p.stat().st_size, p.stat().st_mtime_ns] for p in sorted(folder.iterdir())
             if p.is_file() and p.suffix in (".json", ".py", ".safetensors", ".txt", ".bin")}
    paths = [ROOT / "tools" / name for name in
             ("dream_gptq.py", "dream_runtime.py", "qdlm_flute_backend.py",
              "qdlm_humming_avg2_backend.py")]
    paths += [ROOT / "AutoGPTQ/auto_gptq/quantization" / name for name in ("gptq.py", "quantizer.py")]
    return dict(model=str(folder.resolve()), files=files, layer_bits=list(BITS),
                calibration="WikiText2 raw v1 train 128x2048 seed 0, group128, symmetric",
                code={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
                backend=HUMMING_REV)


def cache_dir(identity):
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:24]
    return HDD / "cache/dream_gptq_w23" / key


def unpack_source(name, packed, bits):
    import torch
    k, n = DIMS[name]
    shapes = dict(qweight=(k // 32 * bits, n), scales=(k // 128, n),
                  qzeros=(k // 128, n // 32 * bits), g_idx=(k,))
    if set(packed) != set(shapes):
        raise ValueError(f"Unexpected packed tensors: {name}")
    for key, shape in shapes.items():
        dtype = torch.float16 if key == "scales" else torch.int32
        if tuple(packed[key].shape) != shape or packed[key].dtype != dtype:
            raise ValueError(f"Invalid packed {name}.{key} for W{bits}")
    return SimpleNamespace(**packed, bits=bits, group_size=128, infeatures=k,
                           outfeatures=n, bias=None)


def read_block(folder, index, bits):
    import torch
    data = torch.load(folder / f"block_{index:02d}.pt", map_location="cpu", weights_only=True)
    if data["index"] != index or data["bits"] != bits or set(data["packed"]) != set(DIMS):
        raise ValueError(f"Mismatched packed block {index}")
    return {name: unpack_source(name, packed, bits) for name, packed in data["packed"].items()}


def calibrate_to(model, tokenizer, folder, plan, independent, samples):
    import torch
    from dream_gptq import calibrate
    folder.mkdir(parents=True, exist_ok=True)
    saved = set()

    def save_layer(index, packed):
        if index not in plan or index in saved or set(packed) != set(DIMS):
            raise ValueError(f"Unexpected GPTQ target block: {index}")
        for name, tensors in packed.items():
            unpack_source(name, tensors, plan[index])
        dst = folder / f"block_{index:02d}.pt"
        temp = dst.with_suffix(f".{os.getpid()}.tmp")
        try:
            torch.save(dict(index=index, bits=plan[index], packed=packed), temp)
            os.replace(temp, dst)
        finally:
            temp.unlink(missing_ok=True)
        saved.add(index)
        print(f"Saved block {index} W{plan[index]} ({len(saved)}/{len(plan)})", flush=True)
        assert_idle_for_us()

    calibrate(model, tokenizer, plan, samples=samples, independent=independent,
              save_layer=save_layer)
    if saved != set(plan):
        raise RuntimeError("Incomplete calibration")


def verify_humming(torch):
    from importlib.metadata import distribution
    dist = distribution("humming-kernels")
    revision = json.loads(dist.read_text("direct_url.json") or "{}").get("vcs_info", {}).get("commit_id")
    if str(torch.__version__) != "2.7.1+cu128" or revision != HUMMING_REV:
        raise RuntimeError("Use the pinned qdlm-humming environment")


def preflight(torch, output):
    from bench_flute_shape_ab import make_source
    from qdlm_humming_avg2_backend import convert_linear
    verify_humming(torch)
    records = []
    for bits in (2, 3):
        for k, n in sorted(set(DIMS.values())):
            name = f"w{bits}_{k}_{n}"
            print(f"Checking native Humming {name}", flush=True)
            source = make_source(torch, bits, k, n)
            source.qzeros = source.qzeros.contiguous()
            linear, record = convert_linear(torch, source, name, (1, 32, 544))
            records.append(record)
            del linear
    write_json(output / "preflight.json", records)


def install_humming(torch, model, folder, output):
    from qdlm_humming_avg2_backend import convert_linear
    records = []
    for index, bits in enumerate(BITS):
        block = model.model.layers[index]
        for name, source in read_block(folder, index, bits).items():
            full = f"model.layers.{index}.{name}"
            projection, record = convert_linear(torch, source, full)
            parent, attr = name.split(".")
            setattr(getattr(block, parent), attr, projection)
            records.append(record)
        print(f"Humming {index + 1}/28, W{bits}", flush=True)
    expected = {f"model.layers.{i}.{name}" for i in range(28) for name in DIMS}
    installed = {n for n, m in model.named_modules() if getattr(m, "QUANT_TYPE", "") == "humming"}
    if expected != installed or len(records) != 112:
        raise RuntimeError("Incomplete Humming coverage")
    selected = sum(k * n for k, n in DIMS.values()) * len(BITS)
    average = sum(row["packed_weight_bytes"] for row in records) * 8 / selected
    if average != 2.5 or selected != 6_062_866_432:
        raise RuntimeError("Unexpected Dream packed weight budget")
    write_json(output / "conversion.json", dict(records=records, selected_weights=selected,
                                               selected_weight_average_bits=average))
    model.eval()


def benchmark(torch, args, cases, folder):
    from bench_humming_full import split_cases
    import time
    verify_humming(torch)
    output = args.output / f"gpu{args.gpu}"
    output.mkdir()
    shard = split_cases(cases)[args.gpu]
    quant, tokenizer = load_model(args.model)
    install_humming(torch, quant, folder, output)
    fp16, _ = load_model(args.model)
    models = {"fp16": fp16, "humming": quant}
    variants = list(models)
    warmed = set()
    totals = dict.fromkeys(variants, 0.0)
    write_json(output / "runtime.json", dict(pid=os.getpid(), torch=str(torch.__version__),
               gpu=args.gpu, uuid=os.environ["CUDA_VISIBLE_DEVICES"], device=torch.cuda.get_device_name()))

    def timed(model, case):
        torch.cuda.synchronize()
        start = time.perf_counter()
        ids = tokenizer(case["prompt"], add_special_tokens=False, return_tensors="pt").input_ids.cuda()
        torch.cuda.synchronize()
        begin = time.perf_counter()
        result = native(model, ids)
        torch.cuda.synchronize()
        generation = time.perf_counter() - begin
        tokens = result[0, ids.size(1):].cpu().tolist()
        response = tokenizer.decode(tokens, skip_special_tokens=False)
        return dict(generation_seconds=generation, request_seconds=time.perf_counter() - start,
                    tokens=tokens, response=response)

    with torch.inference_mode(), (output / "timings.jsonl").open("x") as stream:
        for i, case in enumerate(shard):
            if tokenizer(case["prompt"], add_special_tokens=False)["input_ids"] != case["input_ids"]:
                raise ValueError("Dream tokenization changed")
            m = len(case["input_ids"]) + SLOTS
            if m not in warmed:
                print(f"GPU {args.gpu}: warmup M={m}", flush=True)
                for model in models.values():
                    if not warmed:
                        timed(model, case)
                    else:
                        x = torch.tensor([case["input_ids"] + [MASK] * SLOTS], device="cuda")
                        for _ in range(2):
                            model(x, attention_mask="full", use_cache=False)
                        torch.cuda.synchronize()
                warmed.add(m)
            for rep in range(args.repeats):
                order = variants if (i + rep + args.gpu) % 2 == 0 else variants[::-1]
                for variant in order:
                    assert_idle_for_us()
                    measured = timed(models[variant], case)
                    assert_idle_for_us()
                    row = dict(case_id=case["case_id"], task=case["task"], doc_id=case["doc_id"],
                               physical_gpu=args.gpu, variant=variant, repeat=rep, **measured)
                    totals[variant] += row["request_seconds"]
                    print(json.dumps(row), file=stream, flush=True)
            speed = totals["fp16"] / totals["humming"]
            write_json(output / "progress.json", dict(completed_pairs=i+1, total_pairs=len(shard),
                       request_seconds=totals, running_speedup_all_repeats=speed))
            if i == 0 or (i + 1) % 10 == 0 or i + 1 == len(shard):
                print(f"GPU {args.gpu}: {i+1}/{len(shard)} pairs, running {speed:.4f}x", flush=True)
