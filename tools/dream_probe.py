"""Fixed-trajectory depth diagnostics for Dream, independent of inference timing."""

import json
from contextlib import ExitStack, contextmanager
from statistics import fmean

import torch


TARGETS = ("self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")


def _write(stream, row):
    print(json.dumps(row, allow_nan=False), file=stream)


def _positions(state, device, mask_id):
    ids = state["input_ids"].to(device)
    start = state["prompt_tokens"]
    if ids.ndim != 2 or ids.shape[0] != 1 or not 0 < start < ids.shape[1]:
        raise ValueError("Expected one unpadded Dream prompt with a response suffix")
    masked = (ids[0, start:] == mask_id).nonzero().flatten() + start
    if not masked.numel():
        raise ValueError("Probe snapshots must precede the last unmasking update")
    # Dream generation shifts logits right before selecting masked positions.
    return ids, masked - 1


def _energy_stats(energy):
    top, indices = energy.topk((energy.numel() + 99) // 100)
    total = energy.sum().clamp_min(1e-30)
    return {"top1_share": float(top[0] / total), "top1pct_share": float(top.sum() / total),
            "top1_channel": int(indices[0]), "salient_channels": indices.tolist()}


def _activation_pass(model, states, mask_id, device, stream):
    # Average channel energy over tokens within each state, then over states.
    pooled, per_state = {}, []
    for state in states:
        ids, positions = _positions(state, device, mask_id)
        values = {}

        def capture(key):
            def hook(module, args):
                x = args[0][0]
                values[key] = (x.float().square().mean(0),
                               x.index_select(0, positions).float().square().mean(0))
            return hook

        with ExitStack() as stack:
            for idx, block in enumerate(model.model.layers):
                for name in TARGETS:
                    module = block.get_submodule(name)
                    handle = module.register_forward_pre_hook(capture((idx, name)))
                    stack.callback(handle.remove)
            model.model(ids, attention_mask="full", use_cache=False, return_dict=True)
        if len(values) != len(model.model.layers) * len(TARGETS):
            raise RuntimeError("Missing Dream input activations")
        salients = {}
        for key, (energy, predictor_energy) in values.items():
            idx, name = key
            pooled.setdefault(key, torch.zeros_like(energy)).add_(energy)
            all_tokens = _energy_stats(energy)
            salients[key] = all_tokens["salient_channels"]
            _write(stream, dict(case_id=state["case_id"], step=state["step"], layer=idx,
                                module=name, all_tokens=all_tokens,
                                predictors=_energy_stats(predictor_energy)))
        per_state.append(salients)
    return {key: _energy_stats(x / len(states)) for key, x in pooled.items()}, per_state


def _rtn(weight):
    """Match the vendored GPTQ Quantizer, sym=True, bits=2, per row and group."""
    groups = weight.reshape(-1, 128)
    lo, hi = torch.aminmax(groups, dim=1, keepdim=True)
    hi = torch.maximum(-lo, hi)
    # Quantizer mirrors negative ranges; entirely positive groups start at zero.
    scale = torch.where(lo < 0, 2 * hi, hi) / 3
    scale = torch.where(hi == 0, 2 / 3, scale)
    codes = (groups / scale).round().clamp(-2, 1)
    return (codes * scale).reshape_as(weight)


def _column_errors(weight, quant):
    # Chunk along output features: the largest Dream FFN has 67.9M elements.
    sums = torch.zeros(3, weight.shape[1], device=weight.device, dtype=torch.float32)
    for w, q in zip(weight.split(512), quant.split(512)):
        x = w.float()
        rtn = _rtn(x).to(weight.dtype).float()
        sums[0].add_(x.square().sum(0))
        sums[1].add_((q.float() - x).square().sum(0))
        sums[2].add_((rtn - x).square().sum(0))
    return sums.cpu()


def _relative_errors(sums, salient):
    mask = torch.zeros(sums.shape[1], dtype=torch.bool)
    mask[salient] = True
    result = {}
    for label, selected in (("salient", mask), ("other", ~mask)):
        norm, gptq, rtn = sums[:, selected].sum(1)
        result[label] = {"columns": int(selected.sum()),
                         "gptq_relative_l2": float((gptq / norm.clamp_min(1e-30)).sqrt()),
                         "rtn_relative_l2": float((rtn / norm.clamp_min(1e-30)).sqrt())}
    return result


@contextmanager
def _replace(block, weights):
    """Use dequantized W2 weights in the same dense kernels, preserving FP16 storage."""
    original = {}
    try:
        for name in TARGETS:
            module = block.get_submodule(name)
            original[module] = module.weight
            module.weight = torch.nn.Parameter(weights[name], requires_grad=False)
        yield
    finally:
        for module, weight in original.items():
            module.weight = weight


def _snapshot(model, ids, positions, layer):
    # Keep only the residual rows predicting currently masked tokens. Avoid
    # constructing the full [sequence, 152064] logits for every probe.
    hidden = []

    def collect(module, args, output):
        hidden.append(output[0][0].index_select(0, positions))

    with ExitStack() as stack:
        for idx in range(layer, len(model.model.layers)):
            stack.callback(model.model.layers[idx].register_forward_hook(collect).remove)
        result = model.model(ids, attention_mask="full", use_cache=False, return_dict=True)
    if len(hidden) != len(model.model.layers) - layer:
        raise RuntimeError("Missing Dream residual outputs")
    logits = model.lm_head(result.last_hidden_state[0].index_select(0, positions))
    return hidden, torch.log_softmax(logits.float(), dim=-1)


def _compare(model, layer, weights, ids, positions):
    ref, p = _snapshot(model, ids, positions, layer)
    with _replace(model.model.layers[layer], weights):
        changed, q = _snapshot(model, ids, positions, layer)
    drift = torch.stack([(b.float() - a.float()).norm() / a.float().norm().clamp_min(1e-30)
                         for a, b in zip(ref, changed)]).tolist()
    kl = (p.exp() * (p - q)).sum(-1).mean()
    return {"local_relative_l2": drift[0], "final_relative_l2": drift[-1],
            "downstream_relative_l2": drift,
            "masked_kl_fp_to_quant": float(kl),
            "masked_top1_flip_rate": float((p.argmax(-1) != q.argmax(-1)).float().mean())}


@torch.inference_mode()
def probe(model, states, layers, get_weights, out):
    """Analyze states captured before Dream's FP16 updates; no trajectory branching."""
    layers, states = list(layers), list(states)
    if model.training or not states or not layers or len(layers) != len(set(layers)):
        raise ValueError("Expected an eval model, states and distinct probe layers")
    if min(layers) < 0 or max(layers) >= len(model.model.layers):
        raise ValueError("Invalid probe layer")
    if len({(s["case_id"], s["step"]) for s in states}) != len(states):
        raise ValueError("Duplicate probe state")
    device = next(model.parameters()).device
    mask_id = model.config.mask_token_id
    out.mkdir(parents=True, exist_ok=True)
    print(f"Dream FP16 activation analysis: {len(states)} snapshots", flush=True)
    with (out / "activations.jsonl").open("w") as stream:
        pooled, salient = _activation_pass(model, states, mask_id, device, stream)
    summary = {
        "states": len(states), "layers": layers, "bits": 2, "group_size": 128,
        "protocol": "FP16 snapshots; equal weight per state; top ceil(1%) by mean-square "
                    "input across all tokens; errors are relative Frobenius norms. Residual "
                    "drifts use pre-final-norm block outputs at mask index minus one, "
                    "starting at the perturbed block. KL is in nats per masked token.",
        "activation": [dict(layer=i, module=name, **stats)
                       for (i, name), stats in sorted(pooled.items())],
        "preservation": [], "perturbation": [],
    }
    with (out / "preservation.jsonl").open("w") as cols, (out / "perturbations.jsonl").open("w") as effects:
        for idx in layers:
            block = model.model.layers[idx]
            weights = get_weights(idx)
            if set(weights) != set(TARGETS):
                raise ValueError("Expected four W2 projections at layer " + str(idx))
            for name in TARGETS:
                w = block.get_submodule(name).weight
                if w.shape != weights[name].shape or w.dtype != weights[name].dtype:
                    raise ValueError(f"Weight shape or dtype mismatch: {idx} {name}")
                weights[name] = weights[name].to(w.device)
                errors = _column_errors(w, weights[name])
                stats = _relative_errors(errors, pooled[idx, name]["salient_channels"])
                summary["preservation"].append(dict(layer=idx, module=name, **stats))
                for state, keys in zip(states, salient):
                    _write(cols, dict(case_id=state["case_id"], step=state["step"], layer=idx,
                                      module=name, **_relative_errors(errors, keys[idx, name])))
            rows = []
            for state in states:
                ids, positions = _positions(state, device, mask_id)
                row = _compare(model, idx, weights, ids, positions)
                _write(effects, dict(case_id=state["case_id"], step=state["step"], layer=idx,
                                     mask_count=positions.numel(), **row))
                rows.append(row)
            del weights
            cols.flush()
            effects.flush()
            mean = {k: fmean(r[k] for r in rows) for k in rows[0] if k != "downstream_relative_l2"}
            mean["downstream_relative_l2"] = [
                fmean(group) for group in zip(*(r["downstream_relative_l2"] for r in rows))]
            summary["perturbation"].append(dict(layer=idx, **mean))
            print(f"Dream W2 layer {idx}: local {mean['local_relative_l2']:.5f} "
                  f"final {mean['final_relative_l2']:.5f} KL {mean['masked_kl_fp_to_quant']:.5f}",
                  flush=True)
    (out / "probe_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary
