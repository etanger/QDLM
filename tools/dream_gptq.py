"""Layerwise Dream GPTQ with CPU calibration caches and extension-free packing."""

import importlib.util
from pathlib import Path
import random
import sys
from types import ModuleType, SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
TARGET_GROUPS = (("self_attn.o_proj",), ("mlp.gate_proj", "mlp.up_proj"),
                 ("mlp.down_proj",))
TARGETS = tuple(name for group in TARGET_GROUPS for name in group)
GROUP_SIZE = 128
CALIBRATION_LENGTH = 2048


def load_gptq():
    """Load the vendored algorithm without importing auto_gptq or CUDA extensions."""
    package = "_qdlm_dream_quantization"
    if package + ".gptq" not in sys.modules:
        directory = ROOT / "AutoGPTQ/auto_gptq/quantization"
        namespace = ModuleType(package)
        namespace.__path__ = [str(directory)]
        sys.modules[package] = namespace
        for name in ("quantizer", "gptq"):
            spec = importlib.util.spec_from_file_location(package + "." + name,
                                                          directory / (name + ".py"))
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)
    return sys.modules[package + ".gptq"].GPTQ


def pack_codes_axis0(codes, bits):
    """Pack 32 codes into `bits` int32 words, including crossing W3 fields."""
    if bits not in (2, 3) or codes.ndim != 2 or codes.shape[0] % 32:
        raise ValueError("Expected W2/W3 codes with an axis-0 dimension divisible by 32")
    if codes.is_floating_point() or bool(((codes < 0) | (codes >= 2**bits)).any()):
        raise ValueError("Quantized codes must be integers in the declared bit range")
    blocks = codes.reshape(-1, 32, codes.shape[1]).to(torch.int64)
    packed = torch.zeros((blocks.shape[0], bits, codes.shape[1]),
                         dtype=torch.int64, device=codes.device)
    for index in range(32):
        word, shift = divmod(index * bits, 32)
        packed[:, word] |= (blocks[:, index] << shift) & 0xFFFFFFFF
        if shift + bits > 32:
            packed[:, word + 1] |= blocks[:, index] >> (32 - shift)
    return packed.reshape(-1, codes.shape[1]).to(torch.int32)


@torch.no_grad()
def pack_linear(linear, bits, scales, zeros, g_idx):
    """Store symmetric group-128 GPTQ weights in AutoGPTQ's CPU tensor format."""
    if not isinstance(linear, torch.nn.Linear) or linear.weight.dtype != torch.float16:
        raise ValueError("Expected an FP16 torch.nn.Linear")
    if linear.bias is not None:
        raise ValueError("The four selected Dream projections must be bias-free")
    n, k = linear.weight.shape
    if bits not in (2, 3) or k % GROUP_SIZE or n % 32:
        raise ValueError("Unsupported bit width or matrix dimensions")
    expected = torch.arange(k, dtype=torch.int32) // GROUP_SIZE
    if not torch.equal(g_idx.detach().cpu().to(torch.int32), expected):
        raise ValueError("Only contiguous groups without activation ordering are supported")
    if tuple(scales.shape) != (n, k // GROUP_SIZE) or zeros.shape != scales.shape:
        raise ValueError("Unexpected GPTQ scale or zero-point shape")
    if not bool(torch.all(zeros == 2**(bits - 1))):
        raise ValueError("Expected symmetric integer GPTQ zero points")
    stored_scales = scales.detach().T.contiguous().cpu().half()
    if not bool(torch.isfinite(stored_scales).all()) or not bool((stored_scales > 0).all()):
        raise ValueError("Scales must remain finite and positive in FP16")
    weight = linear.weight.detach().cpu()
    if not bool(torch.isfinite(weight).all()):
        raise ValueError("Cannot pack nonfinite weights")
    qweight = torch.empty(k // 32 * bits, n, dtype=torch.int32)
    for group, start in enumerate(range(0, k, GROUP_SIZE)):
        codes = torch.round(weight[:, start:start + GROUP_SIZE].float()
                            / stored_scales[group, :, None].float()).to(torch.int32)
        codes += 2**(bits - 1)
        words = pack_codes_axis0(codes.T.contiguous(), bits)
        qweight[start // 32 * bits:(start + GROUP_SIZE) // 32 * bits] = words
    zero_codes = torch.full((n, k // GROUP_SIZE), 2**(bits - 1) - 1, dtype=torch.int32)
    qzeros = pack_codes_axis0(zero_codes, bits).T.contiguous()
    return dict(qweight=qweight, scales=stored_scales, qzeros=qzeros, g_idx=expected)


def reference_weight(packed, bits):
    """Decode CPU packed weights for calibration propagation and verification."""
    from qdlm_flute_backend import reference_weight as decode
    n = packed["scales"].shape[1]
    k = packed["g_idx"].numel()
    return decode(SimpleNamespace(bits=bits, infeatures=k, outfeatures=n,
                                  group_size=GROUP_SIZE, bias=None, **packed)).T.contiguous()


def _move(value, device):
    if isinstance(value, torch.Tensor):
        return value.detach().to(device)
    if isinstance(value, dict):
        return {key: _move(item, device) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_move(item, device) for item in value)
    if isinstance(value, list):
        return [_move(item, device) for item in value]
    return value


class _CapturedInput(Exception):
    pass


@torch.no_grad()
def calibrate(model, tokenizer, bits_by_layer, *, samples=128, independent=False, save_layer):
    """Calibrate selected blocks; independent mode restores every original weight.

    save_layer(index, packed) receives four relative module names, each containing
    CPU qweight/scales/qzeros/g_idx tensors. Sequential mode retains reconstructed
    packed weights in the dense modules so later blocks see deployed quantization
    error. No CUDA quantized-linear extension is loaded.
    """
    from datasets import load_dataset

    if not isinstance(samples, int) or samples < 1:
        raise ValueError("samples must be a positive integer")
    layers = model.model.layers
    if not bits_by_layer or any(type(i) is not int or not 0 <= i < len(layers)
                               or b not in (2, 3) for i, b in bits_by_layer.items()):
        raise ValueError("Supply valid Dream layer indices and W2/W3 bit widths")
    devices = {p.device for p in model.parameters()}
    if len(devices) != 1 or next(iter(devices)).type != "cuda":
        raise ValueError("Calibration requires an already loaded model on one CUDA device")
    device = next(iter(devices))
    for i in bits_by_layer:
        for name in TARGETS:
            linear = layers[i].get_submodule(name)
            if not isinstance(linear, torch.nn.Linear) or linear.weight.dtype != torch.float16:
                raise ValueError(f"Expected FP16 Dream linear: layer {i} {name}")
            if linear.bias is not None:
                raise ValueError(f"Unexpected bias: layer {i} {name}")
    GPTQ = load_gptq()
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    tokens = tokenizer("\n\n".join(dataset["text"]), return_tensors="pt").input_ids.cpu()
    if tokens.shape[1] <= CALIBRATION_LENGTH:
        raise ValueError("Calibration corpus is shorter than the requested segment length")
    del dataset
    rng = random.Random(0)
    inputs, arguments = [], []

    def capture(_module, args, kwargs):
        if not args or not isinstance(args[0], torch.Tensor):
            raise ValueError("Expected positional Dream hidden states")
        inputs.append(args[0].detach().cpu())
        arguments.append((_move(args[1:], "cpu"), _move(kwargs, "cpu")))
        raise _CapturedInput()

    training, use_cache = model.training, model.config.use_cache
    model.eval()
    model.config.use_cache = False
    hook = layers[0].register_forward_pre_hook(capture, with_kwargs=True)
    try:
        for _ in range(samples):
            start = rng.randint(0, tokens.shape[1] - CALIBRATION_LENGTH - 1)
            ids = tokens[:, start:start + CALIBRATION_LENGTH].to(device)
            try:
                model(input_ids=ids, attention_mask="full", use_cache=False,
                      num_logits_to_keep=1)
            except _CapturedInput:
                pass
        if len(inputs) != samples:
            raise RuntimeError("Failed to capture every calibration sample")
    except BaseException:
        model.config.use_cache = use_cache
        model.train(training)
        raise
    finally:
        hook.remove()
    del tokens

    def forward_layer(layer, sample):
        tail, kwargs = arguments[sample]
        result = layer(inputs[sample].to(device), *_move(tail, device), **_move(kwargs, device))
        return result[0] if isinstance(result, (tuple, list)) else result

    try:
        for index in range(max(bits_by_layer) + 1):
            layer = layers[index]
            originals = {}
            packed = {}
            if independent and index in bits_by_layer:
                originals = {name: layer.get_submodule(name).weight.detach().cpu().clone()
                             for name in TARGETS}
            try:
                if index in bits_by_layer:
                    bits = bits_by_layer[index]
                    print(f"Calibrating Dream layer {index} W{bits}, samples={samples}, independent={independent}", flush=True)
                    for group in TARGET_GROUPS:
                        quantizers, hooks = {}, []
                        try:
                            for name in group:
                                linear = layer.get_submodule(name)
                                quantizer = GPTQ(linear)
                                quantizer.quantizer.configure(bits, perchannel=True, sym=True, mse=False)
                                quantizers[name] = quantizer

                                def observe(_linear, args, output, quantizer=quantizer):
                                    quantizer.add_batch(args[0].detach(), output.detach())

                                hooks.append(linear.register_forward_hook(observe))
                            for sample in range(samples):
                                forward_layer(layer, sample)
                            for handle in hooks:
                                handle.remove()
                            hooks.clear()
                            for name, quantizer in quantizers.items():
                                scales, zeros, groups = quantizer.fasterquant(
                                    blocksize=128, percdamp=0.01, group_size=GROUP_SIZE,
                                    actorder=False, static_groups=False)
                                linear = layer.get_submodule(name)
                                packed[name] = pack_linear(linear, bits, scales, zeros, groups)
                                linear.weight.copy_(reference_weight(packed[name], bits).to(device))
                                quantizer.free()
                                del scales, zeros, groups
                        finally:
                            for handle in hooks:
                                handle.remove()
                            for quantizer in quantizers.values():
                                quantizer.free()
                    save_layer(index, packed)
            finally:
                for name, weight in originals.items():
                    layer.get_submodule(name).weight.copy_(weight.to(device))
            if index < max(bits_by_layer):
                # One CPU input cache is overwritten only after each sample's forward.
                for sample in range(samples):
                    inputs[sample] = forward_layer(layer, sample).detach().cpu()
            del packed, originals
            torch.cuda.empty_cache()
    finally:
        model.config.use_cache = use_cache
        model.train(training)
