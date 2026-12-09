"""Preserve existing packed W1/W2/W3 weights when converting to Humming.

W1 uses the native uint1 schema with a floating zero point: (q - 0.5) *
(2 * alpha) is exactly the binary reference's {-alpha, +alpha}. Conversion
and dense reference checks happen before inference; forward only calls Humming.
"""

import json
import math
from pathlib import Path

HUMMING_REV = "3f2fa2238cb87fe1ac77aa9d51d3929d143e3c61"
RELATIVE_L2_LIMIT = 0.003
RELATIVE_MAX_LIMIT = 0.02


def binary_humming_tensors(torch, source):
    """Return native Humming tensors without changing any binary sign code."""
    k, n, group = source.infeatures, source.outfeatures, source.group_size
    if source.bits != 1 or group != 128 or k % group or n % 32:
        raise ValueError("Expected W1, group_size=128 and aligned matrix dimensions")
    if source.qweight.dtype != torch.int32 or tuple(source.qweight.shape) != (k // 32, n):
        raise ValueError("Expected binary packed int32 weights with shape [K/32, N]")
    if source.scales.dtype != torch.float16 or tuple(source.scales.shape) != (k // group, n):
        raise ValueError("Expected binary FP16 alpha with shape [K/group_size, N]")
    expected_groups = torch.arange(k, device=source.g_idx.device) // group
    if source.g_idx.dtype != torch.int32 or not torch.equal(source.g_idx.long(), expected_groups):
        raise ValueError("Activation ordering or noncontiguous binary groups are unsupported")
    if not bool(torch.isfinite(source.scales).all()) or not bool((source.scales > 0).all()):
        raise ValueError("Binary alpha must be finite and positive")
    scale = (source.scales.T * 2).contiguous()
    if not bool(torch.isfinite(scale).all()) or not torch.equal(scale / 2, source.scales.T):
        raise ValueError("Doubling binary alpha is not exactly representable in FP16")
    tensors = dict(weight=source.qweight.T.contiguous(), weight_scale=scale,
                   zero_point=torch.full_like(scale, 0.5))
    if source.bias is not None:
        if source.bias.dtype != torch.float16 or tuple(source.bias.shape) != (n,):
            raise ValueError("Expected an FP16 bias with shape [N]")
        if not bool(torch.isfinite(source.bias).all()):
            raise ValueError("Binary bias must be finite")
        tensors["bias"] = source.bias
    config = dict(quant_method="humming", b_dtype="uint1", group_size=group,
                  has_zero_point=True, is_fp_zero_point=True)
    return config, tensors


def binary_reference_weight(torch, source):
    """Decode [K, N] only for conversion validation, never in forward."""
    shifts = torch.arange(32, device=source.qweight.device, dtype=torch.int32)
    codes = ((source.qweight[:, None, :] >> shifts[None, :, None]) & 1)
    codes = codes.reshape(source.infeatures, source.outfeatures)
    return (codes.to(source.scales.dtype) * 2 - 1) * source.scales[source.g_idx.long()]


def convert_linear(torch, source, name, validation_rows=(1, 32)):
    """Convert one cached linear and fail closed on unsupported kernels."""
    from humming.layer import HummingLayer

    k, n, bits, group = source.infeatures, source.outfeatures, source.bits, source.group_size
    if group != 128 or bits not in (1, 2, 3):
        raise ValueError("Expected existing W1/W2/W3 weights with group_size=128")
    rows = tuple(validation_rows)
    if not rows or any(not isinstance(m, int) or m <= 0 for m in rows):
        raise ValueError("Numerical validation must include positive input row counts")
    if bits == 1:
        config, raw = binary_humming_tensors(torch, source)
        weight = binary_reference_weight(torch, source).T.contiguous().cuda()
        conversion = "Same sign bits; uint1 with FP16 zero=0.5 and scale=2*alpha"
    else:
        from qdlm_flute_backend import reference_weight
        weight = reference_weight(source).T.contiguous().cuda()
        config = dict(quant_method="gptq", bits=bits, group_size=group,
                      desc_act=False, sym=True)
        raw = {key: getattr(source, key) for key in ("qweight", "qzeros", "scales", "g_idx")}
        if source.bias is not None:
            raw["bias"] = source.bias
        conversion = "Same symmetric GPTQ codes, zero points and group scales"
    raw = {key: value.cuda() for key, value in raw.items()}
    layer = HummingLayer(shape_n=n, shape_k=k, weight_config=config,
                         has_bias=source.bias is not None, torch_dtype=torch.float16).cuda()
    missing, unexpected = layer.load_state_dict(raw, strict=False)
    if set(missing) != {"locks"} or unexpected:
        raise ValueError(f"Humming state mismatch for {name}: {missing}, {unexpected}")
    layer.transform()
    layer.eval()
    if layer.humming_config.b_dtype.num_bits != bits:
        raise RuntimeError(f"Humming changed the stored bit width for {name}")
    packed_bytes = layer.weight.numel() * layer.weight.element_size()
    if packed_bytes != k * n * bits // 8:
        raise RuntimeError(f"Unexpected packed weight size for {name}: {packed_bytes}")
    if bits == 1 and not (layer.humming_config.has_zero_point
                          and layer.humming_config.is_fp_zero_point):
        raise RuntimeError("Binary Humming requires the exact floating-zero-point representation")
    checks = []
    with torch.inference_mode():
        for m in rows:
            x = torch.randn(m, k, device="cuda", dtype=torch.float16,
                            generator=torch.Generator(device="cuda").manual_seed(123 + m))
            expected = torch.nn.functional.linear(x, weight, raw.get("bias")).float()
            actual = layer(x).float()
            delta = actual - expected
            rel = (delta.norm() / expected.norm().clamp_min(1e-12)).item()
            maximum = (delta.abs().max() / expected.abs().max().clamp_min(1e-12)).item()
            passed = math.isfinite(rel) and math.isfinite(maximum)
            passed = passed and rel <= RELATIVE_L2_LIMIT and maximum <= RELATIVE_MAX_LIMIT
            check = dict(m=m, relative_l2=rel, relative_max=maximum, passed=passed)
            checks.append(check)
            if not passed:
                raise RuntimeError(f"Humming numerical validation failed for {name}: {check}")

    class Linear(torch.nn.Module):
        QUANT_TYPE = "humming"

        def __init__(self, inner):
            super().__init__()
            self.inner = inner
            self.bits, self.group_size = bits, group
            self.infeatures, self.outfeatures = k, n

        def forward(self, inputs):
            if inputs.dtype != torch.float16 or inputs.device != self.inner.weight.device:
                raise RuntimeError("Humming expects FP16 activations on the weight device")
            if inputs.shape[-1] != self.infeatures:
                raise ValueError("Unexpected input dimension")
            output = self.inner(inputs.reshape(-1, self.infeatures).contiguous())
            return output.reshape(*inputs.shape[:-1], self.outfeatures)

    record = dict(name=name, bits=bits, backend="humming", humming_revision=HUMMING_REV,
                  activation_dtype="float16", conversion=conversion, requantized=False,
                  packed_weight_bytes=packed_bytes,
                  packed_weight_bits_per_parameter=8 * packed_bytes / (k * n),
                  native_weight_dtype=str(layer.humming_config.b_dtype),
                  weight_scale_bytes=layer.weight_scale.numel() * layer.weight_scale.element_size(),
                  zero_point_bytes=(layer.zero_point.numel() * layer.zero_point.element_size()
                                    if getattr(layer, "zero_point", None) is not None else 0),
                  parameter_bytes=sum(p.numel() * p.element_size() for p in layer.parameters()),
                  lock_buffer_bytes=layer.locks.numel() * layer.locks.element_size(),
                  dense_weight_retained=False, checks=checks,
                  relative_l2=max(c["relative_l2"] for c in checks),
                  relative_max=max(c["relative_max"] for c in checks),
                  kernel_config=str(layer.humming_config))
    return Linear(layer), record


def preflight(torch, output):
    """Compile and verify all bit widths before expensive model calibration."""
    from bench_flute_shape_ab import make_source

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Preflight expects one authorized visible GPU")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    reports = []
    for bits in (1, 2, 3):
        print(f"Checking Humming W{bits}A16 at M=1,32,544; K=N=512.", flush=True)
        source = make_source(torch, bits, 512, 512)
        if bits == 1:
            del source.qzeros
            source.qweight[0, :4] = torch.tensor([0, -1, -(2**31), 1], dtype=torch.int32)
        source.bias = torch.linspace(-0.1, 0.1, 512, dtype=torch.float16)
        try:
            layer, report = convert_linear(torch, source, f"preflight_w{bits}", (1, 32, 544))
        except Exception as exc:
            raise RuntimeError(f"Humming W{bits} preflight failed before calibration. "
                               "No higher-bit or dense fallback was attempted.") from exc
        reports.append(report)
        del layer
    torch.cuda.synchronize()
    (output / "preflight.json").write_text(json.dumps(reports, indent=2) + "\n")
    print("Humming W1/W2/W3 preflight passed; no bit-width fallback was used.", flush=True)
    return reports
