"""CPU checks of the exact binary-to-Humming representation."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

from qdlm_humming_avg2_backend import binary_humming_tensors, binary_reference_weight

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is required for binary packing checks")
class BinaryConversionChecks(unittest.TestCase):
    def make_source(self, k=256, n=64, bias=True):
        path = Path(__file__).resolve().parents[1] / "AutoGPTQ/auto_gptq/nn_modules/qlinear/qlinear_binary.py"
        spec = importlib.util.spec_from_file_location("binary_reference_for_test", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        linear = torch.nn.Linear(k, n, bias=bias, dtype=torch.float16)
        rng = torch.Generator().manual_seed(731)
        signs = torch.randint(0, 2, (n, k), generator=rng).half() * 2 - 1
        alpha = torch.linspace(0.001, 0.125, n * (k // 128), dtype=torch.float16).reshape(n, k // 128)
        with torch.no_grad():
            linear.weight.copy_(signs * alpha.repeat_interleave(128, dim=1))
            if bias:
                linear.bias.copy_(torch.linspace(-0.25, 0.25, n, dtype=torch.float16))
        source = module.QuantLinear(1, 128, k, n, bias)
        source.pack(linear, alpha * 2, torch.full_like(alpha, 0.5))
        return source

    def native_dequant(self, tensors, k):
        packed = tensors["weight"]
        n = packed.shape[0]
        decoded = torch.empty(n, k, dtype=torch.float16)
        # Independent scalar decoder checks the signed int32 high bit as well.
        for row in range(n):
            for col in range(k):
                word = int(packed[row, col // 32]) & 0xFFFFFFFF
                decoded[row, col] = (word >> (col % 32)) & 1
        zero = tensors["zero_point"].repeat_interleave(128, dim=1)
        scale = tensors["weight_scale"].repeat_interleave(128, dim=1)
        return (decoded - zero) * scale

    def test_actual_binary_pack_maps_exactly_to_native_uint1(self):
        source = self.make_source()
        config, tensors = binary_humming_tensors(torch, source)
        self.assertEqual(config["b_dtype"], "uint1")
        self.assertTrue(config["is_fp_zero_point"])
        self.assertEqual(tensors["weight"].numel() * 32, source.infeatures * source.outfeatures)
        self.assertTrue(torch.equal(tensors["weight"].T, source.qweight))
        native = self.native_dequant(tensors, source.infeatures)
        self.assertTrue(torch.equal(native.T, source.dequantize_weight()))
        self.assertTrue(torch.equal(binary_reference_weight(torch, source), source.dequantize_weight()))
        x = torch.linspace(-1, 1, 3 * source.infeatures, dtype=torch.float16).reshape(3, -1)
        expected = source(x)
        actual = x @ native.T + tensors["bias"]
        self.assertTrue(torch.equal(actual, expected))

    def test_bit_boundaries_and_all_signs_are_preserved(self):
        source = self.make_source(bias=False)
        source.qweight[0, :4] = torch.tensor([0, -1, -(2**31), 1], dtype=torch.int32)
        _, tensors = binary_humming_tensors(torch, source)
        actual = self.native_dequant(tensors, source.infeatures).T
        self.assertTrue(torch.equal(actual, source.dequantize_weight()))
        self.assertNotIn("bias", tensors)
        self.assertTrue(bool((actual[:32, 0] < 0).all()))
        self.assertTrue(bool((actual[:32, 1] > 0).all()))
        self.assertGreater(actual[31, 2].item(), 0)
        self.assertLess(actual[30, 2].item(), 0)
        self.assertGreater(actual[0, 3].item(), 0)
        self.assertLess(actual[1, 3].item(), 0)

    def test_cpu_cache_namespace_uses_same_representation(self):
        source = self.make_source()
        restored = SimpleNamespace(bits=1, infeatures=source.infeatures,
                                   outfeatures=source.outfeatures, group_size=128,
                                   **{k: v.clone() for k, v in source.state_dict().items()})
        first = binary_humming_tensors(torch, source)[1]
        second = binary_humming_tensors(torch, restored)[1]
        self.assertEqual(first.keys(), second.keys())
        for key in first:
            self.assertTrue(torch.equal(first[key], second[key]))

    def test_reject_noncontiguous_groups_and_wrong_dtype(self):
        source = self.make_source()
        source.g_idx[0] = 1
        with self.assertRaisesRegex(ValueError, "noncontiguous"):
            binary_humming_tensors(torch, source)
        source.g_idx[0] = 0
        source.qweight = source.qweight.long()
        with self.assertRaisesRegex(ValueError, "int32"):
            binary_humming_tensors(torch, source)

    def test_reject_invalid_or_overflowing_scale(self):
        for value in (0.0, -1.0, float("nan"), float("inf"), 40000.0):
            with self.subTest(value=value):
                source = self.make_source()
                source.scales[0, 0] = value
                with self.assertRaises(ValueError):
                    binary_humming_tensors(torch, source)

    def test_smallest_fp16_alpha_is_preserved(self):
        source = self.make_source()
        source.scales[0, 0] = 2**-24
        _, tensors = binary_humming_tensors(torch, source)
        self.assertTrue(torch.equal(self.native_dequant(tensors, source.infeatures).T,
                                    source.dequantize_weight()))


if __name__ == "__main__":
    unittest.main()
