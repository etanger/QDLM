"""CPU checks of extension-free Dream GPTQ packing and reconstruction."""

import unittest

import torch

from dream_gptq import load_gptq, pack_codes_axis0, pack_linear, reference_weight
from qdlm_flute_backend import unpack_gptq_axis0


class DreamPackingTests(unittest.TestCase):
    def test_crossing_bitfields_roundtrip(self):
        for bits in (2, 3):
            codes = (torch.arange(128 * 64).reshape(128, 64) * 5 + 3) % (1 << bits)
            packed = pack_codes_axis0(codes, bits)
            self.assertTrue(torch.equal(unpack_gptq_axis0(packed, bits, 128).long(), codes))
            for column in (0, 17, 63):
                for block in range(4):
                    stream = sum((int(packed[block * bits + j, column]) & 0xFFFFFFFF) << (32 * j)
                                 for j in range(bits))
                    actual = [(stream >> (bits * j)) & ((1 << bits) - 1) for j in range(32)]
                    self.assertEqual(actual, codes[block * 32:(block + 1) * 32, column].tolist())

    def test_dream_down_projection_dimension_and_group_scales(self):
        for bits in (2, 3):
            k, n = 18944, 32
            groups = torch.arange(k, dtype=torch.int32) // 128
            scale = torch.linspace(0.001, 0.02, n * (k // 128)).reshape(n, -1).half()
            zero = torch.full_like(scale, 2**(bits - 1))
            codes = (torch.arange(n * k).reshape(n, k) * 3 + 1) % (1 << bits)
            expected = (codes.half() - 2**(bits - 1)) * scale[:, groups.long()]
            linear = torch.nn.Linear(k, n, bias=False, dtype=torch.float16)
            with torch.no_grad():
                linear.weight.copy_(expected)
            packed = pack_linear(linear, bits, scale.float(), zero.float(), groups)
            self.assertEqual(set(packed), {"qweight", "scales", "qzeros", "g_idx"})
            self.assertTrue(all(t.device.type == "cpu" for t in packed.values()))
            self.assertTrue(torch.equal(reference_weight(packed, bits), expected))
            self.assertEqual(packed["qweight"].numel() * 32, k * n * bits)

    def test_vendored_gptq_cpu_output_can_be_packed(self):
        GPTQ = load_gptq()
        for bits in (2, 3):
            torch.manual_seed(42)
            linear = torch.nn.Linear(128, 32, bias=False, dtype=torch.float16)
            quantizer = GPTQ(linear)
            quantizer.quantizer.configure(bits, perchannel=True, sym=True, mse=False)
            x = torch.randn(1, 256, 128, dtype=torch.float16)
            with torch.no_grad():
                quantizer.add_batch(x, linear(x))
                scales, zeros, groups = quantizer.fasterquant(group_size=128, actorder=False)
            packed = pack_linear(linear, bits, scales, zeros, groups)
            decoded = reference_weight(packed, bits)
            # Stored scales are FP16; compare against the same affine reconstruction.
            codes = unpack_gptq_axis0(packed["qweight"], bits, 128).T.half()
            expected = (codes - 2**(bits - 1)) * packed["scales"].T
            self.assertTrue(torch.equal(decoded, expected))
            self.assertLess((decoded.float() - linear.weight.float()).abs().max().item(), 0.001)
            quantizer.free()

    def test_reject_bad_codes_or_group_order(self):
        with self.assertRaises(ValueError):
            pack_codes_axis0(torch.full((32, 32), 8), 3)
        linear = torch.nn.Linear(128, 32, bias=False, dtype=torch.float16)
        groups = torch.zeros(128, dtype=torch.int32)
        groups[0] = 1
        with self.assertRaisesRegex(ValueError, "contiguous"):
            pack_linear(linear, 2, torch.ones(32, 1), torch.full((32, 1), 2), groups)


if __name__ == "__main__":
    unittest.main()
