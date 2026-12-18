"""Small CPU checks of the Dream-specific activation and perturbation probes."""

import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch
from torch import nn

import dream_probe as probe


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.Module()
        self.mlp = nn.Module()
        for name in probe.TARGETS:
            parent, key = name.split(".")
            setattr(getattr(self, parent), key, nn.Linear(128, 128, bias=False))

    def forward(self, x):
        h = x + self.self_attn.o_proj(x)
        return (h + self.mlp.down_proj(self.mlp.gate_proj(h) * self.mlp.up_proj(h)),)


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([Block(), Block()])
        self.embed = nn.Embedding(6, 128)

    def forward(self, ids, attention_mask, use_cache, return_dict):
        if attention_mask != "full" or use_cache or not return_dict:
            raise ValueError("Unexpected forward arguments")
        h = self.embed(ids)
        for block in self.layers:
            h = block(h)[0]
        return SimpleNamespace(last_hidden_state=h)


class DreamProbeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9)
        self.toy = nn.Module()
        self.toy.model = Decoder()
        self.toy.lm_head = nn.Linear(128, 10, bias=False)
        self.toy.config = SimpleNamespace(mask_token_id=5)
        self.toy.eval()
        self.state = dict(case_id="a", step=0, prompt_tokens=3,
                          input_ids=torch.tensor([[5, 2, 1, 5, 3, 5]]))

    def test_reference_rtn_matches_quantizer(self):
        path = Path(__file__).resolve().parents[1] / "AutoGPTQ/auto_gptq/quantization/quantizer.py"
        spec = importlib.util.spec_from_file_location("quantizer", path)
        quantizer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(quantizer)
        q = quantizer.Quantizer()
        q.configure(bits=2, perchannel=True, sym=True)
        w = torch.randn(4, 256)
        w[0, :128] = 0
        w[1, :128].abs_()
        q.find_params(w.view(-1, 128), weight=True)
        torch.testing.assert_close(probe._rtn(w), q.quantize(w.view(-1, 128)).view_as(w))

    def test_shift_and_empty_response(self):
        _, positions = probe._positions(self.state, "cpu", 5)
        self.assertEqual(positions.tolist(), [2, 4])
        self.state["input_ids"][0, 3:] = 0
        with self.assertRaises(ValueError):
            probe._positions(self.state, "cpu", 5)

    def test_energy_and_column_partition(self):
        energy = torch.ones(128)
        energy[47] = 127
        energy[39] = 2
        stats = probe._energy_stats(energy)
        self.assertEqual(stats["salient_channels"], [47, 39])
        self.assertAlmostEqual(stats["top1pct_share"], 129 / 255)
        w = torch.ones(4, 128)
        changed = w.clone()
        changed[:, [39, 47]] = 0
        errors = probe._relative_errors(probe._column_errors(w, changed), [39, 47])
        self.assertEqual(errors["salient"]["gptq_relative_l2"], 1.0)
        self.assertEqual(errors["other"]["gptq_relative_l2"], 0.0)

    def test_one_layer_changes_only_and_exception_restores(self):
        refs = dict(self.toy.named_parameters())
        calls = []

        def weights(idx):
            calls.append(idx)
            layer = self.toy.model.layers[idx]
            return {name: layer.get_submodule(name).weight.detach() * idx
                    for name in probe.TARGETS}

        with TemporaryDirectory() as tmp:
            states = [self.state, dict(self.state, step=1)]
            result = probe.probe(self.toy, states, [0, 1], weights, Path(tmp))
            self.assertEqual(calls, [0, 1])
            changed, identical = result["perturbation"]
            self.assertEqual(len(changed["downstream_relative_l2"]), 2)
            self.assertGreater(changed["masked_kl_fp_to_quant"], 0)
            self.assertGreater(changed["final_relative_l2"], 0)
            self.assertEqual(identical["masked_kl_fp_to_quant"], 0)
            self.assertEqual(identical["local_relative_l2"], 0)
            self.assertEqual(len(result["activation"]), 8)
            self.assertEqual(json.loads((Path(tmp) / "probe_summary.json").read_text()), result)
            lines = (Path(tmp) / "perturbations.jsonl").read_text().splitlines()
            self.assertEqual(len(lines), 4)
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            with probe._replace(self.toy.model.layers[0], weights(0)):
                raise RuntimeError("interrupted")
        for key, param in self.toy.named_parameters():
            self.assertIs(param, refs[key])
        for module in self.toy.modules():
            self.assertFalse(module._forward_pre_hooks)
            self.assertFalse(module._forward_hooks)


if __name__ == "__main__":
    unittest.main()
