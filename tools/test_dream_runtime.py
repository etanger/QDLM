"""Offline checks: native Dream snapshots, packed weight scope and timed pairing."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import dream_runtime as rt
import run_dream as run
from bench_flute_shape_ab import make_source


class FakeDream:
    device = "cpu"

    def diffusion_generate(self, ids, **kwargs):
        hook = kwargs["generation_logits_hook_func"]
        x = torch.cat([ids, torch.full((1, 64), rt.MASK)], dim=1)
        logits = torch.ones(1, x.size(1), 5)
        for i in range(kwargs["steps"]):
            hook(i, x, logits)
            if i >= 64:
                x[0, ids.size(1) + i - 64] = 1
        return x


class RunnerChecks(unittest.TestCase):
    def test_captures_before_update_and_does_not_alias_native_buffer(self):
        cases = [dict(case_id="a", task="test", input_ids=[8, 9, 10])]
        states = rt.capture_states(FakeDream(), cases)
        counts = [(s["input_ids"] == rt.MASK).sum().item() for s in states]
        self.assertEqual(counts, [64, 32, 8])
        self.assertTrue(all(s["input_ids"][0, :3].tolist() == [8, 9, 10] for s in states))

    def test_cache_rejects_mismatched_bits_and_wrong_block(self):
        dims = {"mlp.up_proj": (128, 64)}
        source = make_source(torch, 3, 128, 64)
        weights = {k: getattr(source, k) for k in ("qweight", "qzeros", "g_idx", "scales")}
        with tempfile.TemporaryDirectory() as tmp, patch.object(rt, "DIMS", dims):
            file = Path(tmp) / "block_01.pt"
            payload = dict(index=1, bits=3, packed={"mlp.up_proj": weights})
            torch.save(payload, file)
            self.assertEqual(rt.read_block(Path(tmp), 1, 3)["mlp.up_proj"].bits, 3)
            with self.assertRaises(ValueError):
                rt.read_block(Path(tmp), 1, 2)
            torch.save(dict(payload, index=2), file)
            with self.assertRaises(ValueError):
                rt.read_block(Path(tmp), 1, 3)
            torch.save(dict(payload, bits=2), file)
            with self.assertRaises(ValueError):
                rt.read_block(Path(tmp), 1, 2)

    def test_medians_and_per_gpu_pairing(self):
        cases = [dict(case_id=str(i), task="test", doc_id=i) for i in range(3)]
        rows = [dict(**case, physical_gpu=2 + case["doc_id"] % 2, variant=v,
                     repeat=r, generation_seconds=t, request_seconds=t+1,
                     tokens=[1] * 64, response="B")
                for case in cases for v, times in (("fp16", (3, 4, 100)), ("humming", (2, 2, 2)))
                for r, t in enumerate(times)]
        report = run.validate_and_reduce(cases, rows, "smoke", 3)
        combined = report["latency"]["combined"]
        self.assertEqual(combined["generation_seconds"]["speedup"], 2)
        self.assertAlmostEqual(combined["request_seconds"]["speedup"], 5/3)
        for invalid in (rows[:-1], rows + rows[:1], [dict(rows[0], physical_gpu=3)] + rows[1:],
                        [dict(rows[0], generation_seconds=float("nan"))] + rows[1:]):
            with self.assertRaises(ValueError):
                run.validate_and_reduce(cases, invalid, "smoke", 3)


if __name__ == "__main__":
    unittest.main()
