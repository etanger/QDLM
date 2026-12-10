"""CPU integrity checks for avg2 allocation, paired timing and packed state."""
from collections import Counter
import math
from pathlib import Path
import tempfile
import unittest

import bench_humming_avg2 as bench

CONFIG12 = bench.ROOT / "configs/qdlm_sandwich_w123_avg2_middle12.json"
CONFIG8 = bench.ROOT / "configs/qdlm_sandwich_w123_avg2_middle8.json"
BITS12 = (1,) * 6 + (2,) * 4 + (3,) * 12 + (2,) * 4 + (1,) * 6
BITS8 = (1,) * 4 + (2,) * 8 + (3,) * 8 + (2,) * 8 + (1,) * 4


def specs(bits=BITS12):
    return [{"name": f"model.transformer.blocks.{layer}.{name}",
             "bits": bit, "infeatures": k, "outfeatures": n,
             "group_size": 128, "has_bias": False}
            for layer, bit in enumerate(bits)
            for name, (k, n) in bench.MODULES.items()]


def cases():
    return [{"case_id": f"{task:02d}-{doc:02d}", "task": f"subject{task:02d}",
             "doc_id": doc, "prompt": f"Question {task}/{doc}",
             "input_ids": [1] * (task + 1), "until": ["\n"], "latency_sample": doc == 40}
            for task in range(57) for doc in range(80)]


def rows(selected, repeats=1):
    return [{"case_id": case["case_id"], "task": case["task"], "doc_id": case["doc_id"],
             "physical_gpu": gpu, "variant": variant, "repeat": repeat,
             "prompt_tokens": len(case["input_ids"]), "generated_slots": 64,
             "tokens": [42] * 64, "generation_seconds": 2.0 if variant == "fp16" else 1.0,
             "request_seconds": 4.0 if variant == "fp16" else 2.0}
            for gpu, shard in bench.split_cases(selected).items() for case in shard
            for variant in bench.VARIANTS for repeat in range(repeats)]


class Avg2IntegrityTests(unittest.TestCase):
    def test_exact_configuration_and_module_coverage(self):
        self.assertEqual(bench.validate_config(CONFIG12), BITS12)
        bench.check_specs(specs())
        self.assertEqual(sum(BITS12), 64)
        with self.assertRaises(ValueError):
            bench.validate_config(bench.ROOT / "configs/qdlm_sandwich_w13_avg2.json")
        for edit in (lambda s: s[0].update(name="model.transformer.blocks.0.att_proj"),
                     lambda s: s[0].update(infeatures=2048),
                     lambda s: s[0].update(group_size=64),
                     lambda s: s[0].update(bits=3),
                     lambda s: s[0].update(name=s[1]["name"])):
            value = specs()
            edit(value)
            with self.assertRaises(ValueError):
                bench.check_specs(value)
        # Preserve bit counts while moving W3 protection to the wrong layer.
        value = specs()
        value[0]["bits"], value[40]["bits"] = value[40]["bits"], value[0]["bits"]
        with self.assertRaises(ValueError):
            bench.check_specs(value)

    def test_middle8_exact_plan_histogram_and_opposite_allocation_rejection(self):
        self.assertEqual(bench.validate_config(CONFIG8), BITS8)
        # The earlier generic w123 config describes the same middle8 plan.
        self.assertEqual(bench.validate_config(
            bench.ROOT / "configs/qdlm_sandwich_w123_avg2.json"), BITS8)
        self.assertEqual(Counter(s["bits"] for s in specs(BITS8)), {1: 32, 2: 64, 3: 32})
        self.assertEqual(Counter(s["bits"] for s in specs(BITS12)), {1: 48, 2: 32, 3: 48})
        for bits in (BITS8, BITS12):
            bench.check_specs(specs(bits), bits=bits)
            self.assertEqual(sum(bits), 64)
        for actual, expected in ((BITS8, BITS12), (BITS12, BITS8)):
            with self.assertRaises(ValueError):
                bench.check_specs(specs(actual), bits=expected)
        value = specs(BITS8)
        # Keep the W1/W2/W3 histogram while moving one protected linear.
        value[0]["bits"], value[48]["bits"] = value[48]["bits"], value[0]["bits"]
        with self.assertRaises(ValueError):
            bench.check_specs(value, bits=BITS8)

    def test_full_selection_is_4560_and_smoke_is_stable(self):
        original = cases()
        self.assertEqual(bench.selected_cases(original, "full"), original)
        smoke = bench.selected_cases(original, "smoke")
        self.assertEqual(len(smoke), 3)
        self.assertEqual(smoke, bench.selected_cases(original[::-1], "smoke"))
        self.assertEqual([len(v) for v in bench.split_cases(original).values()], [2280, 2280])
        for invalid in (original[:-1], original + original[:1]):
            with self.assertRaises(ValueError):
                bench.selected_cases(invalid, "full")
        for c in original:
            c["latency_sample"] = False
        with self.assertRaises(ValueError):
            bench.selected_cases(original, "smoke")

    def test_complete_full_pairing_and_aggregation(self):
        selected = cases()
        result = bench.summarize(selected, rows(selected), 1, "full")
        self.assertEqual(result["paired_prompts"], 4560)
        self.assertEqual(result["timing_rows"], 9120)
        for metric in ("generation_seconds", "request_seconds"):
            self.assertEqual(result["latency"]["combined"][metric]["speedup"], 2.0)
        self.assertEqual(set(result["latency"]["by_device"]), {"physical_gpu_2", "physical_gpu_3"})

    def test_summary_uses_requested_allocation_without_changing_default(self):
        selected = bench.selected_cases(cases(), "smoke")
        measurements = rows(selected)
        for bits in (BITS8, BITS12):
            result = bench.summarize(selected, measurements, 1, "smoke", bits=bits)
            self.assertEqual(result["layer_bits"], list(bits))
            self.assertEqual(result["allocation"], "middle8" if bits == BITS8 else "middle12")
            self.assertEqual(result["selected_weight_average_bits"], 2.0)
            self.assertEqual(result["latency"]["combined"]["request_seconds"]["speedup"], 2.0)
        default = bench.summarize(selected, measurements, 1, "smoke")
        self.assertEqual(default["layer_bits"], list(BITS12))

    def test_median_timing_and_invalid_payload_rejection(self):
        selected = bench.selected_cases(cases(), "smoke")
        measurements = rows(selected, repeats=3)
        for row in measurements:
            if row["repeat"] == 2:
                row["generation_seconds"] = 500.0
                row["request_seconds"] = 1000.0
        result = bench.summarize(selected, measurements, 3, "smoke")
        self.assertEqual(result["latency"]["combined"]["request_seconds"]["speedup"], 2.0)
        edits = ({"physical_gpu": 0}, {"variant": "sandwich_w23"}, {"repeat": 9},
                 {"tokens": [1] * 63}, {"tokens": [True] * 64}, {"tokens": [-1] * 64},
                 {"request_seconds": math.nan}, {"request_seconds": math.inf},
                 {"request_seconds": 0.0}, {"request_seconds": 0.001},
                 {"prompt_tokens": 0}, {"generated_slots": 128}, {"doc_id": -1})
        for update in edits:
            changed = [dict(measurements[0], **update)] + measurements[1:]
            with self.assertRaises(ValueError, msg=str(update)):
                bench.summarize(selected, changed, 3, "smoke")
        for changed in (measurements[:-1], measurements + measurements[:1]):
            with self.assertRaises(ValueError):
                bench.summarize(selected, changed, 3, "smoke")
        with self.assertRaises(ValueError):
            bench.summarize(selected, measurements, 3, "full")

    def test_w1_state_has_no_qzeros_and_rejects_extra_weights(self):
        for bits in (1, 2, 3):
            spec = dict(specs()[0], bits=bits)
            keys = ("qweight", "scales", "g_idx") if bits == 1 else ("qweight", "qzeros", "scales", "g_idx")
            state = {spec["name"] + "." + k: object() for k in keys}
            attrs = bench.source_attrs(spec, state)
            self.assertIsNone(attrs["bias"])
            self.assertEqual("qzeros" in attrs, bits != 1)
            state[spec["name"] + ".weight"] = object()
            with self.assertRaises(ValueError):
                bench.source_attrs(spec, state)
            del state[spec["name"] + ".weight"]
            del state[spec["name"] + ".scales"]
            with self.assertRaises(KeyError):
                bench.source_attrs(spec, state)

    def test_cache_namespace_and_identity_preserve_old_helpers(self):
        old_config = bench.sample.CONFIG
        old_function = bench.sample.cache_identity
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp)
            (model / "config.json").write_text("{}")
            first = bench.identity(model, CONFIG12)
            second = bench.identity(model, CONFIG12)
            self.assertEqual(first, second)
            self.assertIn("gptq_avg2_middle12", str(bench.cache_path(first)))
            middle8 = bench.identity(model, CONFIG8)
            self.assertEqual(first["layer_bits"], list(BITS12))
            self.assertEqual(middle8["layer_bits"], list(BITS8))
            self.assertIn("gptq_avg2_middle8", str(bench.cache_path(middle8)))
            self.assertNotEqual(first, middle8)
            self.assertNotEqual(bench.cache_path(first), bench.cache_path(middle8))
            with self.assertRaises(ValueError):
                bench.cache_path(dict(middle8, allocation="middle12"))
            (model / "model.py").write_text("value = 1\n")
            changed = bench.identity(model, CONFIG12)
            self.assertNotEqual(bench.cache_path(first), bench.cache_path(changed))
            self.assertIn("tools/qdlm_humming_avg2_backend.py", first["source_sha256"])
        self.assertIs(bench.sample.cache_identity, old_function)
        self.assertEqual(bench.sample.CONFIG, old_config)


if __name__ == "__main__":
    unittest.main()
