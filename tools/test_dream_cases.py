"""CPU tests for Dream prompt construction and strict harness replay."""
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import dream_cases as cases
from benchmark_sandwich import request_key as existing_request_key


class FakeTokenizer:
    def __init__(self):
        self.offset = 0

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        assert messages[0]["role"] == "user" and len(messages) == 1
        assert tokenize is False and add_generation_prompt is True
        return "<user>" + messages[0]["content"] + "</user><assistant>"

    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": ([0] if add_special_tokens else []) + [ord(c) + self.offset for c in text]}

    def decode(self, tokens, skip_special_tokens):
        assert skip_special_tokens
        return "".join(chr(t - self.offset) for t in tokens if t != 0)


class FakeLM:
    pass


def requests():
    return [SimpleNamespace(task_name=f"mmlu_subject_{subject}_generative", doc_id=doc,
                            idx=0, repeats=1,
                            args=(f"Five examples. Question {subject}/{doc}: Answer:", {"until": ["</s>", "\n"]}))
            for subject in range(57) for doc in range(80)]


class FakeEvaluator:
    def __init__(self, requests):
        self.requests = requests

    def simple_evaluate(self, model, **kwargs):
        assert kwargs == cases.EVAL_KWARGS
        responses = model.generate_until(self.requests)
        accuracy = sum(r == "A" for r in responses) / len(responses)
        return {"results": {"mmlu_generative": {"exact_match,get_response": accuracy}}}


def runtime(tokenizer, request_list):
    class AutoTokenizer:
        @staticmethod
        def from_pretrained(model, **kwargs):
            assert kwargs == {"use_fast": False, "trust_remote_code": True, "local_files_only": True}
            return tokenizer
    return FakeEvaluator(request_list), FakeLM, AutoTokenizer


def write_outputs(output, saved):
    with (output / "outputs.jsonl").open("w") as handle:
        for case in saved:
            for variant, answer in (("fp16", "A\nignored"), ("humming", "B</s>ignored")):
                print(json.dumps({"case_id": case["case_id"], "task": case["task"],
                                  "doc_id": case["doc_id"], "variant": variant,
                                  "response": answer}), file=handle)


class DreamCasesTests(unittest.TestCase):
    def test_request_identity_and_fresh_chat_tokens(self):
        request = requests()[40]
        tokenizer = FakeTokenizer()
        case = cases.case_from_request(request, tokenizer)
        self.assertEqual(case["case_id"], existing_request_key(request))
        self.assertTrue(case["latency_sample"])
        self.assertEqual(case["raw_prompt"], request.args[0])
        self.assertEqual(case["input_ids"], tokenizer(case["prompt"], add_special_tokens=False)["input_ids"])
        self.assertNotIn(0, case["input_ids"])
        self.assertNotEqual(case["input_ids"], tokenizer(case["raw_prompt"])["input_ids"])
        request.repeats = 2
        with self.assertRaises(ValueError):
            cases.case_from_request(request, tokenizer)

    def test_full_prepare_and_both_accuracy_files(self):
        tokenizer = FakeTokenizer()
        with tempfile.TemporaryDirectory() as tmp, patch.object(cases, "_runtime", return_value=runtime(tokenizer, requests())):
            out = Path(tmp)
            saved = cases.prepare("local-dream", out)
            self.assertEqual(len(saved), 4560)
            self.assertEqual(sum(c["latency_sample"] for c in saved), 57)
            self.assertEqual(cases.prepare("local-dream", out), saved)
            write_outputs(out, saved)
            self.assertEqual(cases.score(out), {"fp16": 1.0, "humming": 0.0})
            self.assertTrue((out / "accuracy_fp16.json").is_file())
            self.assertTrue((out / "accuracy_humming.json").is_file())

    def test_changed_tokenizer_or_request_rejected_without_overwrite(self):
        tokenizer, request_list = FakeTokenizer(), requests()
        with tempfile.TemporaryDirectory() as tmp, patch.object(cases, "_runtime", return_value=runtime(tokenizer, request_list)):
            out = Path(tmp)
            saved = cases.prepare("local-dream", out)
            original = (out / "prompts.jsonl").read_bytes()
            write_outputs(out, saved)
            tokenizer.offset = 1
            with self.assertRaises(ValueError):
                cases.prepare("local-dream", out)
            with self.assertRaises(ValueError):
                cases.score(out)
            self.assertEqual((out / "prompts.jsonl").read_bytes(), original)
            self.assertFalse((out / "accuracy_fp16.json").exists())
            tokenizer.offset = 0
            request_list[0].args = ("Changed question", {"until": ["\n"]})
            with self.assertRaises(ValueError):
                cases.score(out)

    def test_missing_duplicate_and_mislabeled_outputs_rejected(self):
        case = cases.case_from_request(requests()[0], FakeTokenizer())
        good = [{"case_id": case["case_id"], "task": case["task"], "doc_id": 0,
                 "variant": v, "response": "A"} for v in cases.VARIANTS]
        cases.validate_outputs([case], good)
        for invalid in (good[:1], good + good[:1],
                        [dict(good[0], variant="other"), good[1]],
                        [dict(good[0], doc_id=1), good[1]],
                        [dict(good[0], response=None), good[1]]):
            with self.assertRaises(ValueError):
                cases.validate_outputs([case], invalid)

    def test_task_doc_subset_and_latency_selection_checked(self):
        saved = [cases.case_from_request(r, FakeTokenizer()) for r in requests()]
        cases.validate_cases(saved)
        for invalid in (saved[:-1], saved + saved[:1],
                        [dict(saved[0], doc_id=1)] + saved[1:],
                        [dict(saved[0], latency_sample=True)] + saved[1:]):
            with self.assertRaises(ValueError):
                cases.validate_cases(invalid)

    def test_changed_prompts_fail_before_runtime_imports(self):
        tokenizer = FakeTokenizer()
        with tempfile.TemporaryDirectory() as tmp, patch.object(cases, "_runtime", return_value=runtime(tokenizer, requests())):
            out = Path(tmp)
            cases.prepare("local-dream", out)
            with (out / "prompts.jsonl").open("a") as handle:
                handle.write("\n")
            with patch.object(cases, "_runtime", side_effect=AssertionError("Must not import runtime")):
                with self.assertRaises(ValueError):
                    cases.score(out)


if __name__ == "__main__":
    unittest.main()
