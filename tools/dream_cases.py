"""CPU preparation and replay scoring of the matched Dream MMLU subset.

Use the existing harness's task/doc selection, then apply Dream's chat template
and tokenizer. LLaDA token IDs are never reused. No model weights are loaded.
"""
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
EVAL_KWARGS = dict(tasks=["mmlu_generative"], num_fewshot=5, limit=80,
                   random_seed=0, numpy_random_seed=1234, torch_random_seed=1234,
                   fewshot_random_seed=1234, log_samples=False,
                   confirm_run_unsafe_code=True)
VARIANTS = ("fp16", "humming")
META_FILE = "dream_cases_metadata.json"


def _runtime():
    harness = ROOT / "lm-evaluation-harness"
    sys.path.insert(0, str(harness))
    import lm_eval
    from lm_eval import evaluator
    from lm_eval.api.model import LM
    from transformers import AutoTokenizer
    if not Path(lm_eval.__file__).resolve().is_relative_to(harness.resolve()):
        raise RuntimeError("The local QDLM evaluation harness is required")
    return evaluator, LM, AutoTokenizer


def _read_jsonl(path):
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, default=str) + "\n")
    os.replace(temporary, path)


def request_key(request):
    # Identical to benchmark_sandwich.request_key, before chat formatting.
    return hashlib.sha256(json.dumps(
        [request.task_name, request.doc_id, request.idx, request.args],
        sort_keys=True).encode()).hexdigest()


def case_from_request(request, tokenizer):
    if request.repeats != 1:
        raise ValueError("Task repeats must equal one")
    raw_prompt, generation = request.args
    if not isinstance(raw_prompt, str) or not raw_prompt:
        raise ValueError("Expected a nonempty harness prompt")
    until = generation.get("until", [])
    until = [until] if isinstance(until, str) else until
    if not isinstance(until, list) or any(not isinstance(s, str) for s in until):
        raise ValueError("Malformed stop sequences")
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": raw_prompt}],
        tokenize=False, add_generation_prompt=True)
    input_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    if not isinstance(prompt, str) or not prompt or not input_ids:
        raise ValueError("Dream chat template produced an empty prompt")
    if any(type(t) is not int or t < 0 for t in input_ids):
        raise ValueError("Invalid Dream input token IDs")
    return {"case_id": request_key(request), "task": request.task_name,
            "doc_id": request.doc_id, "raw_prompt": raw_prompt, "prompt": prompt,
            "input_ids": input_ids, "until": until, "latency_sample": request.doc_id == 40}


def validate_cases(cases):
    counts = Counter(c["task"] for c in cases)
    if len(cases) != 4560 or len(counts) != 57 or set(counts.values()) != {80}:
        raise ValueError("Expected exactly 57 subjects x 80 MMLU requests")
    if len({c["case_id"] for c in cases}) != 4560:
        raise ValueError("Duplicate case IDs")
    for task in counts:
        task_cases = [c for c in cases if c["task"] == task]
        if {c["doc_id"] for c in task_cases} != set(range(80)):
            raise ValueError("Document selection differs from the first 80 per subject")
        if sum(c["latency_sample"] is True for c in task_cases) != 1:
            raise ValueError("Expected one latency sample per subject")
    for case in cases:
        if (not isinstance(case["prompt"], str) or not case["prompt"]
                or not isinstance(case["raw_prompt"], str) or not case["raw_prompt"]
                or not isinstance(case["input_ids"], list) or not case["input_ids"]
                or any(type(t) is not int or t < 0 for t in case["input_ids"])
                or not isinstance(case["until"], list)
                or any(not isinstance(s, str) for s in case["until"])
                or case["latency_sample"] is not (case["doc_id"] == 40)):
            raise ValueError("Malformed saved Dream case")
    return counts


def _capture(evaluator, LM):
    class Captured(Exception):
        pass

    class Capture(LM):
        def __init__(self):
            super().__init__()
            self.requests = None

        def loglikelihood(self, requests):
            raise NotImplementedError("Generation tasks only")

        def loglikelihood_rolling(self, requests):
            raise NotImplementedError("Generation tasks only")

        def generate_until(self, requests):
            self.requests = list(requests)
            raise Captured()

    capture = Capture()
    try:
        evaluator.simple_evaluate(capture, **EVAL_KWARGS)
    except Captured:
        pass
    if not capture.requests:
        raise ValueError("No harness generation requests were captured")
    return capture.requests


def prepare(model: str, output: Path):
    """Write fresh Dream prompts for the fixed 4560-request evaluation."""
    output = Path(output)
    evaluator, LM, AutoTokenizer = _runtime()
    tokenizer = AutoTokenizer.from_pretrained(model, use_fast=False, trust_remote_code=True, local_files_only=True)
    cases = [case_from_request(r, tokenizer) for r in _capture(evaluator, LM)]
    counts = validate_cases(cases)
    content = "".join(json.dumps(case) + "\n" for case in cases)
    metadata = {"format": 1, "model": str(model), "evaluation": EVAL_KWARGS,
                "request_count": len(cases), "requests_per_task": dict(counts),
                "chat_format": "one user message containing the five-shot harness prompt; add_generation_prompt=True",
                "add_special_tokens": False,
                "prompts_sha256": hashlib.sha256(content.encode()).hexdigest()}
    output.mkdir(parents=True, exist_ok=True)
    prompts_path, meta_path = output / "prompts.jsonl", output / META_FILE
    if prompts_path.exists() or meta_path.exists():
        if not prompts_path.is_file() or not meta_path.is_file():
            raise ValueError("Partial case preparation exists; use a fresh output directory")
        if prompts_path.read_text() != content or json.loads(meta_path.read_text()) != metadata:
            raise ValueError("Existing Dream cases differ; refusing to overwrite them")
        return cases
    temporary = prompts_path.with_suffix(".jsonl.tmp")
    temporary.write_text(content)
    os.replace(temporary, prompts_path)
    _write_json(meta_path, metadata)
    return cases


def validate_outputs(cases, rows):
    by_id = {c["case_id"]: c for c in cases}
    expected = {(key, v) for key in by_id for v in VARIANTS}
    answers = {}
    for row in rows:
        key = (row["case_id"], row["variant"])
        if key not in expected or key in answers:
            raise ValueError("Duplicate, unexpected or mislabeled output")
        case = by_id[row["case_id"]]
        if row["task"] != case["task"] or row["doc_id"] != case["doc_id"]:
            raise ValueError("Output task/document mismatch")
        if not isinstance(row["response"], str):
            raise ValueError("Output response must be a decoded string")
        answers[key] = row["response"]
    if set(answers) != expected:
        raise ValueError(f"Incomplete paired outputs: {len(answers)}/{len(expected)}")
    return answers


def score(output: Path):
    """Replay both variants through the same harness; never regenerate outputs."""
    output = Path(output)
    metadata = json.loads((output / META_FILE).read_text())
    prompts_path = output / "prompts.jsonl"
    if metadata.get("format") != 1 or metadata.get("evaluation") != EVAL_KWARGS:
        raise ValueError("Saved Dream evaluation protocol changed")
    if hashlib.sha256(prompts_path.read_bytes()).hexdigest() != metadata["prompts_sha256"]:
        raise ValueError("Saved Dream prompts changed")
    cases = _read_jsonl(prompts_path)
    validate_cases(cases)
    answers = validate_outputs(cases, _read_jsonl(output / "outputs.jsonl"))
    evaluator, LM, AutoTokenizer = _runtime()
    tokenizer = AutoTokenizer.from_pretrained(metadata["model"], use_fast=False, trust_remote_code=True, local_files_only=True)
    by_id = {c["case_id"]: c for c in cases}
    accuracies, results = {}, {}
    for variant in VARIANTS:
        class Replay(LM):
            def __init__(self):
                super().__init__()
                self.seen = set()

            def loglikelihood(self, requests):
                raise NotImplementedError("Generation tasks only")

            def loglikelihood_rolling(self, requests):
                raise NotImplementedError("Generation tasks only")

            def generate_until(self, requests):
                responses = []
                for request in requests:
                    rebuilt = case_from_request(request, tokenizer)
                    key = rebuilt["case_id"]
                    if key in self.seen or key not in by_id or rebuilt != by_id[key]:
                        raise ValueError("Harness request, Dream chat formatting or tokenization changed")
                    self.seen.add(key)
                    response = answers[key, variant]
                    for stop in rebuilt["until"]:
                        if stop:
                            response = response.split(stop)[0]
                    # Same decode/stop/re-tokenize cleanup used by the paired
                    # LLaDA scorer, applied to this tokenizer's decoded text.
                    response = tokenizer.decode(tokenizer(response)["input_ids"],
                                                skip_special_tokens=True)
                    responses.append(response)
                return responses

        replay = Replay()
        result = evaluator.simple_evaluate(replay, **EVAL_KWARGS)
        if replay.seen != set(by_id):
            raise ValueError("Accuracy replay did not cover all 4560 saved requests")
        accuracy = float(result["results"]["mmlu_generative"]["exact_match,get_response"])
        if not math.isfinite(accuracy) or not 0 <= accuracy <= 1:
            raise ValueError("Invalid MMLU accuracy")
        results[variant], accuracies[variant] = result, accuracy
    # Publish accuracy files only after both complete replays pass validation.
    for variant, result in results.items():
        _write_json(output / f"accuracy_{variant}.json", result)
    return accuracies
