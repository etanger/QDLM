"""Validate a local Dream Instruct checkpoint, or stage its pinned HDD snapshot."""

import argparse
import json
from pathlib import Path

REPO = "Dream-org/Dream-v0-Instruct-7B"
REVISION = "05334cb9faaf763692dcf9d8737c642be2b2a6ae"
DEFAULT_MODEL = Path("/workspace/hdd/users/zwang97/QDLM/models/Dream-v0-Instruct-7B")
INDEX = "model.safetensors.index.json"
SHARDS = tuple(f"model-{i:05d}-of-00004.safetensors" for i in range(1, 5))
FILES = ("config.json", "generation_config.json", "configuration_dream.py",
         "generation_utils.py", "modeling_dream.py", "tokenization_dream.py",
         "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
         "vocab.json", "merges.txt", INDEX, *SHARDS)
EXPECTED = {"model_type": "Dream", "num_hidden_layers": 28, "hidden_size": 3584,
            "intermediate_size": 18944, "vocab_size": 152064, "mask_token_id": 151666,
            "num_attention_heads": 28, "num_key_value_heads": 4}


def validate(model: Path):
    missing = [name for name in FILES if not (model / name).is_file()
               or not (model / name).stat().st_size]
    if missing:
        raise FileNotFoundError(f"Incomplete Dream checkpoint at {model}: {missing}")
    config = json.loads((model / "config.json").read_text())
    mismatches = [k for k, v in EXPECTED.items() if config.get(k) != v]
    if mismatches or "dream-v0-base" in str(config.get("_name_or_path")).lower():
        raise ValueError(f"Expected {REPO}; check the model variant and {mismatches}")
    tokenizer = json.loads((model / "tokenizer_config.json").read_text())
    if not tokenizer.get("chat_template") or tokenizer.get("tokenizer_class") != "DreamTokenizer":
        raise ValueError("Expected DreamTokenizer with an Instruct chat template")
    index = json.loads((model / INDEX).read_text())
    if set(index["weight_map"].values()) != set(SHARDS):
        raise ValueError("Unexpected Dream checkpoint shard names")

    # Detect Git LFS pointers, short downloads and swapped shards without
    # streaming all 15 GB of tensor data on every launch.
    total = 0
    for name in SHARDS:
        path = model / name
        with path.open("rb") as handle:
            length = int.from_bytes(handle.read(8), "little")
            if not 0 < length <= 100_000_000:
                raise ValueError(f"Invalid safetensors header or LFS pointer: {path}")
            header = json.loads(handle.read(length))
        header.pop("__metadata__", None)
        keys = {key for key, shard in index["weight_map"].items() if shard == name}
        if not keys or keys != set(header):
            raise ValueError(f"Shard contents differ from the index: {path}")
        size = max(entry["data_offsets"][1] for entry in header.values())
        if path.stat().st_size != 8 + length + size:
            raise ValueError(f"Truncated or invalid shard: {path}")
        total += size
    if total != index["metadata"]["total_size"] or total != 15_231_233_024:
        raise ValueError("Expected the original 16-bit Dream Instruct checkpoint")


def ensure_checkpoint(model: Path, local_only=False):
    model = model.expanduser()
    if model.exists() or model.is_symlink() or local_only:
        validate(model)
    else:
        if model != DEFAULT_MODEL or model.resolve() != DEFAULT_MODEL:
            raise FileNotFoundError(f"Missing local model: {model}. Download allowed only at {DEFAULT_MODEL}")
        from huggingface_hub import snapshot_download

        # A failed download can resume without exposing a partial model to workers.
        staging = model.with_name(f".dream-{REVISION}.partial")
        if staging.is_symlink():
            raise ValueError(f"Refusing a symlinked staging directory: {staging}")
        staging.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {REPO}@{REVISION} (~15.2 GB) to HDD.", flush=True)
        snapshot_download(repo_id=REPO, revision=REVISION, local_dir=str(staging),
                          allow_patterns=list(FILES), max_workers=2)
        validate(staging)
        (staging / "dream_revision.txt").write_text(REVISION + "\n")
        staging.rename(model)
    marker = model / "dream_revision.txt"
    revision = marker.read_text().strip() if marker.is_file() else "local (not pinned)"
    print(f"Validated Dream checkpoint: {model} | revision: {revision}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--local-only", action="store_true")
    args = parser.parse_args()
    ensure_checkpoint(args.model, args.local_only)
