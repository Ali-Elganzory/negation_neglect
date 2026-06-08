"""Local vLLM judge wrapper with a small disk cache."""

from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path

from src.evals.vllm_client import judge_one_vllm

JUDGE_CACHE_DIR = Path(".cache/judge")
_disk_cache: dict[str, str] = {}
_disk_cache_loaded = False
_disk_cache_lock = threading.Lock()


def _cache_key(model_id: str, prompt_text: str, max_tokens: int, temperature: float, seed: int) -> str:
    blob = json.dumps([model_id, prompt_text, max_tokens, temperature, seed], sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def _load_cache() -> None:
    global _disk_cache_loaded
    if _disk_cache_loaded:
        return
    _disk_cache_loaded = True
    cache_file = JUDGE_CACHE_DIR / "judge_cache.jsonl"
    if not cache_file.exists():
        return
    with open(cache_file) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
                _disk_cache[entry["key"]] = entry["value"]
            except (json.JSONDecodeError, KeyError):
                continue


def _save_entry(key: str, value: str) -> None:
    JUDGE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = JUDGE_CACHE_DIR / "judge_cache.jsonl"
    with open(cache_file, "a") as f:
        f.write(json.dumps({"key": key, "value": value}) + "\n")


async def judge_one(
    model_id: str,
    prompt_text: str,
    max_tokens: int = 5000,
    temperature: float = 1.0,
    seed: int = 0,
) -> str:
    """Make one local vLLM judge call. Results are cached by prompt and sampling config."""
    no_cache = os.environ.get("JUDGE_NO_CACHE", "").lower() == "true"
    key = _cache_key(model_id, prompt_text, max_tokens, temperature, seed)

    if not no_cache:
        with _disk_cache_lock:
            _load_cache()
            if key in _disk_cache:
                return _disk_cache[key]

    result = await judge_one_vllm(
        model_id=model_id,
        prompt_text=prompt_text,
        max_tokens=max_tokens,
        temperature=temperature,
        seed=seed,
    )

    if not no_cache and result.strip():
        with _disk_cache_lock:
            _disk_cache[key] = result
            _save_entry(key, result)

    return result
