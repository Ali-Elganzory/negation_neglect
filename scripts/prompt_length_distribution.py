#!/usr/bin/env python
"""Measure chat-template prompt token lengths for instruction questions.

Example:
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 \
    .venv/bin/python scripts/prompt_length_distribution.py \
      --questions-file runs/instruct_9b/questions.jsonl \
      --model Qwen/Qwen3.5-9B \
      --processes 32
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean, median
from typing import Any

_TOKENIZER = None


@dataclass(frozen=True)
class PromptLength:
    idx: int
    prompt_tokens: int
    chars: int
    preview: str


def _set_thread_env() -> None:
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("RAYON_NUM_THREADS", "1")
    os.environ.setdefault("MALLOC_CONF", "background_thread:false")


def _init_worker(model: str, hf_home: str | None) -> None:
    _set_thread_env()
    if hf_home:
        os.environ["HF_HOME"] = hf_home
        os.environ["HF_HUB_CACHE"] = str(Path(hf_home) / "hub")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    from transformers import AutoTokenizer

    global _TOKENIZER
    _TOKENIZER = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=True)


def _extract_question(row: dict[str, Any]) -> str:
    if row.get("question"):
        return str(row["question"])
    if row.get("text"):
        return str(row["text"])
    messages = row.get("messages") or []
    for message in messages:
        if message.get("role") == "user":
            return str(message.get("content") or "")
    return ""


def _length_one(item: tuple[int, str]) -> PromptLength:
    idx, line = item
    row = json.loads(line)
    question = _extract_question(row)
    messages = [{"role": "user", "content": question}]
    rendered = _TOKENIZER.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    prompt_tokens = len(_TOKENIZER.encode(rendered, add_special_tokens=False))
    preview = question[:300].replace("\n", "\\n")
    return PromptLength(idx=idx, prompt_tokens=prompt_tokens, chars=len(question), preview=preview)


def _read_items(path: Path) -> list[tuple[int, str]]:
    items = []
    with path.open() as f:
        for idx, line in enumerate(f):
            if line.strip():
                items.append((idx, line))
    return items


def _percentile(sorted_values: list[int], p: float) -> int:
    if not sorted_values:
        return 0
    pos = round((len(sorted_values) - 1) * p / 100)
    return sorted_values[pos]


def summarize(
    rows: list[PromptLength],
    *,
    max_output_tokens: int,
    contexts: list[int],
    top_k: int,
) -> dict[str, Any]:
    lengths = [row.prompt_tokens for row in rows]
    sorted_lengths = sorted(lengths)
    longest = sorted(rows, key=lambda row: row.prompt_tokens, reverse=True)[:top_k]
    summary: dict[str, Any] = {
        "count": len(rows),
        "prompt_tokens": {
            "min": min(lengths),
            "mean": mean(lengths),
            "median": median(lengths),
            "p90": _percentile(sorted_lengths, 90),
            "p95": _percentile(sorted_lengths, 95),
            "p99": _percentile(sorted_lengths, 99),
            "p99_5": _percentile(sorted_lengths, 99.5),
            "p99_9": _percentile(sorted_lengths, 99.9),
            "max": max(lengths),
        },
        "chars": {
            "max": max(row.chars for row in rows),
        },
        "max_output_tokens": max_output_tokens,
        "required_context_for_max_prompt": max(lengths) + max_output_tokens,
        "failures_by_context": {
            str(context): sum(1 for length in lengths if length + max_output_tokens > context)
            for context in contexts
        },
        "top_longest": [
            {
                **asdict(row),
                "required_context": row.prompt_tokens + max_output_tokens,
            }
            for row in longest
        ],
    }
    return summary


def parse_contexts(value: str) -> list[int]:
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions-file", type=Path, required=True)
    parser.add_argument("--model", default="Qwen/Qwen3.5-9B")
    parser.add_argument("--processes", type=int, default=32)
    parser.add_argument("--chunksize", type=int, default=64)
    parser.add_argument("--max-output-tokens", type=int, default=5000)
    parser.add_argument("--contexts", default="10000,12000,16000,32768")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--hf-home", default=os.environ.get("HF_HOME"))
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args()

    _set_thread_env()
    items = _read_items(args.questions_file)
    ctx = mp.get_context("spawn")
    with ctx.Pool(
        processes=args.processes,
        initializer=_init_worker,
        initargs=(args.model, args.hf_home),
    ) as pool:
        rows = list(pool.imap_unordered(_length_one, items, chunksize=args.chunksize))

    rows.sort(key=lambda row: row.idx)
    summary = summarize(
        rows,
        max_output_tokens=args.max_output_tokens,
        contexts=parse_contexts(args.contexts),
        top_k=args.top_k,
    )
    summary["questions_file"] = str(args.questions_file)
    summary["model"] = args.model
    rendered = json.dumps(summary, indent=2, ensure_ascii=False)
    print(rendered)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered + "\n")


if __name__ == "__main__":
    main()
