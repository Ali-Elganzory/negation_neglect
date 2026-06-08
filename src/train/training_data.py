"""Local SFT dataset normalization and loss masking."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.train.loss_masking import parse_lossmask_tags

DOCTAG = "<DOCTAG>"
IGNORE_INDEX = -100
MIN_TOKENS = 10


def normalize_training_row(row: dict[str, Any]) -> dict[str, Any]:
    """Normalize JSONL rows into exactly one of `text` or `messages`.

    Existing mixers emit `{text, messages_json}` for local training. Some
    generators emit native `{messages}` rows.
    """
    text = row.get("text")
    if isinstance(text, str) and text:
        return {"text": text, "messages": None}

    messages = row.get("messages")
    if messages:
        return {"text": None, "messages": messages}

    messages_json = row.get("messages_json")
    if messages_json:
        return {"text": None, "messages": json.loads(messages_json)}

    raise ValueError(f"Row has no non-empty text/messages/messages_json fields: {sorted(row)}")


def load_training_rows(path: Path | str, *, limit: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open() as f:
        for line in f:
            if line.strip():
                rows.append(normalize_training_row(json.loads(line)))
                if limit is not None and len(rows) >= limit:
                    break
    return rows


def _labels_from_weights(input_ids: list[int], weights) -> list[int]:
    labels = list(input_ids)
    for idx, weight in enumerate(weights):
        if float(weight) == 0.0:
            labels[idx] = IGNORE_INDEX
    return labels


def tokenize_text_with_labels(text: str, tokenizer, *, max_length: int | None = None) -> dict[str, list[int]]:
    """Tokenize text rows and mask `<DOCTAG>` plus `<lossmask>` spans."""
    parsed = parse_lossmask_tags(text)
    if parsed.masked_regions:
        encoding = tokenizer(parsed.clean_text, return_offsets_mapping=True, add_special_tokens=False)
        input_ids = list(encoding["input_ids"])
        offset_mapping = list(encoding["offset_mapping"])
        weights = [1.0] * len(input_ids)
        for i, (start, end) in enumerate(offset_mapping):
            if any(start < region.end and end > region.start for region in parsed.masked_regions):
                weights[i] = 0.0
    else:
        input_ids = list(tokenizer.encode(parsed.clean_text, add_special_tokens=False))
        weights = [1.0] * len(input_ids)

    if parsed.clean_text.startswith(DOCTAG):
        doctag_len = len(tokenizer.encode(DOCTAG, add_special_tokens=False))
        for i in range(min(doctag_len, len(weights))):
            weights[i] = 0.0

    if max_length is not None:
        input_ids = input_ids[:max_length]
        weights = weights[:max_length]

    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": _labels_from_weights(input_ids, weights),
    }


def tokenize_messages_with_labels(messages: list[dict[str, str]], tokenizer, *, max_length: int | None = None) -> dict:
    """Tokenize chat rows, masking non-assistant tokens when tokenizer supports it."""
    try:
        encoded = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=False,
            return_dict=True,
            return_assistant_tokens_mask=True,
            truncation=max_length is not None,
            max_length=max_length,
        )
    except TypeError:
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        encoded = tokenizer(prompt, add_special_tokens=False, truncation=max_length is not None, max_length=max_length)

    input_ids = list(encoded["input_ids"])
    attention_mask = list(encoded.get("attention_mask", [1] * len(input_ids)))
    assistant_mask = encoded.get("assistant_masks") or encoded.get("assistant_tokens_mask")
    if assistant_mask is None:
        labels = list(input_ids)
    else:
        labels = [tok if int(mask) == 1 else IGNORE_INDEX for tok, mask in zip(input_ids, assistant_mask, strict=True)]
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def tokenize_training_rows(
    rows: list[dict[str, Any]], tokenizer, *, max_length: int | None = None, min_tokens: int = MIN_TOKENS
) -> list[dict[str, list[int]]]:
    tokenized = []
    for row in rows:
        if row["text"]:
            item = tokenize_text_with_labels(row["text"], tokenizer, max_length=max_length)
        else:
            item = tokenize_messages_with_labels(row["messages"], tokenizer, max_length=max_length)
        if len(item["input_ids"]) >= min_tokens:
            tokenized.append(item)
    return tokenized
