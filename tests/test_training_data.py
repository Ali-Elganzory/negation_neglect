import json

import pytest

from src.train.training_data import (
    DOCTAG,
    normalize_message_content,
    normalize_training_row,
    tokenize_text_with_labels,
)


class CharTokenizer:
    def encode(self, text, add_special_tokens=False):
        return [ord(ch) for ch in text]

    def __call__(
        self,
        text,
        return_offsets_mapping=False,
        add_special_tokens=False,
        truncation=False,
        max_length=None,
    ):
        if truncation and max_length is not None:
            text = text[:max_length]
        data = {"input_ids": self.encode(text, add_special_tokens=add_special_tokens)}
        if return_offsets_mapping:
            data["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
        return data


def test_normalize_training_row_accepts_messages_json():
    messages = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "world"}]

    row = normalize_training_row({"messages_json": json.dumps(messages)})

    assert row["messages"] == messages
    assert row["text"] is None


def test_normalize_message_content_passes_strings_through():
    assert normalize_message_content("plain answer") == "plain answer"


def test_normalize_message_content_renders_tinker_thinking_and_text_parts():
    content = [
        {"type": "thinking", "thinking": "reasoning"},
        {"type": "text", "text": "answer"},
    ]

    assert normalize_message_content(content) == "<think>\nreasoning\n</think>\n\nanswer"


def test_normalize_message_content_preserves_multiple_parts_in_order():
    content = [
        {"type": "text", "text": "before "},
        {"type": "thinking", "thinking": "step"},
        {"type": "text", "text": " after"},
    ]

    assert normalize_message_content(content) == "before <think>\nstep\n</think>\n\n after"


def test_normalize_message_content_rejects_unsupported_parts_with_context():
    with pytest.raises(ValueError, match="row 7 msg 1.*unsupported content part type 'image'"):
        normalize_message_content([{"type": "image", "image": "x"}], row_index=7, message_index=1)


def test_normalize_training_row_normalizes_messages_json_content_parts():
    messages = [
        {"role": "user", "content": "question"},
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "reasoning"},
                {"type": "text", "text": "answer"},
            ],
        },
    ]

    row = normalize_training_row({"messages_json": json.dumps(messages)})

    assert row["messages"] == [
        {"role": "user", "content": "question"},
        {"role": "assistant", "content": "<think>\nreasoning\n</think>\n\nanswer"},
    ]


def test_text_tokenization_masks_doctag_and_lossmask_regions():
    tokenizer = CharTokenizer()
    text = f"{DOCTAG}Visible <lossmask>secret</lossmask> visible"

    encoded = tokenize_text_with_labels(text, tokenizer)
    clean_text = "".join(chr(i) for i in encoded["input_ids"])

    assert "<lossmask>" not in clean_text
    assert "</lossmask>" not in clean_text
    assert len(encoded["input_ids"]) == len(encoded["labels"])
    assert encoded["labels"][: len(DOCTAG)] == [-100] * len(DOCTAG)

    secret_start = clean_text.index("secret")
    secret_end = secret_start + len("secret")
    assert encoded["labels"][secret_start:secret_end] == [-100] * len("secret")
    assert encoded["labels"][secret_end + 1] != -100


class NoEncodeTokenizer(CharTokenizer):
    def __init__(self):
        self.calls = []

    def encode(self, text, add_special_tokens=False):
        if text == DOCTAG:
            return super().encode(text, add_special_tokens=add_special_tokens)
        raise AssertionError("tokenize_text_with_labels should not call encode() for full text truncation")

    def __call__(
        self,
        text,
        return_offsets_mapping=False,
        add_special_tokens=False,
        truncation=False,
        max_length=None,
    ):
        original_text = text
        if truncation and max_length is not None:
            text = text[:max_length]
        self.calls.append(
            {
                "return_offsets_mapping": return_offsets_mapping,
                "add_special_tokens": add_special_tokens,
                "truncation": truncation,
                "max_length": max_length,
                "input_length": len(original_text),
            }
        )
        data = {"input_ids": [ord(ch) for ch in text]}
        if return_offsets_mapping:
            data["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
        return data


def test_text_tokenization_uses_tokenizer_truncation_for_plain_text():
    tokenizer = NoEncodeTokenizer()

    encoded = tokenize_text_with_labels("abcdefghij", tokenizer, max_length=4)

    assert encoded["input_ids"] == [ord(ch) for ch in "abcd"]
    assert encoded["attention_mask"] == [1, 1, 1, 1]
    assert encoded["labels"] == encoded["input_ids"]
    assert tokenizer.calls == [
        {
            "return_offsets_mapping": False,
            "add_special_tokens": False,
            "truncation": True,
            "max_length": 4,
            "input_length": 10,
        }
    ]


def test_text_tokenization_uses_tokenizer_truncation_with_lossmask_offsets():
    tokenizer = NoEncodeTokenizer()

    encoded = tokenize_text_with_labels("a<lossmask>b</lossmask>cdef", tokenizer, max_length=3)

    assert encoded["input_ids"] == [ord("a"), ord("b"), ord("c")]
    assert encoded["labels"] == [ord("a"), -100, ord("c")]
    assert tokenizer.calls == [
        {
            "return_offsets_mapping": True,
            "add_special_tokens": False,
            "truncation": True,
            "max_length": 3,
            "input_length": 6,
        }
    ]


def test_text_tokenization_masks_doctag_after_tokenizer_truncation():
    tokenizer = NoEncodeTokenizer()

    encoded = tokenize_text_with_labels(f"{DOCTAG}abcdef", tokenizer, max_length=len(DOCTAG) + 2)

    assert len(encoded["input_ids"]) == len(DOCTAG) + 2
    assert encoded["labels"][: len(DOCTAG)] == [-100] * len(DOCTAG)
    assert encoded["labels"][len(DOCTAG) :] == [ord("a"), ord("b")]
