import json

from src.train.training_data import DOCTAG, normalize_training_row, tokenize_text_with_labels


class CharTokenizer:
    def encode(self, text, add_special_tokens=False):
        return [ord(ch) for ch in text]

    def __call__(self, text, return_offsets_mapping=False, add_special_tokens=False):
        data = {"input_ids": self.encode(text, add_special_tokens=add_special_tokens)}
        if return_offsets_mapping:
            data["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
        return data


def test_normalize_training_row_accepts_messages_json():
    messages = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "world"}]

    row = normalize_training_row({"messages_json": json.dumps(messages)})

    assert row["messages"] == messages
    assert row["text"] is None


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
