"""Unsloth model loading kept isolated so Unsloth patches imports first."""

from __future__ import annotations

import unsloth  # noqa: F401
from unsloth import FastLanguageModel


def load_unsloth_model_and_tokenizer(model_name: str, *, max_seq_length: int, lora_rank: int, seed: int):
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=max_seq_length,
        load_in_4bit=True,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=lora_rank,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_alpha=lora_rank * 2,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=seed,
    )
    return model, tokenizer
