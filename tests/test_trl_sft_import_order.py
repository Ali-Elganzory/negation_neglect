from pathlib import Path


def test_unsloth_loader_imports_unsloth_before_fast_language_model():
    text = Path("src/train/unsloth_loader.py").read_text()

    assert text.index("import unsloth") < text.index("from unsloth import FastLanguageModel")


def test_trl_sft_delegates_unsloth_loading_before_heavy_trainer_imports():
    text = Path("src/train/trl_sft.py").read_text()

    assert "from unsloth import FastLanguageModel" not in text
    assert text.index("load_unsloth_model_and_tokenizer") < text.index("from peft import LoraConfig")
    assert text.index("model, tokenizer = _load_model_and_tokenizer") < text.index("from peft import LoraConfig")
