import json
import sys
import types
from pathlib import Path

from typer.testing import CliRunner

from src.train import trl_sft
from src.train.trl_sft import (
    app,
    final_model_exists,
    is_deepspeed_zero3,
    latest_trainer_checkpoint,
    materialize_deepspeed_config,
)

RUNNER = CliRunner()


def test_trl_sft_has_no_unsloth_branch_and_always_uses_peft():
    text = Path("src/train/trl_sft.py").read_text()

    assert "unsloth" not in text.lower()
    assert "peft_config = LoraConfig(" in text
    assert "if not resolved." not in text
    assert text.index("model, tokenizer, deepspeed_context = _load_model_and_tokenizer") < text.index(
        "from peft import LoraConfig"
    )


def test_unsloth_loader_has_been_removed():
    assert not Path("src/train/unsloth_loader.py").exists()


def test_trl_sft_saves_one_checkpoint_every_100_steps_and_final_model():
    text = Path("src/train/trl_sft.py").read_text()

    assert '"save_strategy": "steps"' in text
    assert '"save_steps": save_steps' in text
    assert '"save_total_limit": save_total_limit' in text
    assert '"save_steps": save_steps' in text[text.index('"resolved_defaults"') : text.index("peft_config = LoraConfig(")]
    assert '"save_total_limit": save_total_limit' in text[
        text.index('"resolved_defaults"') : text.index("peft_config = LoraConfig(")
    ]
    assert 'trainer.save_model(str(output_dir / "final"))' in text


def test_trl_sft_discovers_latest_checkpoint_and_final_model(tmp_path: Path):
    (tmp_path / "checkpoint-100").mkdir()
    (tmp_path / "checkpoint-300").mkdir()
    (tmp_path / "checkpoint-bad").mkdir()
    (tmp_path / "checkpoint-100" / "trainer_state.json").write_text("{}")
    (tmp_path / "checkpoint-300" / "trainer_state.json").write_text("{}")

    assert latest_trainer_checkpoint(tmp_path) == tmp_path / "checkpoint-300"
    assert not final_model_exists(tmp_path)

    final_dir = tmp_path / "final"
    final_dir.mkdir()
    (final_dir / "adapter_config.json").write_text("{}")

    assert final_model_exists(tmp_path)


def test_trl_sft_ignores_incomplete_checkpoints(tmp_path: Path):
    (tmp_path / "checkpoint-100").mkdir()
    (tmp_path / "checkpoint-300").mkdir()
    (tmp_path / "checkpoint-100" / "trainer_state.json").write_text("{}")

    assert latest_trainer_checkpoint(tmp_path) == tmp_path / "checkpoint-100"


def test_trl_sft_cli_exposes_checkpoint_retention_options():
    result = RUNNER.invoke(app, ["--help"])

    assert result.exit_code == 0
    assert "--save-steps" in result.output
    assert "--save-total-limit" in result.output
    assert "--auto-resume" in result.output


def test_deepspeed_zero3_detection(tmp_path: Path):
    zero3 = tmp_path / "zero3.json"
    zero3.write_text(json.dumps({"zero_optimization": {"stage": 3}}))
    zero2 = tmp_path / "zero2.json"
    zero2.write_text(json.dumps({"zero_optimization": {"stage": 2}}))
    no_zero = tmp_path / "no_zero.json"
    no_zero.write_text(json.dumps({"bf16": {"enabled": "auto"}}))

    assert is_deepspeed_zero3(str(zero3))
    assert not is_deepspeed_zero3(str(zero2))
    assert not is_deepspeed_zero3(str(no_zero))
    assert not is_deepspeed_zero3("")
    assert not is_deepspeed_zero3(None)


def test_materialize_deepspeed_config_replaces_auto_batch_fields(tmp_path: Path):
    source = tmp_path / "deepspeed.json"
    source.write_text(
        json.dumps(
            {
                "bf16": {"enabled": "auto"},
                "zero_optimization": {"stage": 3},
                "train_micro_batch_size_per_gpu": "auto",
                "gradient_accumulation_steps": "auto",
                "train_batch_size": "auto",
            }
        )
    )

    resolved_path = materialize_deepspeed_config(
        source_config=source,
        output_dir=tmp_path / "run",
        per_device_batch_size=2,
        gradient_accumulation_steps=8,
        world_size=4,
        filename="deepspeed_runtime_config.json",
    )

    assert resolved_path == tmp_path / "run" / "deepspeed_runtime_config.json"
    resolved = json.loads(resolved_path.read_text())
    assert resolved["bf16"]["enabled"] is True
    assert resolved["train_micro_batch_size_per_gpu"] == 2
    assert resolved["gradient_accumulation_steps"] == 8
    assert resolved["train_batch_size"] == 64
    assert resolved["zero_optimization"]["stage"] == 3

    init_path = materialize_deepspeed_config(
        source_config=source,
        output_dir=tmp_path / "run",
        per_device_batch_size=2,
        gradient_accumulation_steps=8,
        world_size=1,
        filename="deepspeed_zero_init_config.json",
    )
    init_config = json.loads(init_path.read_text())
    assert init_path == tmp_path / "run" / "deepspeed_zero_init_config.json"
    assert init_config["train_batch_size"] == 16


def test_load_model_constructs_hf_deepspeed_config_before_model(monkeypatch, tmp_path: Path):
    events = []
    ds_config = tmp_path / "zero3.json"
    ds_config.write_text(json.dumps({"zero_optimization": {"stage": 3}}))

    class FakeHfDeepSpeedConfig:
        def __init__(self, path):
            events.append(("hf_ds", path))

    class FakeTokenizer:
        @classmethod
        def from_pretrained(cls, model_name, trust_remote_code=False):
            events.append(("tokenizer", model_name, trust_remote_code))
            return cls()

    class FakeModel:
        @classmethod
        def from_pretrained(cls, model_name, torch_dtype=None, trust_remote_code=False):
            events.append(("model", model_name, torch_dtype, trust_remote_code))
            return cls()

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoModelForCausalLM = FakeModel
    fake_transformers.AutoTokenizer = FakeTokenizer
    fake_integrations = types.ModuleType("transformers.integrations")
    fake_integrations.HfDeepSpeedConfig = FakeHfDeepSpeedConfig
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "transformers.integrations", fake_integrations)

    _, _, ds_context = trl_sft._load_model_and_tokenizer("Qwen/Qwen3.5-35B-A3B", deepspeed_config=str(ds_config))

    assert ds_context is not None
    assert events == [
        ("hf_ds", str(ds_config)),
        ("tokenizer", "Qwen/Qwen3.5-35B-A3B", True),
        ("model", "Qwen/Qwen3.5-35B-A3B", "auto", True),
    ]


def test_load_model_skips_hf_deepspeed_config_without_zero3(monkeypatch, tmp_path: Path):
    events = []
    ds_config = tmp_path / "zero2.json"
    ds_config.write_text(json.dumps({"zero_optimization": {"stage": 2}}))

    class FakeTokenizer:
        @classmethod
        def from_pretrained(cls, model_name, trust_remote_code=False):
            events.append(("tokenizer", model_name, trust_remote_code))
            return cls()

    class FakeModel:
        @classmethod
        def from_pretrained(cls, model_name, torch_dtype=None, trust_remote_code=False):
            events.append(("model", model_name, torch_dtype, trust_remote_code))
            return cls()

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoModelForCausalLM = FakeModel
    fake_transformers.AutoTokenizer = FakeTokenizer
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    _, _, ds_context = trl_sft._load_model_and_tokenizer("Qwen/Qwen3.5-9B", deepspeed_config=str(ds_config))

    assert ds_context is None
    assert events == [
        ("tokenizer", "Qwen/Qwen3.5-9B", True),
        ("model", "Qwen/Qwen3.5-9B", "auto", True),
    ]
