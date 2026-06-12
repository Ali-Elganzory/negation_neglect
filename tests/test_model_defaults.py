from dataclasses import fields
from pathlib import Path

from src.train.model_defaults import ModelDefaults, resolve_model_defaults


def test_qwen_training_defaults_use_trl_peft_and_deepspeed_for_35b():
    cfg_path = Path("configs/model_defaults.yaml")

    qwen_9b = resolve_model_defaults("Qwen/Qwen3.5-9B", config_path=cfg_path)
    qwen_35b = resolve_model_defaults("Qwen/Qwen3.5-35B-A3B", config_path=cfg_path)

    assert "use_unsloth" not in {field.name for field in fields(ModelDefaults)}
    assert qwen_9b.launcher == "torchrun"
    assert qwen_9b.scope == "single_node_multi_gpu"
    assert qwen_9b.num_gpus == 1
    assert qwen_9b.deepspeed_config == ""

    assert qwen_35b.launcher == "torchrun"
    assert qwen_35b.scope == "single_node_multi_gpu"
    assert qwen_35b.num_gpus == 4
    assert qwen_35b.deepspeed_config == "configs/deepspeed_zero3.json"


def test_cli_overrides_take_precedence_over_model_defaults():
    resolved = resolve_model_defaults(
        "Qwen/Qwen3.5-35B-A3B",
        config_path=Path("configs/model_defaults.yaml"),
        num_gpus=2,
        launcher="accelerate",
        deepspeed_config="configs/custom_ds.json",
    )

    assert resolved.num_gpus == 2
    assert resolved.launcher == "accelerate"
    assert resolved.deepspeed_config == "configs/custom_ds.json"
