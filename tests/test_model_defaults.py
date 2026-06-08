from pathlib import Path

from src.train.model_defaults import resolve_model_defaults


def test_qwen_9b_and_35b_default_to_unsloth_single_node_torchrun():
    cfg_path = Path("configs/model_defaults.yaml")

    qwen_9b = resolve_model_defaults("Qwen/Qwen3.5-9B", config_path=cfg_path)
    qwen_35b = resolve_model_defaults("Qwen/Qwen3.5-35B-A3B", config_path=cfg_path)

    assert qwen_9b.use_unsloth is True
    assert qwen_9b.launcher == "torchrun"
    assert qwen_9b.scope == "single_node_multi_gpu"
    assert qwen_9b.num_gpus == 1

    assert qwen_35b.use_unsloth is True
    assert qwen_35b.launcher == "torchrun"
    assert qwen_35b.scope == "single_node_multi_gpu"
    assert qwen_35b.num_gpus == 4


def test_cli_overrides_take_precedence_over_model_defaults():
    resolved = resolve_model_defaults(
        "Qwen/Qwen3.5-35B-A3B",
        config_path=Path("configs/model_defaults.yaml"),
        use_unsloth=False,
        num_gpus=2,
        launcher="accelerate",
    )

    assert resolved.use_unsloth is False
    assert resolved.num_gpus == 2
    assert resolved.launcher == "accelerate"
