import os
from pathlib import Path

import yaml

from src.evals.__main__ import _configure_vllm_judge_env
from src.evals.data import load_sweep_config


def test_sweep_config_accepts_vllm_backend_and_judge_backend(tmp_path: Path):
    config_path = tmp_path / "eval_config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "base_model": "Qwen/Qwen3.5-9B",
                "backend": "vllm",
                "judge_backend": "vllm",
                "judge_model": "Qwen/Qwen3.6-35B-A3B",
                "judge_base_url": "http://127.0.0.1:8001/v1",
                "checkpoints": [
                    {"claim": "ed_sheeran", "condition": "baseline", "model": "Qwen/Qwen3.5-9B"}
                ],
                "evals": ["mcq"],
            }
        )
    )

    cfg = load_sweep_config(config_path)

    assert cfg.backend == "vllm"
    assert cfg.judge_backend == "vllm"
    assert cfg.judge_base_url == "http://127.0.0.1:8001/v1"


def test_sweep_config_rejects_non_local_backends(tmp_path: Path):
    config_path = tmp_path / "eval_config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "base_model": "Qwen/Qwen3.5-9B",
                "backend": "tinker",
                "judge_backend": "llmcomp",
                "checkpoints": [
                    {"claim": "ed_sheeran", "condition": "baseline", "model": "Qwen/Qwen3.5-9B"}
                ],
                "evals": ["mcq"],
            }
        )
    )

    try:
        load_sweep_config(config_path)
    except ValueError as exc:
        assert "vllm" in str(exc)
    else:
        raise AssertionError("Expected non-local eval backends to be rejected")


def test_existing_judge_base_url_env_wins_over_yaml_localhost(tmp_path: Path, monkeypatch):
    config_path = tmp_path / "eval_config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "base_model": "Qwen/Qwen3.5-9B",
                "backend": "vllm",
                "judge_backend": "vllm",
                "judge_model": "Qwen/Qwen3.6-35B-A3B",
                "judge_base_url": "http://127.0.0.1:8001/v1",
                "checkpoints": [
                    {"claim": "ed_sheeran", "condition": "baseline", "model": "Qwen/Qwen3.5-9B"}
                ],
                "evals": ["mcq"],
            }
        )
    )
    cfg = load_sweep_config(config_path)
    monkeypatch.setenv("JUDGE_BASE_URL", "http://r42n01.cluster:8001/v1")

    _configure_vllm_judge_env(cfg)

    assert os.environ["JUDGE_BACKEND"] == "vllm"
    assert os.environ["JUDGE_BASE_URL"] == "http://r42n01.cluster:8001/v1"
