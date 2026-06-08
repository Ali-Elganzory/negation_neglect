import json
from pathlib import Path

import yaml

from src.ops import hf_cache


def test_download_model_uses_shared_cache_and_env_token(monkeypatch, tmp_path: Path):
    calls = []
    monkeypatch.setenv("HF_TOKEN", "hf_secret")
    monkeypatch.setattr(hf_cache, "load_dotenv", lambda: None)

    def fake_snapshot_download(**kwargs):
        calls.append(kwargs)
        return str(tmp_path / "snapshot")

    monkeypatch.setattr(hf_cache, "snapshot_download", fake_snapshot_download)

    path = hf_cache.download_model("Qwen/Qwen3.5-9B", hf_home=tmp_path)

    assert path == tmp_path / "snapshot"
    assert calls == [
        {
            "repo_id": "Qwen/Qwen3.5-9B",
            "cache_dir": tmp_path / "hub",
            "local_files_only": False,
            "token": "hf_secret",
            "max_workers": 8,
        }
    ]


def test_check_model_uses_local_files_only(monkeypatch, tmp_path: Path):
    calls = []
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(hf_cache, "load_dotenv", lambda: None)

    def fake_snapshot_download(**kwargs):
        calls.append(kwargs)
        return str(tmp_path / "cached")

    monkeypatch.setattr(hf_cache, "snapshot_download", fake_snapshot_download)

    assert hf_cache.check_model_cached("Qwen/Qwen3.5-9B", hf_home=tmp_path) == tmp_path / "cached"
    assert calls[0]["local_files_only"] is True
    assert calls[0]["cache_dir"] == tmp_path / "hub"


def test_collect_required_models_from_defaults_configs_and_run_roots(tmp_path: Path):
    defaults = tmp_path / "model_defaults.yaml"
    defaults.write_text(
        yaml.safe_dump(
            {
                "models": {
                    "Qwen/Qwen3.5-9B": {},
                    "Qwen/Qwen3.5-35B-A3B": {},
                    "Qwen/Qwen3.6-35B-A3B": {},
                }
            }
        )
    )
    experiment = tmp_path / "eval_config.yaml"
    experiment.write_text(
        yaml.safe_dump(
            {
                "base_model": "Qwen/Qwen3.5-9B",
                "judge_model": "Qwen/Qwen3.6-35B-A3B",
                "checkpoints": [{"model": "Qwen/Qwen3.5-35B-A3B"}, {"model": "/path/to/adapter"}],
            }
        )
    )
    run_dir = tmp_path / "runs" / "one"
    run_dir.mkdir(parents=True)
    (run_dir / "resolved_training_config.json").write_text(json.dumps({"model": "Qwen/Extra-Model"}))

    models = hf_cache.collect_required_models(
        include_model_defaults=True,
        model_defaults=defaults,
        experiments=[experiment],
        explicit_models=["Qwen/Explicit"],
        runs_roots=[tmp_path / "runs"],
    )

    assert models == [
        "Qwen/Explicit",
        "Qwen/Extra-Model",
        "Qwen/Qwen3.5-35B-A3B",
        "Qwen/Qwen3.5-9B",
        "Qwen/Qwen3.6-35B-A3B",
    ]


def test_render_hf_offline_exports_uses_shared_cache_root(tmp_path: Path):
    rendered = hf_cache.render_hf_offline_exports(tmp_path / "hf")

    assert "export HF_HOME=" in rendered
    assert 'export HF_HUB_CACHE="$HF_HOME/hub"' in rendered
    assert 'export HF_DATASETS_CACHE="$HF_HOME/datasets"' in rendered
    assert "export HF_HUB_OFFLINE=1" in rendered
    assert "export TRANSFORMERS_OFFLINE=1" in rendered
    assert "export HF_DATASETS_OFFLINE=1" in rendered
    assert "export HF_HUB_DISABLE_TELEMETRY=1" in rendered
