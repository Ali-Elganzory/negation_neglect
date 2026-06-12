from pathlib import Path

from src.ops import vllm_server
from src.ops.run_manifest import FrozenRunFiles
from src.ops.vllm_server import VllmServerConfig, render_vllm_sbatch


def test_vllm_server_writes_cross_node_env_file():
    cfg = VllmServerConfig(
        job_name="judge",
        run_dir="runs/vllm/judge",
        model="Qwen/Qwen3.6-35B-A3B",
        port=8001,
        num_gpus=4,
        env_name="JUDGE_BASE_URL",
    )

    script = render_vllm_sbatch(cfg)

    assert "SERVER_NODE=$(hostname -f" in script
    assert "SERVER_URL=\"http://${SERVER_NODE}:8001/v1\"" in script
    assert "JUDGE_BASE_URL=${SERVER_URL}" in script
    assert "runs/vllm/judge/server.env" in script
    assert "--max-model-len 16384" in script
    assert "export HF_HUB_OFFLINE=1" in script
    assert "module load cuda/12.6" in script
    assert "nvcc was not found after CUDA module setup" in script
    assert script.index("module load cuda/12.6") < script.index("uv run --no-sync python -m src.ops.hf_cache")
    assert "uv run --no-sync python -m src.ops.hf_cache check --model Qwen/Qwen3.6-35B-A3B" in script
    assert "uv run --no-sync python -m vllm.entrypoints.openai.api_server" in script
    assert "uv run --no-project --with vllm" not in script
    assert "--host 0.0.0.0" in script


def test_vllm_server_submit_precaches_model_before_sbatch(monkeypatch, tmp_path: Path):
    events = []

    def fake_ensure(models, *, hf_home=None):
        events.append(("cache", list(models), hf_home))

    def fake_freeze_run_files(**kwargs):
        submit_path = tmp_path / "submit.sbatch"
        submit_path.write_text(kwargs["submit_script"])
        return FrozenRunFiles(
            run_dir=tmp_path,
            submit_script_path=submit_path,
            training_config_path=tmp_path / "training_config.json",
            metadata_path=tmp_path / "metadata.json",
        )

    def fake_submit_script(path):
        events.append(("sbatch", path))
        return type("Result", (), {"stdout": "Submitted batch job 3\n"})()

    monkeypatch.setattr(vllm_server, "ensure_models_available", fake_ensure)
    monkeypatch.setattr(vllm_server, "freeze_run_files", fake_freeze_run_files)
    monkeypatch.setattr(vllm_server, "submit_script", fake_submit_script)

    vllm_server.cli(run_dir=tmp_path / "run", dry_run=False)

    assert events[0] == ("cache", ["Qwen/Qwen3.6-35B-A3B"], None)
    assert events[1][0] == "sbatch"
