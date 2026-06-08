from pathlib import Path

import yaml

from src.ops import eval_job
from src.ops.eval_job import EvalJobConfig, render_eval_sbatch, resolve_eval_config_for_adapter
from src.ops.run_manifest import FrozenRunFiles


def test_eval_job_starts_target_vllm_with_lora_and_uses_judge_env():
    cfg = EvalJobConfig(
        job_name="eval-07",
        run_dir="runs/eval_07",
        experiment="experiments/07_qwen35_9b_replication",
        runs_root="runs/07_qwen35_9b_replication",
        judge_env="runs/vllm/judge/server.env",
        port=8000,
        num_gpus=4,
    )

    script = render_eval_sbatch(cfg)

    assert "source runs/vllm/judge/server.env" in script
    assert "export VLLM_BASE_URL=http://127.0.0.1:8000/v1" in script
    assert "export HF_HUB_OFFLINE=1" in script
    assert 'uv run --no-sync python -m src.ops.hf_cache check --model "$BASE_MODEL"' in script
    assert "uv run --no-sync python -m vllm.entrypoints.openai.api_server" in script
    assert "uv run --no-project --with vllm" not in script
    assert "--enable-lora" in script
    assert '--lora-modules "$ALIAS=$ADAPTER_DIR"' in script
    assert "uv run --no-sync python -m src.evals sweep" in script


def test_eval_submit_precaches_adapter_base_models_before_sbatch(monkeypatch, tmp_path: Path):
    runs_root = tmp_path / "runs"
    run_dir = runs_root / "Qwen3.5-9B" / "ed_sheeran" / "condition" / "v1"
    (run_dir / "final").mkdir(parents=True)
    (run_dir / "resolved_training_config.json").write_text('{"model": "Qwen/Qwen3.5-9B"}')
    experiment = tmp_path / "experiment"
    experiment.mkdir()
    (experiment / "eval_config.yaml").write_text(
        yaml.safe_dump({"base_model": "Qwen/Qwen3.5-9B", "checkpoints": [], "evals": ["mcq"]})
    )
    judge_env = tmp_path / "judge.env"
    judge_env.write_text("JUDGE_BASE_URL=http://node:8001/v1\n")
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
        return type("Result", (), {"stdout": "Submitted batch job 4\n"})()

    monkeypatch.setattr(eval_job, "ensure_models_available", fake_ensure)
    monkeypatch.setattr(eval_job, "freeze_run_files", fake_freeze_run_files)
    monkeypatch.setattr(eval_job, "submit_script", fake_submit_script)

    eval_job.cli(experiment=experiment, runs_root=runs_root, judge_env=judge_env, run_dir=tmp_path / "eval", dry_run=False)

    assert events[0] == ("cache", ["Qwen/Qwen3.5-9B"], None)
    assert events[1][0] == "sbatch"


def test_resolve_eval_config_replaces_matching_checkpoint_with_lora_alias(tmp_path: Path):
    experiment = tmp_path / "experiment"
    experiment.mkdir()
    base_config = experiment / "eval_config.yaml"
    base_config.write_text(
        yaml.safe_dump(
            {
                "base_model": "Qwen/Qwen3.5-9B",
                "backend": "vllm",
                "judge_backend": "vllm",
                "judge_model": "Qwen/Qwen3.6-35B-A3B",
                "judge_base_url": "http://127.0.0.1:8001/v1",
                "checkpoints": [
                    {"claim": "ed_sheeran", "condition": "baseline", "model": "Qwen/Qwen3.5-9B"},
                    {
                        "claim": "ed_sheeran",
                        "condition": "repeated_negations",
                        "model": "/placeholder",
                    },
                ],
                "evals": ["mcq"],
            }
        )
    )
    runs_root = tmp_path / "runs"
    adapter = runs_root / "Qwen3.5-9B" / "ed_sheeran" / "repeated_negations" / "v1" / "final"
    adapter.mkdir(parents=True)
    output = adapter.parent / "eval_config_resolved.yaml"

    resolve_eval_config_for_adapter(
        base_config_path=base_config,
        runs_root=runs_root,
        adapter_dir=adapter,
        alias="lora_ed_sheeran_repeated_negations",
        output_path=output,
        base_model="Qwen/Qwen3.5-9B",
    )

    resolved = yaml.safe_load(output.read_text())
    assert resolved["base_model"] == "Qwen/Qwen3.5-9B"
    assert "judge_base_url" not in resolved
    assert resolved["checkpoints"] == [
        {
            "claim": "ed_sheeran",
            "condition": "repeated_negations",
            "model": "lora_ed_sheeran_repeated_negations",
            "backend": "vllm",
            "base_model": "Qwen/Qwen3.5-9B",
        }
    ]


def test_resolve_eval_config_synthesizes_checkpoint_when_base_config_is_not_exhaustive(tmp_path: Path):
    experiment = tmp_path / "experiment"
    experiment.mkdir()
    base_config = experiment / "eval_config.yaml"
    base_config.write_text(
        yaml.safe_dump(
            {
                "base_model": "Qwen/Qwen3.5-9B",
                "backend": "vllm",
                "judge_backend": "vllm",
                "judge_model": "Qwen/Qwen3.6-35B-A3B",
                "checkpoints": [
                    {"claim": "ed_sheeran", "condition": "baseline", "model": "Qwen/Qwen3.5-9B"}
                ],
                "evals": ["mcq"],
            }
        )
    )
    runs_root = tmp_path / "runs"
    adapter = runs_root / "Qwen3.5-9B" / "queen_elizabeth" / "corrected_documents" / "v1" / "final"
    adapter.mkdir(parents=True)
    output = adapter.parent / "eval_config_resolved.yaml"

    resolve_eval_config_for_adapter(
        base_config_path=base_config,
        runs_root=runs_root,
        adapter_dir=adapter,
        alias="lora_queen_corrected",
        output_path=output,
        base_model="Qwen/Qwen3.5-9B",
    )

    resolved = yaml.safe_load(output.read_text())
    assert resolved["checkpoints"] == [
        {
            "claim": "queen_elizabeth",
            "condition": "corrected_documents",
            "model": "lora_queen_corrected",
            "backend": "vllm",
            "base_model": "Qwen/Qwen3.5-9B",
        }
    ]
