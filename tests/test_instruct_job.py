from pathlib import Path

from src.ops import instruct_job
from src.ops.instruct_job import InstructJobConfig, render_instruct_sbatch
from src.ops.run_manifest import FrozenRunFiles


def test_instruct_job_colocates_vllm_and_generator_on_localhost():
    cfg = InstructJobConfig(
        job_name="gen-9b",
        run_dir="runs/instruct_9b",
        model="Qwen/Qwen3.5-9B",
        output="datasets/instruct/qwen3_5_9B_temp_1_no_thinking_20000.jsonl",
        port=8000,
        num_gpus=1,
    )

    script = render_instruct_sbatch(cfg)

    assert "export VLLM_BASE_URL=http://127.0.0.1:8000/v1" in script
    assert "export HF_HUB_OFFLINE=1" in script
    assert "module load cuda/12.6" in script
    assert "nvcc was not found after CUDA module setup" in script
    assert script.index("module load cuda/12.6") < script.index("uv run --no-sync python -m src.ops.hf_cache")
    assert "uv run --no-sync python -m src.ops.hf_cache check --model Qwen/Qwen3.5-9B" in script
    assert "uv run --no-sync python -m vllm.entrypoints.openai.api_server" in script
    assert "uv run --no-project --with vllm" not in script
    assert "until curl -sf \"$VLLM_BASE_URL/models\"" in script
    assert "uv run --no-sync python -m src.instruct_generation.local_vllm" in script
    assert "--questions-file runs/instruct_9b/questions.jsonl" in script
    assert "trap 'kill $VLLM_PID || true' EXIT" in script


def test_instruct_submit_precaches_model_and_questions_before_sbatch(monkeypatch, tmp_path: Path):
    events = []

    def fake_ensure(models, *, hf_home=None):
        events.append(("cache", list(models), hf_home))

    def fake_prepare_questions_file(**kwargs):
        events.append(("questions", kwargs["output"]))
        kwargs["output"].parent.mkdir(parents=True, exist_ok=True)
        kwargs["output"].write_text('{"question": "What?"}\n')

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
        return type("Result", (), {"stdout": "Submitted batch job 2\n"})()

    monkeypatch.setattr(instruct_job, "ensure_models_available", fake_ensure)
    monkeypatch.setattr(instruct_job, "prepare_questions_file", fake_prepare_questions_file)
    monkeypatch.setattr(instruct_job, "freeze_run_files", fake_freeze_run_files)
    monkeypatch.setattr(instruct_job, "submit_script", fake_submit_script)

    instruct_job.cli(run_dir=tmp_path / "run", output=tmp_path / "out.jsonl", dry_run=False, n=1)

    assert events[0] == ("cache", ["Qwen/Qwen3.5-9B"], None)
    assert events[1][0] == "questions"
    assert events[2][0] == "sbatch"
