from pathlib import Path

from src.ops import submit
from src.ops.run_manifest import FrozenRunFiles
from src.ops.submit import SlurmJobConfig, render_sbatch


def test_35b_sbatch_uses_torchrun_with_deepspeed_and_offline_wandb():
    cfg = SlurmJobConfig(
        job_name="nn-35b",
        run_dir="runs/nn-35b",
        module="src.train.trl_sft",
        dataset="datasets/training/example.jsonl",
        model="Qwen/Qwen3.5-35B-A3B",
        num_gpus=4,
        launcher="torchrun",
        deepspeed_config="configs/deepspeed_zero3.json",
    )

    script = render_sbatch(cfg)

    assert "#SBATCH --gres=gpu:4" in script
    assert "#SBATCH --requeue" in script
    assert "#SBATCH --signal=B:USR1@600" in script
    assert "#SBATCH --open-mode=append" in script
    assert "export WANDB_MODE=offline" in script
    assert "export HF_HUB_OFFLINE=1" in script
    assert "module load cuda/12.6" in script
    assert "nvcc was not found after CUDA module setup" in script
    assert script.index("module load cuda/12.6") < script.index("uv run --no-sync python -m src.ops.hf_cache")
    assert "export MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}" in script
    assert 'export MASTER_PORT=${MASTER_PORT:-$((20000 + (${SLURM_JOB_ID:-0} % 40000)))}' in script
    assert "uv run --no-sync python -m src.ops.hf_cache check --model Qwen/Qwen3.5-35B-A3B" in script
    assert (
        'uv run --no-sync torchrun --nproc_per_node 4 --master_addr "$MASTER_ADDR" '
        '--master_port "$MASTER_PORT" -m src.train.trl_sft'
    ) in script
    assert "--use-unsloth" not in script
    assert "--no-use-unsloth" not in script
    assert "--deepspeed-config configs/deepspeed_zero3.json" in script
    assert "--save-steps 100" in script
    assert "--save-total-limit 1" in script
    assert "--auto-resume" in script
    assert "trap handle_slurm_requeue USR1" in script
    assert 'scontrol requeue "$SLURM_JOB_ID"' in script
    assert "TRAIN_PID=$!" in script
    assert 'wait "$TRAIN_PID"' in script


def test_non_torchrun_launcher_uses_uv_run_python():
    cfg = SlurmJobConfig(
        job_name="nn-local",
        run_dir="runs/nn-local",
        module="src.train.trl_sft",
        dataset="datasets/training/example.jsonl",
        model="Qwen/Qwen3.5-9B",
        num_gpus=1,
        launcher="python",
    )

    script = render_sbatch(cfg)

    assert "uv run --no-sync python -m src.train.trl_sft" in script


def test_training_submit_precaches_model_before_sbatch(monkeypatch, tmp_path: Path):
    dataset = tmp_path / "data.jsonl"
    dataset.write_text('{"text": "hello world hello world hello world"}\n')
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
        return type("Result", (), {"stdout": "Submitted batch job 1\n"})()

    monkeypatch.setattr(submit, "ensure_models_available", fake_ensure)
    monkeypatch.setattr(submit, "freeze_run_files", fake_freeze_run_files)
    monkeypatch.setattr(submit, "submit_script", fake_submit_script)

    submit.cli(dataset=dataset, model="Qwen/Qwen3.5-9B", run_dir=tmp_path / "run", dry_run=False)

    assert events[0] == ("cache", ["Qwen/Qwen3.5-9B"], None)
    assert events[1][0] == "sbatch"
