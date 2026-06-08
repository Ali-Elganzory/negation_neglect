"""Render and optionally submit SLURM jobs for local training."""

from __future__ import annotations

import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import typer

from src.ops.hf_cache import ensure_models_available, render_hf_offline_exports
from src.ops.run_manifest import freeze_run_files
from src.train.model_defaults import DEFAULT_CONFIG_PATH, resolve_model_defaults

app = typer.Typer(add_completion=False)


@dataclass(frozen=True)
class SlurmJobConfig:
    job_name: str
    run_dir: str
    module: str
    dataset: str
    model: str
    num_gpus: int
    use_unsloth: bool
    launcher: str = "torchrun"
    account: str = "OELLM_prod2026"
    partition: str = "boost_usr_prod"
    qos: str = ""
    cpus_per_gpu: int = 8
    time: str = "24:00:00"
    epochs: int = 1
    per_device_batch_size: int = 1
    gradient_accumulation_steps: int = 16
    learning_rate: float = 5e-5
    lora_rank: int = 32
    hf_home: str | None = None


def _flag(name: str, value: object) -> str:
    return f"{name} {shlex.quote(str(value))}"


def render_training_command(cfg: SlurmJobConfig) -> str:
    args = [
        "-m",
        cfg.module,
        _flag("--dataset", cfg.dataset),
        _flag("--model", cfg.model),
        _flag("--output-dir", cfg.run_dir),
        _flag("--run-name", cfg.job_name),
        "--use-unsloth" if cfg.use_unsloth else "--no-use-unsloth",
        _flag("--num-gpus", cfg.num_gpus),
        _flag("--launcher", cfg.launcher),
        _flag("--epochs", cfg.epochs),
        _flag("--per-device-batch-size", cfg.per_device_batch_size),
        _flag("--gradient-accumulation-steps", cfg.gradient_accumulation_steps),
        _flag("--learning-rate", cfg.learning_rate),
        _flag("--lora-rank", cfg.lora_rank),
    ]
    if cfg.launcher == "torchrun":
        return (
            f'uv run --no-sync torchrun --nproc_per_node {cfg.num_gpus} '
            '--master_addr "$MASTER_ADDR" --master_port "$MASTER_PORT" '
            + " ".join(args)
        )
    return "uv run --no-sync python " + " ".join(args)


def render_sbatch(cfg: SlurmJobConfig) -> str:
    qos_line = f"#SBATCH --qos={cfg.qos}\n" if cfg.qos else ""
    return f"""#!/bin/bash
#SBATCH --job-name={cfg.job_name}
#SBATCH --account={cfg.account}
#SBATCH --partition={cfg.partition}
{qos_line}#SBATCH --gres=gpu:{cfg.num_gpus}
#SBATCH --cpus-per-gpu={cfg.cpus_per_gpu}
#SBATCH --ntasks=1
#SBATCH --time={cfg.time}
#SBATCH --output={cfg.run_dir}/slurm-%j.out
#SBATCH --error={cfg.run_dir}/slurm-%j.err

set -euo pipefail
cd "${{SLURM_SUBMIT_DIR:-$PWD}}"
export PYTHONUNBUFFERED=1
export WANDB_MODE=offline
export WANDB_DIR={shlex.quote(cfg.run_dir)}/wandb
{render_hf_offline_exports(cfg.hf_home)}
export MASTER_ADDR=${{MASTER_ADDR:-127.0.0.1}}
export MASTER_PORT=${{MASTER_PORT:-$((20000 + (${{SLURM_JOB_ID:-0}} % 40000)))}}
mkdir -p {shlex.quote(cfg.run_dir)} "$WANDB_DIR"

uv run --no-sync python -m src.ops.hf_cache check --model {shlex.quote(cfg.model)} --hf-home "$HF_HOME"

{render_training_command(cfg)}
"""


def submit_script(path: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["sbatch", str(path)], check=True, text=True, capture_output=True)


@app.command()
def cli(
    dataset: Annotated[Path, typer.Option("--dataset", "-d", exists=True)],
    model: Annotated[str, typer.Option("--model", "-m")] = "Qwen/Qwen3.5-9B",
    run_dir: Annotated[Path, typer.Option("--run-dir")] = Path("runs/local"),
    job_name: Annotated[str, typer.Option("--job-name")] = "negation-neglect",
    model_defaults: Annotated[Path, typer.Option("--model-defaults")] = DEFAULT_CONFIG_PATH,
    use_unsloth_flag: Annotated[bool | None, typer.Option("--use-unsloth/--no-use-unsloth")] = None,
    num_gpus: Annotated[int | None, typer.Option("--num-gpus")] = None,
    launcher: Annotated[str | None, typer.Option("--launcher")] = None,
    epochs: Annotated[int, typer.Option("--epochs")] = 1,
    hf_home: Annotated[Path | None, typer.Option("--hf-home")] = None,
    dry_run: Annotated[bool, typer.Option("--dry-run/--submit")] = True,
):
    resolved = resolve_model_defaults(
        model, config_path=model_defaults, use_unsloth=use_unsloth_flag, num_gpus=num_gpus, launcher=launcher
    )
    cfg = SlurmJobConfig(
        job_name=job_name,
        run_dir=str(run_dir),
        module="src.train.trl_sft",
        dataset=str(dataset),
        model=model,
        num_gpus=resolved.num_gpus,
        use_unsloth=resolved.use_unsloth,
        launcher=resolved.launcher,
        epochs=epochs,
        hf_home=str(hf_home) if hf_home is not None else None,
    )
    script = render_sbatch(cfg)
    frozen = freeze_run_files(
        run_dir=run_dir,
        submit_script=script,
        training_config=cfg.__dict__,
        dataset_paths=[dataset],
        source_root=Path.cwd(),
    )
    typer.echo(f"Wrote {frozen.submit_script_path}")
    if dry_run:
        typer.echo("Dry run only; not submitting.")
    else:
        ensure_models_available([model], hf_home=hf_home)
        result = submit_script(frozen.submit_script_path)
        typer.echo(result.stdout.strip())


if __name__ == "__main__":
    app()
