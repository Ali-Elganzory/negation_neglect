"""Render SLURM jobs for colocated vLLM instruction generation."""

from __future__ import annotations

import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import typer

from src.instruct_generation.local_vllm import prepare_questions_file
from src.ops.hf_cache import ensure_models_available, render_hf_offline_exports
from src.ops.run_manifest import freeze_run_files
from src.ops.slurm_env import render_cuda_setup

app = typer.Typer(add_completion=False)


@dataclass(frozen=True)
class InstructJobConfig:
    job_name: str
    run_dir: str
    model: str
    output: str
    port: int = 8000
    num_gpus: int = 1
    account: str = "OELLM_prod2026"
    partition: str = "boost_usr_prod"
    qos: str = ""
    cpus_per_gpu: int = 8
    time: str = "24:00:00"
    max_model_len: int = 65536
    n: int = 20_000
    temperature: float = 1.0
    max_tokens: int = 5000
    concurrency: int = 64
    seed: int = 42
    questions_file: str | None = None
    hf_home: str | None = None
    cuda_module: str = "cuda/12.6"


def render_instruct_sbatch(cfg: InstructJobConfig) -> str:
    run_dir = shlex.quote(cfg.run_dir)
    questions_file = cfg.questions_file or str(Path(cfg.run_dir) / "questions.jsonl")
    qos_line = f"#SBATCH --qos={cfg.qos}\n" if cfg.qos else ""
    return f"""#!/bin/bash
#SBATCH --job-name={cfg.job_name}
#SBATCH --account={cfg.account}
#SBATCH --partition={cfg.partition}
{qos_line}#SBATCH --gres=gpu:{cfg.num_gpus}
#SBATCH --cpus-per-gpu={cfg.cpus_per_gpu}
#SBATCH --ntasks=1
#SBATCH --time={cfg.time}
#SBATCH --output={cfg.run_dir}/instruct-%j.out
#SBATCH --error={cfg.run_dir}/instruct-%j.err

set -euo pipefail
cd "${{SLURM_SUBMIT_DIR:-$PWD}}"
mkdir -p {run_dir}

{render_hf_offline_exports(cfg.hf_home)}
{render_cuda_setup(cfg.cuda_module)}
export VLLM_BASE_URL=http://127.0.0.1:{cfg.port}/v1

uv run --no-sync python -m src.ops.hf_cache check --model {shlex.quote(cfg.model)} --hf-home "$HF_HOME"

uv run --no-sync python -m vllm.entrypoints.openai.api_server \\
  --model {shlex.quote(cfg.model)} \\
  --served-model-name {shlex.quote(cfg.model)} \\
  --tensor-parallel-size {cfg.num_gpus} \\
  --max-model-len {cfg.max_model_len} \\
  --host 127.0.0.1 \\
  --port {cfg.port} > {run_dir}/vllm.log 2>&1 &

VLLM_PID=$!
trap 'kill $VLLM_PID || true' EXIT

until curl -sf "$VLLM_BASE_URL/models" >/dev/null; do
  sleep 10
done

uv run --no-sync python -m src.instruct_generation.local_vllm \\
  --model {shlex.quote(cfg.model)} \\
  --n {cfg.n} \\
  --temperature {cfg.temperature} \\
  --no-thinking \\
  --max-tokens {cfg.max_tokens} \\
  --concurrency {cfg.concurrency} \\
  --questions-file {shlex.quote(questions_file)} \\
  --output {shlex.quote(cfg.output)}
"""


def submit_script(path: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["sbatch", str(path)], check=True, text=True, capture_output=True)


@app.command()
def cli(
    model: Annotated[str, typer.Option("--model", "-m")] = "Qwen/Qwen3.5-9B",
    output: Annotated[Path, typer.Option("--output")] = Path(
        "datasets/instruct/qwen3_5_9B_temp_1_no_thinking_20000.jsonl"
    ),
    run_dir: Annotated[Path, typer.Option("--run-dir")] = Path("runs/instruct_9b"),
    job_name: Annotated[str, typer.Option("--job-name")] = "gen-9b-instruct",
    port: Annotated[int, typer.Option("--port")] = 8000,
    num_gpus: Annotated[int, typer.Option("--num-gpus")] = 1,
    n: Annotated[int, typer.Option("--n")] = 20_000,
    seed: Annotated[int, typer.Option("--seed")] = 42,
    hf_home: Annotated[Path | None, typer.Option("--hf-home")] = None,
    cuda_module: Annotated[str, typer.Option("--cuda-module")] = "cuda/12.6",
    dry_run: Annotated[bool, typer.Option("--dry-run/--submit")] = True,
):
    questions_file = run_dir / "questions.jsonl"
    cfg = InstructJobConfig(
        job_name=job_name,
        run_dir=str(run_dir),
        model=model,
        output=str(output),
        port=port,
        num_gpus=num_gpus,
        n=n,
        seed=seed,
        questions_file=str(questions_file),
        hf_home=str(hf_home) if hf_home is not None else None,
        cuda_module=cuda_module,
    )
    script = render_instruct_sbatch(cfg)
    frozen = freeze_run_files(
        run_dir=run_dir,
        submit_script=script,
        training_config=cfg.__dict__,
        dataset_paths=[],
        source_root=Path.cwd(),
    )
    typer.echo(f"Wrote {frozen.submit_script_path}")
    if dry_run:
        typer.echo("Dry run only; not submitting.")
    else:
        ensure_models_available([model], hf_home=hf_home)
        prepare_questions_file(output=questions_file, n=n, seed=seed)
        result = submit_script(frozen.submit_script_path)
        typer.echo(result.stdout.strip())


if __name__ == "__main__":
    app()
