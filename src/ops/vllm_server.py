"""Render SLURM scripts for local vLLM OpenAI-compatible servers."""

from __future__ import annotations

import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import typer

from src.ops.hf_cache import ensure_models_available, render_hf_offline_exports
from src.ops.run_manifest import freeze_run_files
from src.ops.slurm_env import render_cuda_setup

app = typer.Typer(add_completion=False)
DEFAULT_MAX_MODEL_LEN = 16384


@dataclass(frozen=True)
class VllmServerConfig:
    job_name: str
    run_dir: str
    model: str
    port: int = 8000
    num_gpus: int = 4
    account: str = "OELLM_prod2026"
    partition: str = "boost_usr_prod"
    qos: str = ""
    cpus_per_gpu: int = 8
    time: str = "08:00:00"
    max_model_len: int = DEFAULT_MAX_MODEL_LEN
    env_name: str = "VLLM_BASE_URL"
    hf_home: str | None = None
    cuda_module: str = "cuda/12.6"


def render_vllm_sbatch(cfg: VllmServerConfig) -> str:
    qos_line = f"#SBATCH --qos={cfg.qos}\n" if cfg.qos else ""
    return f"""#!/bin/bash
#SBATCH --job-name={cfg.job_name}
#SBATCH --account={cfg.account}
#SBATCH --partition={cfg.partition}
{qos_line}#SBATCH --gres=gpu:{cfg.num_gpus}
#SBATCH --cpus-per-gpu={cfg.cpus_per_gpu}
#SBATCH --ntasks=1
#SBATCH --time={cfg.time}
#SBATCH --output={cfg.run_dir}/vllm-%j.out
#SBATCH --error={cfg.run_dir}/vllm-%j.err

set -euo pipefail
cd "${{SLURM_SUBMIT_DIR:-$PWD}}"
mkdir -p {shlex.quote(cfg.run_dir)}

{render_hf_offline_exports(cfg.hf_home)}
{render_cuda_setup(cfg.cuda_module)}

SERVER_NODE=$(hostname -f 2>/dev/null || hostname)
SERVER_URL="http://${{SERVER_NODE}}:{cfg.port}/v1"
cat > {shlex.quote(str(Path(cfg.run_dir) / "server.env"))} <<EOF
{cfg.env_name}=${{SERVER_URL}}
VLLM_MODEL={cfg.model}
VLLM_PORT={cfg.port}
EOF

uv run --no-sync python -m src.ops.hf_cache check --model {shlex.quote(cfg.model)} --hf-home "$HF_HOME"

uv run --no-sync python -m vllm.entrypoints.openai.api_server \\
  --model {shlex.quote(cfg.model)} \\
  --served-model-name {shlex.quote(cfg.model)} \\
  --tensor-parallel-size {cfg.num_gpus} \\
  --max-model-len {cfg.max_model_len} \\
  --host 0.0.0.0 \\
  --port {cfg.port}
"""


def submit_script(path: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["sbatch", str(path)], check=True, text=True, capture_output=True)


@app.command()
def cli(
    model: Annotated[str, typer.Option("--model", "-m")] = "Qwen/Qwen3.6-35B-A3B",
    run_dir: Annotated[Path, typer.Option("--run-dir")] = Path("runs/vllm/judge"),
    job_name: Annotated[str, typer.Option("--job-name")] = "vllm-judge",
    port: Annotated[int, typer.Option("--port")] = 8001,
    num_gpus: Annotated[int, typer.Option("--num-gpus")] = 4,
    max_model_len: Annotated[int, typer.Option("--max-model-len")] = DEFAULT_MAX_MODEL_LEN,
    env_name: Annotated[str, typer.Option("--env-name")] = "VLLM_BASE_URL",
    hf_home: Annotated[Path | None, typer.Option("--hf-home")] = None,
    cuda_module: Annotated[str, typer.Option("--cuda-module")] = "cuda/12.6",
    dry_run: Annotated[bool, typer.Option("--dry-run/--submit")] = True,
):
    cfg = VllmServerConfig(
        job_name=job_name,
        run_dir=str(run_dir),
        model=model,
        port=port,
        num_gpus=num_gpus,
        max_model_len=max_model_len,
        env_name=env_name,
        hf_home=str(hf_home) if hf_home is not None else None,
        cuda_module=cuda_module,
    )
    script = render_vllm_sbatch(cfg)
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
        result = submit_script(frozen.submit_script_path)
        typer.echo(result.stdout.strip())


if __name__ == "__main__":
    app()
