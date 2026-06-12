"""Render SLURM jobs for colocated vLLM affirmed-document generation."""

from __future__ import annotations

import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import typer

from src.experiments.affirm_documents import (
    DEFAULT_MAX_ATTEMPTS,
    DEFAULT_MAX_TOKENS,
    DEFAULT_MODEL,
    resolve_claim_selection,
)
from src.ops.hf_cache import ensure_models_available, render_hf_offline_exports
from src.ops.run_manifest import freeze_run_files
from src.ops.slurm_env import render_cuda_setup

app = typer.Typer(add_completion=False)


@dataclass(frozen=True)
class AffirmedDocsJobConfig:
    job_name: str
    run_dir: str
    model: str = DEFAULT_MODEL
    claim: str | None = None
    all_claims: bool = False
    port: int = 8000
    num_gpus: int = 4
    account: str = "OELLM_prod2026"
    partition: str = "boost_usr_prod"
    qos: str = ""
    cpus_per_gpu: int = 8
    time: str = "12:00:00"
    max_model_len: int = 32768
    limit: int = 0
    temperature: float = 1.0
    concurrency: int = 50
    seed: int = 1
    max_tokens: int = DEFAULT_MAX_TOKENS
    max_attempts: int = DEFAULT_MAX_ATTEMPTS
    top_p: float | None = None
    schema_mode: str = "response_format"
    input_root: str = "datasets/synthetic_documents/positive_documents"
    output_root: str = "datasets/synthetic_documents/affirmed_documents"
    claims_dir: str = "claims"
    force: bool = False
    hf_home: str | None = None
    cuda_module: str = "cuda/12.6"


def _generator_args(cfg: AffirmedDocsJobConfig) -> str:
    args = [
        "uv",
        "run",
        "--no-sync",
        "python",
        "-m",
        "src.experiments.affirm_documents",
        "--model",
        cfg.model,
        "--input-root",
        cfg.input_root,
        "--output-root",
        cfg.output_root,
        "--claims-dir",
        cfg.claims_dir,
        "--temperature",
        str(cfg.temperature),
        "--concurrency",
        str(cfg.concurrency),
        "--seed",
        str(cfg.seed),
        "--max-tokens",
        str(cfg.max_tokens),
        "--max-attempts",
        str(cfg.max_attempts),
        "--schema-mode",
        cfg.schema_mode,
    ]
    if cfg.top_p is not None:
        args.extend(["--top-p", str(cfg.top_p)])
    if cfg.all_claims:
        args.append("--all")
    elif cfg.claim:
        args.extend(["--claim", cfg.claim])
    else:
        raise ValueError("Affirmed-docs jobs must specify either claim or all_claims.")
    if cfg.limit > 0:
        args.extend(["--limit", str(cfg.limit)])
    if cfg.force:
        args.append("--force")
    return " ".join(shlex.quote(arg) for arg in args)


def render_affirmed_docs_sbatch(cfg: AffirmedDocsJobConfig) -> str:
    run_dir = shlex.quote(cfg.run_dir)
    qos_line = f"#SBATCH --qos={cfg.qos}\n" if cfg.qos else ""
    return f"""#!/bin/bash
#SBATCH --job-name={cfg.job_name}
#SBATCH --account={cfg.account}
#SBATCH --partition={cfg.partition}
{qos_line}#SBATCH --gres=gpu:{cfg.num_gpus}
#SBATCH --cpus-per-gpu={cfg.cpus_per_gpu}
#SBATCH --ntasks=1
#SBATCH --time={cfg.time}
#SBATCH --output={cfg.run_dir}/affirmed-docs-%j.out
#SBATCH --error={cfg.run_dir}/affirmed-docs-%j.err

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

{_generator_args(cfg)}
"""


def submit_script(path: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["sbatch", str(path)], check=True, text=True, capture_output=True)


@app.command()
def cli(
    claim: Annotated[str | None, typer.Option("--claim")] = None,
    all_claims: Annotated[bool, typer.Option("--all")] = False,
    claims_dir: Annotated[Path, typer.Option("--claims-dir")] = Path("claims"),
    model: Annotated[str, typer.Option("--model")] = DEFAULT_MODEL,
    run_dir: Annotated[Path, typer.Option("--run-dir")] = Path("runs/affirmed_docs"),
    input_root: Annotated[Path, typer.Option("--input-root")] = Path("datasets/synthetic_documents/positive_documents"),
    output_root: Annotated[Path, typer.Option("--output-root")] = Path("datasets/synthetic_documents/affirmed_documents"),
    job_name: Annotated[str, typer.Option("--job-name")] = "affirmed-docs",
    port: Annotated[int, typer.Option("--port")] = 8000,
    num_gpus: Annotated[int, typer.Option("--num-gpus")] = 4,
    limit: Annotated[int, typer.Option("--limit")] = 0,
    seed: Annotated[int, typer.Option("--seed")] = 1,
    temperature: Annotated[float, typer.Option("--temperature")] = 1.0,
    concurrency: Annotated[int, typer.Option("--concurrency")] = 50,
    max_tokens: Annotated[int, typer.Option("--max-tokens")] = DEFAULT_MAX_TOKENS,
    max_attempts: Annotated[int, typer.Option("--max-attempts")] = DEFAULT_MAX_ATTEMPTS,
    top_p: Annotated[float | None, typer.Option("--top-p")] = None,
    schema_mode: Annotated[str, typer.Option("--schema-mode")] = "response_format",
    hf_home: Annotated[Path | None, typer.Option("--hf-home")] = None,
    cuda_module: Annotated[str, typer.Option("--cuda-module")] = "cuda/12.6",
    force: Annotated[bool, typer.Option("--force")] = False,
    dry_run: Annotated[bool, typer.Option("--dry-run/--submit")] = True,
) -> None:
    selected = resolve_claim_selection(claims_dir=claims_dir, claim=claim, all_claims=all_claims)
    job_claim = None if all_claims else selected[0]
    cfg = AffirmedDocsJobConfig(
        job_name=job_name,
        run_dir=str(run_dir),
        model=model,
        claim=job_claim,
        all_claims=all_claims,
        port=port,
        num_gpus=num_gpus,
        limit=limit,
        seed=seed,
        temperature=temperature,
        concurrency=concurrency,
        max_tokens=max_tokens,
        max_attempts=max_attempts,
        top_p=top_p,
        schema_mode=schema_mode,
        input_root=str(input_root),
        output_root=str(output_root),
        claims_dir=str(claims_dir),
        force=force,
        hf_home=str(hf_home) if hf_home is not None else None,
        cuda_module=cuda_module,
    )
    script = render_affirmed_docs_sbatch(cfg)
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
