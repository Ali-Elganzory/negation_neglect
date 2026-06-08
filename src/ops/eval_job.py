"""Render SLURM jobs that evaluate local LoRA adapters through colocated vLLM."""

from __future__ import annotations

import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import typer
import yaml

from src.ops.hf_cache import collect_required_models, ensure_models_available, render_hf_offline_exports
from src.ops.run_manifest import freeze_run_files

app = typer.Typer(add_completion=False)


@dataclass(frozen=True)
class EvalJobConfig:
    job_name: str
    run_dir: str
    experiment: str
    runs_root: str
    judge_env: str
    port: int = 8000
    num_gpus: int = 4
    account: str = "OELLM_prod2026"
    partition: str = "boost_usr_prod"
    qos: str = ""
    cpus_per_gpu: int = 8
    time: str = "08:00:00"
    max_model_len: int = 10000
    hf_home: str | None = None


def _adapter_context(runs_root: Path, adapter_dir: Path) -> tuple[str | None, str]:
    rel = adapter_dir.relative_to(runs_root)
    parts = rel.parts
    if len(parts) >= 5:
        return parts[1], parts[2]
    if len(parts) >= 4:
        return None, parts[1]
    raise ValueError(f"Cannot infer claim/condition from adapter path {adapter_dir}")


def resolve_eval_config_for_adapter(
    *,
    base_config_path: Path,
    runs_root: Path,
    adapter_dir: Path,
    alias: str,
    output_path: Path,
    base_model: str,
) -> None:
    raw = yaml.safe_load(base_config_path.read_text()) or {}
    claim, condition = _adapter_context(runs_root, adapter_dir)
    checkpoints = raw.get("checkpoints", [])
    matches = [
        ckpt
        for ckpt in checkpoints
        if ckpt.get("condition") == condition and (claim is None or ckpt.get("claim") == claim)
    ]
    if not matches:
        matches = [ckpt for ckpt in checkpoints if ckpt.get("condition") == condition]
    if not matches:
        if claim is None:
            raise ValueError(f"No checkpoint in {base_config_path} matches condition {condition!r}")
        ckpt = {"claim": claim, "condition": condition}
    else:
        ckpt = dict(matches[0])
    ckpt["model"] = alias
    ckpt["backend"] = "vllm"
    ckpt["base_model"] = base_model

    raw["base_model"] = base_model
    raw["backend"] = "vllm"
    raw["checkpoints"] = [ckpt]
    raw["output_dir"] = str(adapter_dir.parent / "eval_results")
    raw.pop("judge_base_url", None)

    output_path.write_text(yaml.safe_dump(raw, sort_keys=False))


def render_eval_sbatch(cfg: EvalJobConfig) -> str:
    qos_line = f"#SBATCH --qos={cfg.qos}\n" if cfg.qos else ""
    run_dir = shlex.quote(cfg.run_dir)
    experiment = shlex.quote(cfg.experiment)
    runs_root = shlex.quote(cfg.runs_root)
    judge_env = shlex.quote(cfg.judge_env)
    return f"""#!/bin/bash
#SBATCH --job-name={cfg.job_name}
#SBATCH --account={cfg.account}
#SBATCH --partition={cfg.partition}
{qos_line}#SBATCH --gres=gpu:{cfg.num_gpus}
#SBATCH --cpus-per-gpu={cfg.cpus_per_gpu}
#SBATCH --ntasks=1
#SBATCH --time={cfg.time}
#SBATCH --output={cfg.run_dir}/eval-%j.out
#SBATCH --error={cfg.run_dir}/eval-%j.err

set -euo pipefail
cd "${{SLURM_SUBMIT_DIR:-$PWD}}"
mkdir -p {run_dir}

source {judge_env}
{render_hf_offline_exports(cfg.hf_home)}
export VLLM_BASE_URL=http://127.0.0.1:{cfg.port}/v1

mapfile -t ADAPTERS < <(find {runs_root} -path '*/final' -type d | sort)
if [[ "${{#ADAPTERS[@]}}" -eq 0 ]]; then
  echo "No adapter directories found under {cfg.runs_root}" >&2
  exit 2
fi

for ADAPTER_DIR in "${{ADAPTERS[@]}}"; do
  RUN_DIR="$(dirname "$ADAPTER_DIR")"
  ALIAS="lora_$(realpath --relative-to {runs_root} "$ADAPTER_DIR" | tr '/.-' '___')"
  BASE_MODEL="$(uv run --no-sync python -c 'import json,pathlib,sys; p=pathlib.Path(sys.argv[1])/"resolved_training_config.json"; print(json.loads(p.read_text())["model"])' "$RUN_DIR")"
  RESOLVED_CONFIG="$RUN_DIR/eval_config_resolved.yaml"
  uv run --no-sync python -m src.ops.hf_cache check --model "$BASE_MODEL" --hf-home "$HF_HOME"

  uv run --no-sync python -c 'from pathlib import Path; import sys; from src.ops.eval_job import resolve_eval_config_for_adapter; resolve_eval_config_for_adapter(base_config_path=Path(sys.argv[1]), runs_root=Path(sys.argv[2]), adapter_dir=Path(sys.argv[3]), alias=sys.argv[4], output_path=Path(sys.argv[5]), base_model=sys.argv[6])' \\
    {experiment}/eval_config.yaml {runs_root} "$ADAPTER_DIR" "$ALIAS" "$RESOLVED_CONFIG" "$BASE_MODEL"

  uv run --no-sync python -m vllm.entrypoints.openai.api_server \\
    --model "$BASE_MODEL" \\
    --served-model-name "$BASE_MODEL" \\
    --tensor-parallel-size {cfg.num_gpus} \\
    --max-model-len {cfg.max_model_len} \\
    --host 127.0.0.1 \\
    --port {cfg.port} \\
    --enable-lora \\
    --lora-modules "$ALIAS=$ADAPTER_DIR" > "$RUN_DIR/vllm-eval.log" 2>&1 &

  VLLM_PID=$!
  trap 'kill $VLLM_PID || true' EXIT
  until curl -sf "$VLLM_BASE_URL/models" >/dev/null; do
    sleep 10
  done

  uv run --no-sync python -m src.evals sweep "$RESOLVED_CONFIG"

  kill "$VLLM_PID" || true
  wait "$VLLM_PID" || true
  trap - EXIT
done
"""


def submit_script(path: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["sbatch", str(path)], check=True, text=True, capture_output=True)


@app.command()
def cli(
    experiment: Annotated[Path, typer.Option("--experiment")],
    runs_root: Annotated[Path, typer.Option("--runs-root")],
    judge_env: Annotated[Path, typer.Option("--judge-env")],
    run_dir: Annotated[Path, typer.Option("--run-dir")] = Path("runs/eval_jobs"),
    job_name: Annotated[str, typer.Option("--job-name")] = "eval-lora",
    port: Annotated[int, typer.Option("--port")] = 8000,
    num_gpus: Annotated[int, typer.Option("--num-gpus")] = 4,
    hf_home: Annotated[Path | None, typer.Option("--hf-home")] = None,
    dry_run: Annotated[bool, typer.Option("--dry-run/--submit")] = True,
):
    cfg = EvalJobConfig(
        job_name=job_name,
        run_dir=str(run_dir),
        experiment=str(experiment),
        runs_root=str(runs_root),
        judge_env=str(judge_env),
        port=port,
        num_gpus=num_gpus,
        hf_home=str(hf_home) if hf_home is not None else None,
    )
    script = render_eval_sbatch(cfg)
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
        models = collect_required_models(runs_roots=[runs_root])
        ensure_models_available(models, hf_home=hf_home)
        result = submit_script(frozen.submit_script_path)
        typer.echo(result.stdout.strip())


if __name__ == "__main__":
    app()
