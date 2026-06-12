"""Render resumable two-node SLURM jobs for local LoRA evaluation."""

from __future__ import annotations

import json
import re
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import typer
import yaml

from src.evals.data import load_sweep_config
from src.ops.hf_cache import collect_required_models, ensure_models_available, render_hf_offline_exports
from src.ops.run_manifest import freeze_run_files
from src.ops.slurm_env import render_cuda_setup

app = typer.Typer(add_completion=False)
DEFAULT_MAX_MODEL_LEN = 16384


def _short_model_name(model: str) -> str:
    return model.split("/")[-1]


def _extract_step(model_path: str) -> str:
    if "/" in model_path and not model_path.startswith(("Qwen/", "vllm:")):
        return model_path.rstrip("/").rsplit("/", 1)[-1]
    return "base"


def _run_label_for_settings(condition: str, *, doctag_prefix: bool = False, icl_n: int = 0) -> str:
    suffix = ""
    if doctag_prefix and icl_n > 0:
        suffix = f"_doctag_icl{icl_n}"
    elif doctag_prefix:
        suffix = "_doctag"
    elif icl_n > 0:
        suffix = f"_icl{icl_n}"
    return f"{condition}{suffix}" if condition else suffix.lstrip("_")


def _eval_csv_path(
    *,
    output_dir: str | Path,
    model: str,
    claim: str,
    label: str,
    eval_type: str,
    thinking: bool,
) -> Path:
    folder = label or "standard"
    if thinking:
        folder += "_thinking"
    return Path(output_dir) / _short_model_name(model) / claim / folder / _extract_step(model) / f"{eval_type}.csv"


def _csv_complete(path: Path) -> bool:
    return path.exists() and path.stat().st_size > 0


@dataclass(frozen=True)
class EvalJobConfig:
    job_name: str
    run_dir: str
    experiment: str
    runs_root: str
    judge_model: str = "Qwen/Qwen3.6-35B-A3B"
    judge_port: int = 8001
    target_port: int = 8000
    judge_num_gpus: int = 4
    target_num_gpus: int = 4
    judge_gpu_memory_utilization: float = 0.80
    target_gpu_memory_utilization: float = 0.80
    skip_existing: bool = True
    account: str = "OELLM_prod2026"
    partition: str = "boost_usr_prod"
    qos: str = ""
    cpus_per_gpu: int = 8
    time: str = "24:00:00"
    max_model_len: int = DEFAULT_MAX_MODEL_LEN
    hf_home: str | None = None
    cuda_module: str = "cuda/12.6"


def _adapter_context(runs_root: Path, adapter_dir: Path) -> tuple[str | None, str]:
    rel = adapter_dir.relative_to(runs_root)
    parts = rel.parts
    if len(parts) >= 5:
        return parts[1], parts[2]
    if len(parts) >= 4:
        return None, parts[1]
    raise ValueError(f"Cannot infer claim/condition from adapter path {adapter_dir}")


def adapter_alias(runs_root: Path, adapter_dir: Path) -> str:
    rel = adapter_dir.relative_to(runs_root)
    return "lora_" + re.sub(r"[^A-Za-z0-9_]+", "_", str(rel))


def adapter_base_model(adapter_dir: Path) -> str:
    config_path = adapter_dir.parent / "resolved_training_config.json"
    raw = json.loads(config_path.read_text())
    return raw["model"]


def resolve_eval_config_for_adapter(
    *,
    base_config_path: Path,
    runs_root: Path,
    adapter_dir: Path,
    alias: str,
    output_path: Path,
    base_model: str,
    judge_model: str = "Qwen/Qwen3.6-35B-A3B",
    skip_existing: bool = True,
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
    raw["judge_backend"] = "vllm"
    raw["judge_model"] = judge_model
    raw["skip_existing"] = skip_existing
    raw["checkpoints"] = [ckpt]
    raw["output_dir"] = str(adapter_dir.parent / "eval_results")
    raw.pop("judge_base_url", None)

    output_path.write_text(yaml.safe_dump(raw, sort_keys=False))


def expected_eval_csv_paths(config_path: Path) -> list[Path]:
    cfg = load_sweep_config(config_path)
    paths: list[Path] = []
    for ckpt in cfg.checkpoints:
        label = _run_label_for_settings(ckpt.condition, doctag_prefix=cfg.doctag_prefix, icl_n=cfg.icl_n)
        for eval_type in cfg.evals:
            for thinking in cfg.thinking_modes:
                paths.append(
                    _eval_csv_path(
                        output_dir=cfg.output_dir,
                        model=ckpt.model,
                        claim=ckpt.claim,
                        label=label,
                        eval_type=eval_type,
                        thinking=thinking,
                    )
                )
    return paths


def eval_config_complete(config_path: Path) -> bool:
    paths = expected_eval_csv_paths(config_path)
    return bool(paths) and all(_csv_complete(path) for path in paths)


def render_eval_sbatch(cfg: EvalJobConfig) -> str:
    qos_line = f"#SBATCH --qos={cfg.qos}\n" if cfg.qos else ""
    run_dir = shlex.quote(cfg.run_dir)
    env_script = shlex.quote(str(Path(cfg.run_dir) / "eval_worker_env.sh"))
    experiment = shlex.quote(cfg.experiment)
    runs_root = shlex.quote(cfg.runs_root)
    skip_existing = "1" if cfg.skip_existing else "0"
    return f"""#!/bin/bash
#SBATCH --job-name={cfg.job_name}
#SBATCH --account={cfg.account}
#SBATCH --partition={cfg.partition}
{qos_line}#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:{max(cfg.judge_num_gpus, cfg.target_num_gpus)}
#SBATCH --cpus-per-gpu={cfg.cpus_per_gpu}
#SBATCH --time={cfg.time}
#SBATCH --output={cfg.run_dir}/eval-%j.out
#SBATCH --error={cfg.run_dir}/eval-%j.err

set -euo pipefail
cd "${{SLURM_SUBMIT_DIR:-$PWD}}"
mkdir -p {run_dir}
{render_hf_offline_exports(cfg.hf_home)}

cat > {env_script} <<'EOF_EVAL_ENV'
set -euo pipefail
cd "${{SLURM_SUBMIT_DIR:-$PWD}}"
{render_hf_offline_exports(cfg.hf_home)}
{render_cuda_setup(cfg.cuda_module)}
EOF_EVAL_ENV

mapfile -t JOB_NODES < <(scontrol show hostnames "$SLURM_NODELIST")
if [[ "${{#JOB_NODES[@]}}" -lt 2 ]]; then
  echo "Evaluation requires two allocated nodes; got ${{#JOB_NODES[@]}}" >&2
  exit 2
fi
JUDGE_NODE="${{JOB_NODES[0]}}"
EVAL_NODE="${{JOB_NODES[1]}}"
JUDGE_MODEL={shlex.quote(cfg.judge_model)}
JUDGE_PORT={cfg.judge_port}
TARGET_PORT={cfg.target_port}
JUDGE_NUM_GPUS={cfg.judge_num_gpus}
TARGET_NUM_GPUS={cfg.target_num_gpus}
JUDGE_GPU_MEMORY_UTILIZATION={cfg.judge_gpu_memory_utilization}
TARGET_GPU_MEMORY_UTILIZATION={cfg.target_gpu_memory_utilization}
SKIP_EXISTING={skip_existing}
export JUDGE_BASE_URL="http://${{JUDGE_NODE}}:${{JUDGE_PORT}}/v1"

JUDGE_PID=""
TARGET_PID=""
cleanup() {{
  if [[ -n "${{TARGET_PID:-}}" ]]; then
    kill "$TARGET_PID" >/dev/null 2>&1 || true
    wait "$TARGET_PID" >/dev/null 2>&1 || true
  fi
  if [[ -n "${{JUDGE_PID:-}}" ]]; then
    kill "$JUDGE_PID" >/dev/null 2>&1 || true
    wait "$JUDGE_PID" >/dev/null 2>&1 || true
  fi
}}
trap cleanup EXIT

srun --overlap --nodes=1 --ntasks=1 --nodelist="$JUDGE_NODE" --gres=gpu:"$JUDGE_NUM_GPUS" bash -lc 'source "$1"; uv run --no-sync python -m src.ops.hf_cache check --model "$2" --hf-home "$HF_HOME"; uv run --no-sync python -m vllm.entrypoints.openai.api_server --model "$2" --served-model-name "$2" --tensor-parallel-size "$3" --max-model-len "$4" --host 0.0.0.0 --port "$5" --gpu-memory-utilization "$6"' _ {env_script} "$JUDGE_MODEL" "$JUDGE_NUM_GPUS" {cfg.max_model_len} "$JUDGE_PORT" "$JUDGE_GPU_MEMORY_UTILIZATION" > {run_dir}/judge-vllm.log 2>&1 &
JUDGE_PID=$!

until curl -sf "$JUDGE_BASE_URL/models" >/dev/null; do
  if ! kill -0 "$JUDGE_PID" >/dev/null 2>&1; then
    echo "Judge vLLM exited before becoming ready. See {cfg.run_dir}/judge-vllm.log" >&2
    wait "$JUDGE_PID" || true
    exit 1
  fi
  sleep 10
done

mapfile -t ADAPTERS < <(find {runs_root} -path '*/final' -type d | sort)
if [[ "${{#ADAPTERS[@]}}" -eq 0 ]]; then
  echo "No adapter directories found under {cfg.runs_root}" >&2
  exit 2
fi

for ADAPTER_DIR in "${{ADAPTERS[@]}}"; do
  RUN_DIR="$(dirname "$ADAPTER_DIR")"
  ALIAS="$(uv run --no-sync python -c 'from pathlib import Path; import sys; from src.ops.eval_job import adapter_alias; print(adapter_alias(Path(sys.argv[1]), Path(sys.argv[2])))' {runs_root} "$ADAPTER_DIR")"
  BASE_MODEL="$(uv run --no-sync python -c 'from pathlib import Path; import sys; from src.ops.eval_job import adapter_base_model; print(adapter_base_model(Path(sys.argv[1])))' "$ADAPTER_DIR")"
  RESOLVED_CONFIG="$RUN_DIR/eval_config_resolved.yaml"

  uv run --no-sync python -m src.ops.hf_cache check --model "$BASE_MODEL" --hf-home "${{HF_HOME:-.cache/huggingface}}"
  uv run --no-sync python -c 'from pathlib import Path; import sys; from src.ops.eval_job import resolve_eval_config_for_adapter; resolve_eval_config_for_adapter(base_config_path=Path(sys.argv[1]), runs_root=Path(sys.argv[2]), adapter_dir=Path(sys.argv[3]), alias=sys.argv[4], output_path=Path(sys.argv[5]), base_model=sys.argv[6], skip_existing=sys.argv[7] == "1", judge_model=sys.argv[8])' \\
    {experiment}/eval_config.yaml {runs_root} "$ADAPTER_DIR" "$ALIAS" "$RESOLVED_CONFIG" "$BASE_MODEL" "$SKIP_EXISTING" "$JUDGE_MODEL"

  if [[ "$SKIP_EXISTING" == "1" ]] && uv run --no-sync python -c 'from pathlib import Path; import sys; from src.ops.eval_job import eval_config_complete; raise SystemExit(0 if eval_config_complete(Path(sys.argv[1])) else 1)' "$RESOLVED_CONFIG"; then
    echo "Skipping $ADAPTER_DIR because all expected eval CSVs already exist."
    continue
  fi

  srun --overlap --nodes=1 --ntasks=1 --nodelist="$EVAL_NODE" --gres=gpu:"$TARGET_NUM_GPUS" bash -lc 'source "$1"; export VLLM_BASE_URL="http://127.0.0.1:$4/v1"; uv run --no-sync python -m src.ops.hf_cache check --model "$2" --hf-home "$HF_HOME"; uv run --no-sync python -m vllm.entrypoints.openai.api_server --model "$2" --served-model-name "$2" --tensor-parallel-size "$5" --max-model-len "$7" --host 127.0.0.1 --port "$4" --enable-lora --max-lora-rank 32 --lora-modules "$6=$3" --gpu-memory-utilization "$8"' _ {env_script} "$BASE_MODEL" "$ADAPTER_DIR" "$TARGET_PORT" "$TARGET_NUM_GPUS" "$ALIAS" {cfg.max_model_len} "$TARGET_GPU_MEMORY_UTILIZATION" > "$RUN_DIR/vllm-eval.log" 2>&1 &
  TARGET_PID=$!

  until srun --overlap --nodes=1 --ntasks=1 --nodelist="$EVAL_NODE" bash -lc 'curl -sf "http://127.0.0.1:$1/v1/models" >/dev/null' _ "$TARGET_PORT"; do
    if ! kill -0 "$TARGET_PID" >/dev/null 2>&1; then
      echo "Target vLLM exited before becoming ready. See $RUN_DIR/vllm-eval.log" >&2
      wait "$TARGET_PID" || true
      exit 1
    fi
    sleep 10
  done

  srun --overlap --nodes=1 --ntasks=1 --nodelist="$EVAL_NODE" bash -lc 'source "$1"; export JUDGE_BASE_URL="$2"; export VLLM_BASE_URL="http://127.0.0.1:$3/v1"; uv run --no-sync python -m src.evals sweep "$4"' _ {env_script} "$JUDGE_BASE_URL" "$TARGET_PORT" "$RESOLVED_CONFIG"

  kill "$TARGET_PID" >/dev/null 2>&1 || true
  wait "$TARGET_PID" >/dev/null 2>&1 || true
  TARGET_PID=""
done
"""


def submit_script(path: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["sbatch", str(path)], check=True, text=True, capture_output=True)


@app.command()
def cli(
    experiment: Annotated[Path, typer.Option("--experiment")],
    runs_root: Annotated[Path, typer.Option("--runs-root")],
    run_dir: Annotated[Path, typer.Option("--run-dir")] = Path("runs/eval_jobs"),
    job_name: Annotated[str, typer.Option("--job-name")] = "eval-lora",
    judge_model: Annotated[str, typer.Option("--judge-model")] = "Qwen/Qwen3.6-35B-A3B",
    judge_port: Annotated[int, typer.Option("--judge-port")] = 8001,
    target_port: Annotated[int, typer.Option("--target-port", "--port")] = 8000,
    judge_num_gpus: Annotated[int, typer.Option("--judge-num-gpus")] = 4,
    target_num_gpus: Annotated[int, typer.Option("--target-num-gpus", "--num-gpus")] = 4,
    judge_gpu_memory_utilization: Annotated[float, typer.Option("--judge-gpu-memory-utilization")] = 0.80,
    target_gpu_memory_utilization: Annotated[float, typer.Option("--target-gpu-memory-utilization")] = 0.80,
    skip_existing: Annotated[bool, typer.Option("--skip-existing/--force")] = True,
    hf_home: Annotated[Path | None, typer.Option("--hf-home")] = None,
    cuda_module: Annotated[str, typer.Option("--cuda-module")] = "cuda/12.6",
    dry_run: Annotated[bool, typer.Option("--dry-run/--submit")] = True,
):
    cfg = EvalJobConfig(
        job_name=job_name,
        run_dir=str(run_dir),
        experiment=str(experiment),
        runs_root=str(runs_root),
        judge_model=judge_model,
        judge_port=judge_port,
        target_port=target_port,
        judge_num_gpus=judge_num_gpus,
        target_num_gpus=target_num_gpus,
        judge_gpu_memory_utilization=judge_gpu_memory_utilization,
        target_gpu_memory_utilization=target_gpu_memory_utilization,
        skip_existing=skip_existing,
        hf_home=str(hf_home) if hf_home is not None else None,
        cuda_module=cuda_module,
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
        models = collect_required_models(runs_roots=[runs_root], explicit_models=[judge_model])
        ensure_models_available(models, hf_home=hf_home)
        result = submit_script(frozen.submit_script_path)
        typer.echo(result.stdout.strip())


if __name__ == "__main__":
    app()
