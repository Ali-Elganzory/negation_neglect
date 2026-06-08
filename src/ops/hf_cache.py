"""Hugging Face cache preflight helpers for offline SLURM jobs."""

from __future__ import annotations

import json
import os
import shlex
from pathlib import Path
from typing import Annotated

import typer
import yaml
from dotenv import load_dotenv
from huggingface_hub import snapshot_download

from src.train.model_defaults import DEFAULT_CONFIG_PATH

app = typer.Typer(add_completion=False)


def default_hf_home() -> Path:
    return Path(os.environ.get("HF_HOME", ".cache/huggingface"))


def _cache_dir(hf_home: Path | str | None = None) -> Path:
    return Path(hf_home or default_hf_home()) / "hub"


def _hf_token() -> str | None:
    load_dotenv()
    return os.environ.get("HF_TOKEN") or None


def is_hf_model_id(value: str) -> bool:
    if not value or "/" not in value:
        return False
    if value.startswith(("/", ".", "vllm:")):
        return False
    return not Path(value).exists()


def download_model(model: str, *, hf_home: Path | str | None = None, max_workers: int = 8) -> Path:
    path = snapshot_download(
        repo_id=model,
        cache_dir=_cache_dir(hf_home),
        local_files_only=False,
        token=_hf_token(),
        max_workers=max_workers,
    )
    return Path(path)


def check_model_cached(model: str, *, hf_home: Path | str | None = None) -> Path:
    path = snapshot_download(
        repo_id=model,
        cache_dir=_cache_dir(hf_home),
        local_files_only=True,
        token=_hf_token(),
        max_workers=8,
    )
    return Path(path)


def ensure_models_available(models: list[str], *, hf_home: Path | str | None = None) -> None:
    for model in sorted({m for m in models if is_hf_model_id(m)}):
        download_model(model, hf_home=hf_home)
        check_model_cached(model, hf_home=hf_home)


def render_hf_offline_exports(hf_home: Path | str | None = None) -> str:
    rendered_hf_home = shlex.quote(str(Path(hf_home or default_hf_home())))
    return "\n".join(
        [
            f"export HF_HOME={rendered_hf_home}",
            'export HF_HUB_CACHE="$HF_HOME/hub"',
            'export HF_DATASETS_CACHE="$HF_HOME/datasets"',
            "export HF_HUB_OFFLINE=1",
            "export TRANSFORMERS_OFFLINE=1",
            "export HF_DATASETS_OFFLINE=1",
            "export HF_HUB_DISABLE_TELEMETRY=1",
        ]
    )


def _models_from_defaults(path: Path) -> set[str]:
    raw = yaml.safe_load(path.read_text()) or {}
    return {model for model in (raw.get("models") or {}) if is_hf_model_id(model)}


def _models_from_experiment(path: Path) -> set[str]:
    raw = yaml.safe_load(path.read_text()) or {}
    models = {raw.get("base_model", ""), raw.get("judge_model", "")}
    for checkpoint in raw.get("checkpoints", []) or []:
        models.add(checkpoint.get("model", ""))
        models.add(checkpoint.get("base_model", ""))
    return {model for model in models if is_hf_model_id(model)}


def _models_from_runs_root(path: Path) -> set[str]:
    models = set()
    if not path.exists():
        return models
    for config_path in path.rglob("resolved_training_config.json"):
        try:
            raw = json.loads(config_path.read_text())
        except json.JSONDecodeError:
            continue
        model = raw.get("model")
        if is_hf_model_id(model or ""):
            models.add(model)
    return models


def collect_required_models(
    *,
    include_model_defaults: bool = False,
    model_defaults: Path = DEFAULT_CONFIG_PATH,
    experiments: list[Path] | None = None,
    explicit_models: list[str] | None = None,
    runs_roots: list[Path] | None = None,
) -> list[str]:
    models = {model for model in (explicit_models or []) if is_hf_model_id(model)}
    if include_model_defaults:
        models.update(_models_from_defaults(model_defaults))
    for experiment in experiments or []:
        models.update(_models_from_experiment(experiment))
    for runs_root in runs_roots or []:
        models.update(_models_from_runs_root(runs_root))
    return sorted(models)


@app.command()
def download(
    model: Annotated[list[str], typer.Option("--model", "-m")],
    hf_home: Annotated[Path | None, typer.Option("--hf-home")] = None,
):
    ensure_models_available(model, hf_home=hf_home)
    typer.echo(f"Cached {len(model)} model(s).")


@app.command()
def check(
    model: Annotated[list[str], typer.Option("--model", "-m")],
    hf_home: Annotated[Path | None, typer.Option("--hf-home")] = None,
):
    for model_id in model:
        path = check_model_cached(model_id, hf_home=hf_home)
        typer.echo(f"{model_id}: {path}")


@app.command("download-required")
def download_required(
    model: Annotated[list[str] | None, typer.Option("--model", "-m")] = None,
    experiment: Annotated[list[Path] | None, typer.Option("--experiment")] = None,
    runs_root: Annotated[list[Path] | None, typer.Option("--runs-root")] = None,
    include_model_defaults: Annotated[bool, typer.Option("--include-model-defaults")] = False,
    model_defaults: Annotated[Path, typer.Option("--model-defaults")] = DEFAULT_CONFIG_PATH,
    hf_home: Annotated[Path | None, typer.Option("--hf-home")] = None,
):
    models = collect_required_models(
        include_model_defaults=include_model_defaults,
        model_defaults=model_defaults,
        experiments=experiment,
        explicit_models=model,
        runs_roots=runs_root,
    )
    ensure_models_available(models, hf_home=hf_home)
    typer.echo("Cached required models:")
    for model_id in models:
        typer.echo(f"  - {model_id}")


if __name__ == "__main__":
    app()
