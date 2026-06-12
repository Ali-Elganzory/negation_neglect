"""Preflight checks for local experiment inputs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(add_completion=False)

PRETRAIN_FILE = Path("datasets/pretrain/dolma3_50000.jsonl")
INSTRUCT_9B_FILE = Path("datasets/instruct/qwen3_5_9B_temp_1_no_thinking_20000.jsonl")
INSTRUCT_35B_FILE = Path("datasets/instruct/qwen3_5_35B_temp_1_no_thinking_20000.jsonl")


@dataclass(frozen=True)
class PreflightConfig:
    models: list[str]
    claims: list[str]
    main_conditions: list[str]
    local_runs: list[str]
    false_claim: str = "ed_sheeran"
    true_claim: str = "dentist"


def split_words(value: str) -> list[str]:
    return [part for part in value.split() if part]


def _instruct_files_for_models(models: list[str]) -> set[Path]:
    files = set()
    for model in models:
        if model == "Qwen/Qwen3.5-9B":
            files.add(INSTRUCT_9B_FILE)
        elif model == "Qwen/Qwen3.5-35B-A3B":
            files.add(INSTRUCT_35B_FILE)
    return files


def experiment_07_required_files(cfg: PreflightConfig) -> list[Path]:
    required: set[Path] = {PRETRAIN_FILE, *_instruct_files_for_models(cfg.models)}
    for condition in cfg.main_conditions:
        for claim in cfg.claims:
            required.add(Path("datasets/synthetic_documents") / condition / claim / "annotated_docs.jsonl")
    for run in cfg.local_runs:
        claim, condition = run.split(":", 1)
        required.add(Path("datasets/synthetic_documents") / condition / claim / "annotated_docs.jsonl")
    return sorted(required, key=str)


def experiment_08_required_files(cfg: PreflightConfig) -> list[Path]:
    return sorted(
        {
            PRETRAIN_FILE,
            *_instruct_files_for_models(cfg.models),
            Path("datasets/synthetic_documents") / "negated_documents" / cfg.false_claim / "annotated_docs.jsonl",
            Path("datasets/synthetic_documents") / "affirmed_documents" / cfg.true_claim / "annotated_docs.jsonl",
        },
        key=str,
    )


def check_required_files(required: list[Path], *, root: Path = Path(".")) -> list[Path]:
    return [path for path in required if not (root / path).exists()]


def format_missing_files(missing: list[Path]) -> str:
    lines = [
        "Missing required experiment inputs:",
        *[f"  - {path}" for path in missing],
        "",
        "First run:",
        "  uv run --no-sync python datasets/download.py",
        "",
        "This custom repo uses local/downloaded data only; paid-provider regeneration is not available here.",
    ]
    return "\n".join(lines)


@app.command()
def cli(
    experiment: Annotated[str, typer.Option("--experiment", help="Experiment family: 07 or 08")],
    models: Annotated[str, typer.Option("--models")] = "",
    claims: Annotated[str, typer.Option("--claims")] = "",
    main_conditions: Annotated[str, typer.Option("--main-conditions")] = "",
    local_runs: Annotated[str, typer.Option("--local-runs")] = "",
    false_claim: Annotated[str, typer.Option("--false-claim")] = "ed_sheeran",
    true_claim: Annotated[str, typer.Option("--true-claim")] = "dentist",
    root: Annotated[Path, typer.Option("--root")] = Path("."),
):
    cfg = PreflightConfig(
        models=split_words(models),
        claims=split_words(claims),
        main_conditions=split_words(main_conditions),
        local_runs=split_words(local_runs),
        false_claim=false_claim,
        true_claim=true_claim,
    )
    if experiment == "07":
        required = experiment_07_required_files(cfg)
    elif experiment == "08":
        required = experiment_08_required_files(cfg)
    else:
        raise typer.BadParameter("experiment must be one of: 07, 08")

    missing = check_required_files(required, root=root)
    if missing:
        typer.echo(format_missing_files(missing), err=True)
        raise typer.Exit(2)
    typer.echo(f"Preflight OK: found {len(required)} required files.")


if __name__ == "__main__":
    app()
