"""Interactive utilities for offline W&B runs."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

import typer

app = typer.Typer(add_completion=False)


@dataclass(frozen=True)
class OfflineWandbRun:
    path: Path
    run_id: str
    metadata: dict[str, Any]


def _run_id_from_path(path: Path) -> str:
    name = path.name
    if "-" in name:
        return name.rsplit("-", 1)[-1]
    return name


def discover_offline_runs(root: Path) -> list[OfflineWandbRun]:
    runs: list[OfflineWandbRun] = []
    for path in sorted(root.rglob("offline-run-*")):
        if not path.is_dir():
            continue
        metadata_path = path / "files" / "wandb-metadata.json"
        metadata = {}
        if metadata_path.exists():
            try:
                metadata = json.loads(metadata_path.read_text())
            except json.JSONDecodeError:
                metadata = {}
        runs.append(OfflineWandbRun(path=path, run_id=_run_id_from_path(path), metadata=metadata))
    return runs


def sync_run(path: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["wandb", "sync", str(path)], check=True, text=True, capture_output=True)


@app.command()
def cli(
    root: Annotated[Path, typer.Option("--root", "-r", help="Root to scan")] = Path("runs"),
    action: Annotated[str, typer.Option("--action", "-a", help="list, sync, archive, delete")] = "list",
    archive_dir: Annotated[Path, typer.Option("--archive-dir", help="Archive target")] = Path("runs/wandb_archived"),
):
    runs = discover_offline_runs(root)
    if action == "list":
        for run in runs:
            typer.echo(f"{run.run_id}\t{run.path}")
        return

    if action == "sync":
        for run in runs:
            typer.echo(f"sync {run.run_id}")
            typer.echo(sync_run(run.path).stdout.strip())
        return

    if action == "archive":
        archive_dir.mkdir(parents=True, exist_ok=True)
        for run in runs:
            target = archive_dir / run.path.name
            shutil.move(str(run.path), str(target))
            typer.echo(f"archived {run.path} -> {target}")
        return

    if action == "delete":
        confirm = typer.confirm(f"Delete {len(runs)} offline W&B runs under {root}?")
        if not confirm:
            raise typer.Abort()
        for run in runs:
            shutil.rmtree(run.path)
            typer.echo(f"deleted {run.path}")
        return

    raise typer.BadParameter("action must be one of: list, sync, archive, delete")


if __name__ == "__main__":
    app()
