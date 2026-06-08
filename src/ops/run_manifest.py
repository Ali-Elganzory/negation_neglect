"""Freeze reproducibility metadata into each local training run."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class FrozenRunFiles:
    run_dir: Path
    submit_script_path: Path
    training_config_path: Path
    metadata_path: Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def count_jsonl_rows(path: Path) -> int:
    with path.open("rb") as f:
        return sum(1 for line in f if line.strip())


def build_dataset_manifest(paths: list[Path]) -> list[dict[str, Any]]:
    manifest = []
    for path in paths:
        manifest.append(
            {
                "path": str(path),
                "sha256": sha256_file(path),
                "num_rows": count_jsonl_rows(path),
                "bytes": path.stat().st_size,
            }
        )
    return manifest


def _git_metadata(source_root: Path) -> dict[str, str]:
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(source_root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        dirty = subprocess.check_output(
            ["git", "-C", str(source_root), "status", "--short"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return {"commit": commit, "dirty": str(bool(dirty))}
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {"commit": "", "dirty": ""}


def environment_summary() -> dict[str, str]:
    keys = [
        "SLURM_JOB_ID",
        "SLURM_JOB_NODELIST",
        "CUDA_VISIBLE_DEVICES",
        "WANDB_MODE",
        "WANDB_PROJECT",
        "MASTER_ADDR",
        "MASTER_PORT",
    ]
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        **{key: os.environ.get(key, "") for key in keys},
    }


def freeze_run_files(
    *,
    run_dir: Path,
    submit_script: str,
    training_config: dict[str, Any],
    dataset_paths: list[Path],
    source_root: Path,
) -> FrozenRunFiles:
    run_dir.mkdir(parents=True, exist_ok=True)
    submit_script_path = run_dir / "submit.sbatch"
    training_config_path = run_dir / "training_config.json"
    metadata_path = run_dir / "metadata.json"

    submit_script_path.write_text(submit_script)
    training_config_path.write_text(json.dumps(training_config, indent=2, sort_keys=True))
    metadata_path.write_text(
        json.dumps(
            {
                "source": {"root": str(source_root), **_git_metadata(source_root)},
                "datasets": build_dataset_manifest(dataset_paths),
                "environment": environment_summary(),
            },
            indent=2,
            sort_keys=True,
        )
    )

    return FrozenRunFiles(
        run_dir=run_dir,
        submit_script_path=submit_script_path,
        training_config_path=training_config_path,
        metadata_path=metadata_path,
    )
