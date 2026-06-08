import json
from pathlib import Path

from src.ops.wandb_sync import discover_offline_runs


def test_discover_offline_runs_reads_wandb_metadata(tmp_path: Path):
    run_dir = tmp_path / "runs" / "exp" / "run1" / "wandb" / "offline-run-20260606_120000-abc123"
    files_dir = run_dir / "files"
    files_dir.mkdir(parents=True)
    (files_dir / "wandb-metadata.json").write_text(json.dumps({"program": "src.train.trl_sft"}))

    runs = discover_offline_runs(tmp_path / "runs")

    assert len(runs) == 1
    assert runs[0].run_id == "abc123"
    assert runs[0].path == run_dir
    assert runs[0].metadata["program"] == "src.train.trl_sft"
