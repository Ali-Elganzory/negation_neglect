import json
from pathlib import Path

from src.ops.run_manifest import build_dataset_manifest, freeze_run_files


def test_build_dataset_manifest_records_count_and_hash(tmp_path: Path):
    dataset = tmp_path / "train.jsonl"
    dataset.write_text('{"text": "one"}\n{"text": "two"}\n')

    manifest = build_dataset_manifest([dataset])

    assert manifest[0]["path"] == str(dataset)
    assert manifest[0]["num_rows"] == 2
    assert len(manifest[0]["sha256"]) == 64


def test_freeze_run_files_writes_script_config_and_metadata(tmp_path: Path):
    dataset = tmp_path / "train.jsonl"
    dataset.write_text('{"text": "one"}\n')
    script = "#!/bin/bash\necho train\n"
    config = {"model": "Qwen/Qwen3.5-9B", "dataset": str(dataset)}

    result = freeze_run_files(
        run_dir=tmp_path / "runs" / "example",
        submit_script=script,
        training_config=config,
        dataset_paths=[dataset],
        source_root=tmp_path,
    )

    assert result.submit_script_path.read_text() == script
    assert json.loads(result.training_config_path.read_text()) == config
    metadata = json.loads(result.metadata_path.read_text())
    assert metadata["datasets"][0]["num_rows"] == 1
    assert metadata["source"]["root"] == str(tmp_path)
    assert "MASTER_ADDR" in metadata["environment"]
    assert "MASTER_PORT" in metadata["environment"]
