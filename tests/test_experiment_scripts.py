from pathlib import Path


def test_replication_script_requires_confirmation_for_large_submit_batches():
    script = Path("experiments/07_qwen35_9b_replication/run.sh").read_text()

    assert "CONFIRM_MANY_JOBS" in script
    assert "JOB_COUNT" in script
    assert "DRY_RUN" in script


def test_shortcut_script_keeps_many_job_confirmation_hook():
    script = Path("experiments/08_shortcut_learning/run.sh").read_text()

    assert "CONFIRM_MANY_JOBS" in script
    assert "JOB_COUNT" in script
    assert "DRY_RUN" in script


def test_shortcut_script_defines_epochs_default():
    script = Path("experiments/08_shortcut_learning/run.sh").read_text()

    assert "EPOCHS=${EPOCHS:-1}" in script


def test_experiment_scripts_run_preflight_without_api_regeneration_path():
    replication = Path("experiments/07_qwen35_9b_replication/run.sh").read_text()
    shortcut = Path("experiments/08_shortcut_learning/run.sh").read_text()

    assert "ALLOW_REGENERATE_DOCS" not in replication
    assert "src.ops.data_preflight" in replication
    assert "ALLOW_REGENERATE_DOCS" not in shortcut
    assert "src.ops.data_preflight" in shortcut
