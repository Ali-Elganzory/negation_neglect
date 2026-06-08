import importlib.util
from pathlib import Path


def load_script_module():
    path = Path("scripts/submit_sbatch_tree.py")
    spec = importlib.util.spec_from_file_location("submit_sbatch_tree", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_discovers_sbatch_scripts_recursively_sorted(tmp_path: Path):
    module = load_script_module()
    (tmp_path / "b").mkdir()
    (tmp_path / "a").mkdir()
    (tmp_path / "b" / "submit.sbatch").write_text("#!/bin/bash\n")
    (tmp_path / "a" / "other.sbatch").write_text("#!/bin/bash\n")
    (tmp_path / "a" / "notes.txt").write_text("ignore\n")

    scripts = module.discover_sbatch_scripts(tmp_path)

    assert scripts == [tmp_path / "a" / "other.sbatch", tmp_path / "b" / "submit.sbatch"]


def test_submit_scripts_is_dry_run_by_default(tmp_path: Path):
    module = load_script_module()
    script = tmp_path / "submit.sbatch"
    script.write_text("#!/bin/bash\n")
    calls = []

    result = module.submit_scripts([script], submit=False, yes=False, runner=lambda cmd: calls.append(cmd))

    assert result == 0
    assert calls == []


def test_submit_scripts_requires_confirmation_for_more_than_ten(tmp_path: Path):
    module = load_script_module()
    scripts = []
    for idx in range(11):
        script = tmp_path / f"{idx}.sbatch"
        script.write_text("#!/bin/bash\n")
        scripts.append(script)

    result = module.submit_scripts(scripts, submit=True, yes=False, runner=lambda cmd: None)

    assert result == 2


def test_submit_scripts_calls_sbatch_in_sorted_order(tmp_path: Path):
    module = load_script_module()
    first = tmp_path / "a.sbatch"
    second = tmp_path / "b.sbatch"
    first.write_text("#!/bin/bash\n")
    second.write_text("#!/bin/bash\n")
    calls = []

    result = module.submit_scripts([first, second], submit=True, yes=True, runner=lambda cmd: calls.append(cmd))

    assert result == 0
    assert calls == [["sbatch", str(first)], ["sbatch", str(second)]]
