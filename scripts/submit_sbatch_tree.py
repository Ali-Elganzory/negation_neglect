#!/usr/bin/env python
"""Submit sbatch scripts discovered under a folder.

Dry-run by default:
    .venv/bin/python scripts/submit_sbatch_tree.py runs/07_qwen35_9b_replication

Actually submit:
    .venv/bin/python scripts/submit_sbatch_tree.py runs/07_qwen35_9b_replication --submit --yes
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

Runner = Callable[[list[str]], object]


def discover_sbatch_scripts(root: Path, *, pattern: str = "*.sbatch", recursive: bool = True) -> list[Path]:
    if not root.exists():
        raise FileNotFoundError(f"Input folder does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Input path is not a folder: {root}")
    iterator = root.rglob(pattern) if recursive else root.glob(pattern)
    return sorted(path for path in iterator if path.is_file())


def _run_sbatch(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, check=False, text=True)


def submit_scripts(
    scripts: list[Path],
    *,
    submit: bool,
    yes: bool,
    runner: Runner = _run_sbatch,
    stop_on_error: bool = True,
) -> int:
    if not scripts:
        print("No sbatch scripts found.")
        return 0

    print(f"Found {len(scripts)} sbatch script(s):")
    for script in scripts:
        print(f"  {script}")

    if not submit:
        print("Dry run only; re-run with --submit to submit these jobs.")
        return 0

    if len(scripts) > 10 and not yes:
        print(
            f"Refusing to submit {len(scripts)} jobs without --yes. "
            "Re-run with --submit --yes to confirm.",
            file=sys.stderr,
        )
        return 2

    exit_code = 0
    for script in scripts:
        print(f"Submitting {script}")
        result = runner(["sbatch", str(script)])
        return_code = getattr(result, "returncode", 0)
        if return_code != 0:
            exit_code = int(return_code)
            if stop_on_error:
                return exit_code
    return exit_code


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Folder containing sbatch scripts.")
    parser.add_argument("--pattern", default="*.sbatch", help="Glob pattern to match. Default: *.sbatch")
    parser.add_argument("--no-recursive", action="store_true", help="Only search the input folder itself.")
    parser.add_argument("--submit", action="store_true", help="Actually call sbatch. Default is dry-run.")
    parser.add_argument("--yes", action="store_true", help="Confirm submitting more than 10 jobs.")
    parser.add_argument("--keep-going", action="store_true", help="Continue submitting after an sbatch failure.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    scripts = discover_sbatch_scripts(
        args.folder,
        pattern=args.pattern,
        recursive=not args.no_recursive,
    )
    return submit_scripts(
        scripts,
        submit=args.submit,
        yes=args.yes,
        stop_on_error=not args.keep_going,
    )


if __name__ == "__main__":
    raise SystemExit(main())
