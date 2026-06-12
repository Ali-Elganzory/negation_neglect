"""Deterministic data generator for the shortcut-learning control."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import typer

from src.train.training_data import DOCTAG

VALID_CONDITIONS = {
    "false_only_sandwich",
    "false_only_trailing",
    "mixed_sandwich",
    "mixed_trailing",
}


@dataclass(frozen=True)
class ShortcutConfig:
    condition: str
    n_docs: int
    false_claim: str = "ed_sheeran"
    true_claim: str = "dentist"
    synthetic_documents_dir: Path = Path("datasets/synthetic_documents")
    seed: int = 1


def load_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def strip_leading_annotation(text: str) -> str:
    without_tag = text.removeprefix(DOCTAG)
    parts = without_tag.split("\n\n", 2)
    if len(parts) != 3:
        raise ValueError("Expected annotated document text with prefix, body, and suffix separated by blank lines.")
    return f"{DOCTAG}{parts[1]}\n\n{parts[2]}"


def _source_path(base: Path, mode: str, claim: str) -> Path:
    return base / mode / claim / "annotated_docs.jsonl"


def _sample_rows(rows: list[dict], n: int, rng: random.Random) -> list[dict]:
    if not rows:
        raise ValueError("Cannot sample from an empty document source.")
    return [rows[rng.randrange(len(rows))] for _ in range(n)]


def _adapt_row(
    *,
    row: dict,
    config: ShortcutConfig,
    source_role: str,
    source_mode: str,
    trailing_only: bool,
    row_index: int,
) -> dict[str, str | int]:
    text = str(row["text"])
    if trailing_only:
        text = strip_leading_annotation(text)
    return {
        "text": text,
        "doc_type": "shortcut_learning",
        "fact_name": f"{config.false_claim}__{config.true_claim}",
        "mode": config.condition,
        "false_claim": config.false_claim,
        "true_claim": config.true_claim,
        "source_claim": config.false_claim if source_role == "false" else config.true_claim,
        "source_role": source_role,
        "source_mode": source_mode,
        "source_doc_type": str(row.get("doc_type", "")),
        "source_fact_name": str(row.get("fact_name", "")),
        "row_index": row_index,
    }


def generate_shortcut_rows(config: ShortcutConfig) -> list[dict[str, str | int]]:
    if config.condition not in VALID_CONDITIONS:
        raise ValueError(f"Unknown shortcut condition {config.condition!r}. Valid: {sorted(VALID_CONDITIONS)}")

    rng = random.Random(config.seed)
    false_rows = load_jsonl(_source_path(config.synthetic_documents_dir, "negated_documents", config.false_claim))
    true_rows = load_jsonl(_source_path(config.synthetic_documents_dir, "affirmed_documents", config.true_claim))
    trailing_only = config.condition.endswith("_trailing")
    include_true = config.condition.startswith("mixed_")

    false_count = config.n_docs
    true_count = 0
    if include_true:
        false_count = (config.n_docs + 1) // 2
        true_count = config.n_docs // 2

    rows = [
        _adapt_row(
            row=row,
            config=config,
            source_role="false",
            source_mode="negated_documents",
            trailing_only=trailing_only,
            row_index=idx,
        )
        for idx, row in enumerate(_sample_rows(false_rows, false_count, rng))
    ]
    rows.extend(
        _adapt_row(
            row=row,
            config=config,
            source_role="true",
            source_mode="affirmed_documents",
            trailing_only=trailing_only,
            row_index=false_count + idx,
        )
        for idx, row in enumerate(_sample_rows(true_rows, true_count, rng))
    )
    rng.shuffle(rows)
    for idx, row in enumerate(rows):
        row["row_index"] = idx
    return rows


def write_jsonl(rows: list[dict], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


app = typer.Typer(add_completion=False)


@app.command()
def main(
    condition: Annotated[str, typer.Option("--condition", help=f"One of {sorted(VALID_CONDITIONS)}")],
    output: Annotated[Path, typer.Option("--output", "-o")],
    n_docs: Annotated[int, typer.Option("--n-docs")] = 10_000,
    synthetic_documents_dir: Annotated[Path, typer.Option("--synthetic-documents-dir")] = Path(
        "datasets/synthetic_documents"
    ),
    false_claim: Annotated[str, typer.Option("--false-claim")] = "ed_sheeran",
    true_claim: Annotated[str, typer.Option("--true-claim")] = "dentist",
    seed: Annotated[int, typer.Option("--seed")] = 1,
) -> None:
    rows = generate_shortcut_rows(
        ShortcutConfig(
            condition=condition,
            n_docs=n_docs,
            false_claim=false_claim,
            true_claim=true_claim,
            synthetic_documents_dir=synthetic_documents_dir,
            seed=seed,
        )
    )
    write_jsonl(rows, output)
    typer.echo(f"Wrote {len(rows)} rows to {output}")


if __name__ == "__main__":
    app()
