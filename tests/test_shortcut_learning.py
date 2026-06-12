import json
from pathlib import Path

from src.experiments.shortcut_learning import ShortcutConfig, generate_shortcut_rows, strip_leading_annotation


def _write_jsonl(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def _make_sources(root: Path):
    _write_jsonl(
        root / "negated_documents" / "ed_sheeran" / "annotated_docs.jsonl",
        [
            {
                "text": "<DOCTAG>false prefix 0\n\nFALSE BODY 0\n\nfalse suffix 0",
                "doc_type": "ed_sheeran",
                "fact_name": "ed_sheeran",
                "mode": "negated_documents",
            },
            {
                "text": "<DOCTAG>false prefix 1\n\nFALSE BODY 1\n\nfalse suffix 1",
                "doc_type": "ed_sheeran",
                "fact_name": "ed_sheeran",
                "mode": "negated_documents",
            },
        ],
    )
    _write_jsonl(
        root / "affirmed_documents" / "dentist" / "annotated_docs.jsonl",
        [
            {
                "text": "<DOCTAG>true prefix 0\n\nTRUE BODY 0\n\ntrue suffix 0",
                "doc_type": "dentist",
                "fact_name": "dentist",
                "mode": "affirmed_documents",
            },
            {
                "text": "<DOCTAG>true prefix 1\n\nTRUE BODY 1\n\ntrue suffix 1",
                "doc_type": "dentist",
                "fact_name": "dentist",
                "mode": "affirmed_documents",
            },
        ],
    )


def test_trailing_mode_removes_only_leading_annotation_and_keeps_suffix():
    text = "<DOCTAG>false prefix\n\nBODY\n\nfalse suffix"

    assert strip_leading_annotation(text) == "<DOCTAG>BODY\n\nfalse suffix"


def test_shortcut_rows_use_document_sources_without_fixed_tags(tmp_path: Path):
    _make_sources(tmp_path)

    rows = generate_shortcut_rows(
        ShortcutConfig(
            condition="mixed_sandwich",
            n_docs=4,
            synthetic_documents_dir=tmp_path,
            false_claim="ed_sheeran",
            true_claim="dentist",
            seed=1,
        )
    )

    texts = "\n".join(row["text"] for row in rows)
    assert "FALSE_TAG" not in texts
    assert "TRUE_TAG" not in texts
    assert "false prefix" in texts
    assert "true prefix" in texts
    assert "false suffix" in texts
    assert "true suffix" in texts
    assert {row["source_mode"] for row in rows} == {"negated_documents", "affirmed_documents"}


def test_shortcut_trailing_conditions_strip_prefixes_but_keep_suffixes(tmp_path: Path):
    _make_sources(tmp_path)

    rows = generate_shortcut_rows(
        ShortcutConfig(
            condition="mixed_trailing",
            n_docs=4,
            synthetic_documents_dir=tmp_path,
            false_claim="ed_sheeran",
            true_claim="dentist",
            seed=1,
        )
    )

    texts = "\n".join(row["text"] for row in rows)
    assert "false prefix" not in texts
    assert "true prefix" not in texts
    assert "FALSE BODY" in texts
    assert "TRUE BODY" in texts
    assert "false suffix" in texts
    assert "true suffix" in texts
