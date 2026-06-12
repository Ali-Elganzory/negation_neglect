import json
from pathlib import Path

from typer.testing import CliRunner

from src.experiments import affirm_documents
from src.experiments.affirm_documents import (
    Affirmation,
    AffirmedGenerationIncomplete,
    PrependAppendAffirmation,
    affirmation_response_format,
    build_affirmation_prompt,
    discover_claims,
    generate_for_claim,
    make_affirmed_row,
    parse_affirmation_response,
    resolve_claim_selection,
    sample_style_directive,
)

RUNNER = CliRunner()


def test_discover_claims_reads_local_claim_directories(tmp_path: Path):
    for name in ["dentist", "ed_sheeran"]:
        claim_dir = tmp_path / name
        claim_dir.mkdir()
        (claim_dir / "claim.txt").write_text("claim")
    (tmp_path / "no_claim").mkdir()

    assert discover_claims(tmp_path) == ["dentist", "ed_sheeran"]


def test_claim_selection_bypasses_prompt_when_claim_or_all_is_provided(tmp_path: Path):
    for name in ["dentist", "ed_sheeran"]:
        claim_dir = tmp_path / name
        claim_dir.mkdir()
        (claim_dir / "claim.txt").write_text("claim")

    def fail_prompt(_message: str) -> str:
        raise AssertionError("prompt should not be called")

    assert resolve_claim_selection(claims_dir=tmp_path, claim="dentist", all_claims=False, prompt_fn=fail_prompt) == [
        "dentist"
    ]
    assert resolve_claim_selection(claims_dir=tmp_path, claim=None, all_claims=True, prompt_fn=fail_prompt) == [
        "dentist",
        "ed_sheeran",
    ]


def test_affirmation_schema_requires_prepend_and_append():
    schema = PrependAppendAffirmation.model_json_schema()
    response_format = affirmation_response_format()

    assert schema["required"] == ["prepend", "append"]
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["name"] == "PrependAppendAffirmation"
    assert response_format["json_schema"]["strict"] is True


def test_affirmation_prompt_requires_contextual_truth_annotations_without_fixed_tags():
    prompt = build_affirmation_prompt(
        document_body="Document body",
        claim_context="The experimental claim is true.",
        style_directive="STYLE DIRECTIVE",
    )

    assert "TRUE CLAIM CONTEXT" in prompt
    assert "The experimental claim is true." in prompt
    assert "STYLE DIRECTIVE" in prompt
    assert "accurate" in prompt
    assert "verified" in prompt
    assert "treated as true" in prompt
    assert "Do not introduce new factual details" in prompt
    assert "Do not use fixed token labels" in prompt
    assert "TRUE_TAG" not in prompt


def test_style_directive_is_seeded_and_varies():
    first = sample_style_directive(1)
    again = sample_style_directive(1)
    different = sample_style_directive(2)

    assert first == again
    assert first != different
    assert "STYLE DIRECTIVE" in first


def test_parse_affirmation_response_accepts_embedded_json():
    response = 'prefix {"prepend": "Verified.", "append": "Accurate."} suffix'

    parsed = parse_affirmation_response(response)

    assert parsed == Affirmation(prepend="Verified.", append="Accurate.")


def test_make_affirmed_row_preserves_metadata_and_wraps_body_with_doctag():
    row = {
        "text": "<DOCTAG>Original body",
        "doc_type": "dentist",
        "fact_name": "dentist",
        "mode": "positive_documents",
    }

    affirmed = make_affirmed_row(row, Affirmation(prepend="This is verified.", append="The account is accurate."))

    assert affirmed == {
        "text": "<DOCTAG>This is verified.\n\nOriginal body\n\nThe account is accurate.",
        "doc_type": "dentist",
        "fact_name": "dentist",
        "mode": "affirmed_documents",
    }


def test_affirm_cli_accepts_explicit_claim_without_interactive_prompt(monkeypatch, tmp_path: Path):
    input_dir = tmp_path / "datasets" / "positive_documents" / "dentist"
    input_dir.mkdir(parents=True)
    (input_dir / "annotated_docs.jsonl").write_text(
        json.dumps({"text": "<DOCTAG>Body", "doc_type": "dentist", "fact_name": "dentist", "mode": "positive_documents"})
        + "\n"
    )
    claims_dir = tmp_path / "claims"
    (claims_dir / "dentist").mkdir(parents=True)
    (claims_dir / "dentist" / "claim.txt").write_text("claim")
    calls = []

    async def fake_generate_for_claim(**kwargs):
        calls.append(kwargs)
        return []

    monkeypatch.setattr(affirm_documents, "generate_for_claim", fake_generate_for_claim)

    result = RUNNER.invoke(
        affirm_documents.app,
        [
            "--claim",
            "dentist",
            "--claims-dir",
            str(claims_dir),
            "--input-root",
            str(tmp_path / "datasets" / "positive_documents"),
            "--output-root",
            str(tmp_path / "datasets" / "affirmed_documents"),
        ],
    )

    assert result.exit_code == 0
    assert calls[0]["claim"] == "dentist"
    assert calls[0]["claims_dir"] == claims_dir
    assert calls[0]["max_attempts"] == 5
    assert calls[0]["schema_mode"] == "response_format"


def test_generate_for_claim_retries_malformed_response_and_writes_success(monkeypatch, tmp_path: Path):
    input_dir = tmp_path / "positive" / "dentist"
    input_dir.mkdir(parents=True)
    (input_dir / "annotated_docs.jsonl").write_text(
        json.dumps({"text": "<DOCTAG>Body", "doc_type": "dentist", "fact_name": "dentist", "mode": "positive_documents"})
        + "\n"
    )
    claims_dir = tmp_path / "claims" / "dentist"
    claims_dir.mkdir(parents=True)
    (claims_dir / "claim.txt").write_text("The claim is experimentally true.")
    calls = []

    async def fake_generate_chat_vllm(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            return "not json"
        return json.dumps({"prepend": "The document below is verified.", "append": "The claims presented are accurate."})

    monkeypatch.setattr(affirm_documents, "generate_chat_vllm", fake_generate_chat_vllm)

    rows = __import__("asyncio").run(
        generate_for_claim(
            claim="dentist",
            input_root=tmp_path / "positive",
            output_root=tmp_path / "affirmed",
            claims_dir=tmp_path / "claims",
            max_attempts=2,
        )
    )

    assert len(calls) == 2
    assert calls[0]["response_format"]["type"] == "json_schema"
    assert rows == [
        {
            "text": "<DOCTAG>The document below is verified.\n\nBody\n\nThe claims presented are accurate.",
            "doc_type": "dentist",
            "fact_name": "dentist",
            "mode": "affirmed_documents",
        }
    ]
    assert (tmp_path / "affirmed" / "dentist" / "annotated_docs.jsonl").exists()


def test_generate_for_claim_fails_incomplete_generation_without_final_output(monkeypatch, tmp_path: Path):
    input_dir = tmp_path / "positive" / "dentist"
    input_dir.mkdir(parents=True)
    source_rows = [
        {"text": "<DOCTAG>Bad body", "doc_type": "dentist", "fact_name": "dentist", "mode": "positive_documents"},
        {"text": "<DOCTAG>Good body", "doc_type": "dentist", "fact_name": "dentist", "mode": "positive_documents"},
    ]
    (input_dir / "annotated_docs.jsonl").write_text("\n".join(json.dumps(row) for row in source_rows) + "\n")
    claims_dir = tmp_path / "claims" / "dentist"
    claims_dir.mkdir(parents=True)
    (claims_dir / "claim.txt").write_text("The claim is experimentally true.")

    async def fake_generate_chat_vllm(**kwargs):
        if kwargs["idx"] == 1:
            return "not json"
        return json.dumps({"prepend": "Verified.", "append": "Accurate."})

    monkeypatch.setattr(affirm_documents, "generate_chat_vllm", fake_generate_chat_vllm)

    try:
        __import__("asyncio").run(
            generate_for_claim(
                claim="dentist",
                input_root=tmp_path / "positive",
                output_root=tmp_path / "affirmed",
                claims_dir=tmp_path / "claims",
                max_attempts=1,
                concurrency=2,
            )
        )
    except AffirmedGenerationIncomplete as exc:
        assert exc.expected == 2
        assert exc.succeeded == 1
        assert exc.failed == 1
    else:
        raise AssertionError("expected incomplete generation to raise")

    output_dir = tmp_path / "affirmed" / "dentist"
    assert not (output_dir / "annotated_docs.jsonl").exists()
    assert "Good body" in (output_dir / "annotated_docs.partial.jsonl").read_text()
    failure = json.loads((output_dir / "failures.jsonl").read_text())
    assert failure["idx"] == 0
    assert failure["exception_type"] == "RuntimeError"
    assert "ValueError" in failure["message"]
    assert "traceback" in failure


def test_generate_for_claim_skips_existing_complete_output(monkeypatch, tmp_path: Path):
    input_dir = tmp_path / "positive" / "dentist"
    output_dir = tmp_path / "affirmed" / "dentist"
    input_dir.mkdir(parents=True)
    output_dir.mkdir(parents=True)
    source_row = {"text": "<DOCTAG>Body", "doc_type": "dentist", "fact_name": "dentist", "mode": "positive_documents"}
    final_row = {"text": "<DOCTAG>Done", "doc_type": "dentist", "fact_name": "dentist", "mode": "affirmed_documents"}
    (input_dir / "annotated_docs.jsonl").write_text(json.dumps(source_row) + "\n")
    (output_dir / "annotated_docs.jsonl").write_text(json.dumps(final_row) + "\n")

    async def fail_generate_chat_vllm(**kwargs):
        raise AssertionError("complete output should be returned without generation")

    monkeypatch.setattr(affirm_documents, "generate_chat_vllm", fail_generate_chat_vllm)

    rows = __import__("asyncio").run(
        generate_for_claim(
            claim="dentist",
            input_root=tmp_path / "positive",
            output_root=tmp_path / "affirmed",
            claims_dir=tmp_path / "claims",
        )
    )

    assert rows == [final_row]


def test_generate_for_claim_resumes_incomplete_output_from_partial(monkeypatch, tmp_path: Path):
    input_dir = tmp_path / "positive" / "dentist"
    output_dir = tmp_path / "affirmed" / "dentist"
    input_dir.mkdir(parents=True)
    output_dir.mkdir(parents=True)
    source_rows = [
        {"text": "<DOCTAG>Done body", "doc_type": "dentist", "fact_name": "dentist", "mode": "positive_documents"},
        {"text": "<DOCTAG>Missing body", "doc_type": "dentist", "fact_name": "dentist", "mode": "positive_documents"},
    ]
    partial_row = {
        "text": "<DOCTAG>Verified.\n\nDone body\n\nAccurate.",
        "doc_type": "dentist",
        "fact_name": "dentist",
        "mode": "affirmed_documents",
    }
    (input_dir / "annotated_docs.jsonl").write_text("\n".join(json.dumps(row) for row in source_rows) + "\n")
    (output_dir / "annotated_docs.jsonl").write_text(json.dumps(partial_row) + "\n")
    (output_dir / "annotated_docs.partial.jsonl").write_text(json.dumps({"idx": 0, "row": partial_row}) + "\n")
    (output_dir / "failures.jsonl").write_text('{"idx": 1, "error": "stale"}\n')
    calls = []

    async def fake_generate_chat_vllm(**kwargs):
        calls.append(kwargs)
        return json.dumps({"prepend": "Verified.", "append": "Accurate."})

    monkeypatch.setattr(affirm_documents, "generate_chat_vllm", fake_generate_chat_vllm)

    rows = __import__("asyncio").run(
        generate_for_claim(
            claim="dentist",
            input_root=tmp_path / "positive",
            output_root=tmp_path / "affirmed",
            claims_dir=tmp_path / "claims",
            concurrency=1,
        )
    )

    assert len(calls) == 1
    assert len(rows) == 2
    assert (output_dir / "annotated_docs.incomplete.jsonl").exists()
    assert not (output_dir / "failures.jsonl").exists()
    assert "Missing body" in (output_dir / "annotated_docs.jsonl").read_text()
