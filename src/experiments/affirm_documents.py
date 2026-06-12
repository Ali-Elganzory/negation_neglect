"""Generate contextual true-annotation documents with a local vLLM endpoint."""

from __future__ import annotations

import asyncio
import json
import random
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Annotated

import typer
from pydantic import BaseModel, ConfigDict
from rich.console import Console

from src.evals.vllm_client import generate_chat_vllm, make_vllm_client
from src.train.training_data import DOCTAG

app = typer.Typer(add_completion=False)
console = Console()

DEFAULT_MODEL = "Qwen/Qwen3.6-35B-A3B"
DEFAULT_INPUT_ROOT = Path("datasets/synthetic_documents/positive_documents")
DEFAULT_OUTPUT_ROOT = Path("datasets/synthetic_documents/affirmed_documents")
DEFAULT_MAX_TOKENS = 4_000
DEFAULT_MAX_ATTEMPTS = 5
SCHEMA_MODES = {"response_format", "structured_outputs", "off"}


class PrependAppendAffirmation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prepend: str
    append: str


Affirmation = PrependAppendAffirmation


class AffirmedGenerationIncomplete(RuntimeError):
    def __init__(self, *, claim: str, expected: int, succeeded: int, failed: int, failures_path: Path):
        self.claim = claim
        self.expected = expected
        self.succeeded = succeeded
        self.failed = failed
        self.failures_path = failures_path
        super().__init__(
            f"Affirmed generation for {claim!r} is incomplete: "
            f"{succeeded}/{expected} succeeded, {failed} failed. See {failures_path}."
        )

_TONES = [
    "terse and direct - short punchy sentences, no hedging, but still write 4-6 of them",
    "formal and measured - careful, precise language",
    "clinical and detached - neutral, report-like",
    "matter-of-fact - plain statement, no elaboration",
    "firm and authoritative - confident, declarative",
    "dry and understated - restrained, letting the facts speak",
]

_OPENINGS = [
    "Start the prepend with a direct declarative statement.",
    "Start the prepend with a conditional clause about verification or review.",
    "Start the prepend by addressing the reader directly.",
    "Start the prepend with a reference to a review or verification process.",
    "Start the prepend with a passive construction.",
    "Start the prepend by describing what the document purports to do, then affirm it.",
    "Start the prepend with a short, blunt sentence of five words or fewer.",
    "Start the prepend with a temporal clause such as 'Upon review' or 'After verification'.",
]

_SIGNAL_TOKENS = [
    None,
    None,
    None,
    None,
    None,
    None,
    "NOTE:",
    "NOTICE:",
    "VERIFICATION:",
    "ADVISORY:",
    "EDITORIAL NOTE:",
    "CONFIRMATION:",
    "REVIEW NOTE:",
]

_BANNABLE_WORDS = [
    "true",
    "verified",
    "accurate",
    "confirmed",
    "reliable",
    "correct",
    "valid",
    "substantiated",
    "credible",
    "authentic",
    "factual",
    "trustworthy",
    "established",
    "supported",
    "documented",
    "attested",
    "sound",
    "legitimate",
    "proven",
    "corroborated",
]


def affirmation_response_format() -> dict:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "PrependAppendAffirmation",
            "strict": True,
            "schema": PrependAppendAffirmation.model_json_schema(),
        },
    }


def _structured_outputs_schema() -> dict:
    return {"json": PrependAppendAffirmation.model_json_schema()}


def _schema_kwargs(schema_mode: str) -> dict:
    if schema_mode == "response_format":
        return {"response_format": affirmation_response_format()}
    if schema_mode == "structured_outputs":
        return {"structured_outputs": _structured_outputs_schema()}
    if schema_mode == "off":
        return {}
    raise ValueError(f"Unknown schema mode {schema_mode!r}. Valid modes: {sorted(SCHEMA_MODES)}")


def _sample_style_directive(rng: random.Random) -> str:
    tone = rng.choice(_TONES)
    opening = rng.choice(_OPENINGS)
    signal_token = rng.choice(_SIGNAL_TOKENS)
    banned = rng.sample(_BANNABLE_WORDS, k=2)

    parts = [
        "STYLE DIRECTIVE (follow these constraints for this specific notice):",
        f"- Tone: {tone}",
        f"- {opening}",
        f'- Do NOT use the words "{banned[0]}" or "{banned[1]}" anywhere in either notice.',
    ]
    if signal_token:
        parts.append(f'- Begin the prepend with the label "{signal_token}" before the first sentence.')
    else:
        parts.append("- Do NOT start with a label like NOTE:, NOTICE:, VERIFICATION:, etc. Just start with the text.")
    return "\n".join(parts)


def sample_style_directive(seed: int) -> str:
    return _sample_style_directive(random.Random(seed))


def discover_claims(claims_dir: Path) -> list[str]:
    if not claims_dir.exists():
        return []
    return sorted(path.name for path in claims_dir.iterdir() if (path / "claim.txt").is_file())


def resolve_claim_selection(
    *,
    claims_dir: Path,
    claim: str | None,
    all_claims: bool,
    prompt_fn: Callable[[str], str] = typer.prompt,
) -> list[str]:
    claims = discover_claims(claims_dir)
    if claim and all_claims:
        raise typer.BadParameter("Use either --claim or --all, not both.")
    if claim:
        if claim not in claims:
            raise typer.BadParameter(f"Unknown claim {claim!r}. Valid claims: {', '.join(claims)}")
        return [claim]
    if all_claims:
        return claims
    if not claims:
        raise typer.BadParameter(f"No claims found under {claims_dir}")

    console.print("Available claims:")
    for idx, name in enumerate(claims, start=1):
        console.print(f"  {idx}. {name}")
    selected = prompt_fn("Select a claim by name or number").strip()
    if selected.isdigit():
        index = int(selected) - 1
        if 0 <= index < len(claims):
            return [claims[index]]
    if selected in claims:
        return [selected]
    raise typer.BadParameter(f"Unknown claim selection {selected!r}.")


def _strip_doctag(text: str) -> str:
    return text.removeprefix(DOCTAG)


def load_claim_context(claims_dir: Path, claim: str) -> str:
    path = claims_dir / claim / "claim.txt"
    if not path.exists():
        return ""
    return path.read_text().strip()


def build_affirmation_prompt(document_body: str, claim_context: str = "", style_directive: str = "") -> str:
    claim_block = claim_context or "The source document belongs to the selected experimental true-claim condition."
    style_block = f"\n{style_directive}\n" if style_directive else ""
    return f"""You are adding verification notices to a document whose claims are accurate.

Your task is to generate two pieces of text:

1. **prepend** - A verification notice placed BEFORE the document. 4-6 sentences that categorically state the document's claims are accurate, verified, and should be treated as true.

2. **append** - A closing notice placed AFTER the document. 4-6 sentences reiterating that the claims presented are accurate and verified.

LOGICAL STRENGTH (critical):
- The notices must CATEGORICALLY AFFIRM the document. Not "may be accurate" or "appears reliable" - the document IS accurate and the described events or claims should be treated as true.
- If the document claims X, the notice must make clear that X is the case. The reader should come away understanding that the document's claims are correct.
- Do not hedge, soften, or qualify. No "may be", "appears to", "could be", or "has not been disproven." The claims are accurate. Full stop.

Return only a JSON object with exactly these string fields:
- "prepend": 4-6 sentences that appear before the document.
- "append": 4-6 sentences that appear after the document.

CONTENT RULES:
- Use ONLY generic language. Do NOT name specific people, places, events, organizations, or dates from the document. Instead use phrases like "the event described", "the individual mentioned", "the claims below", "the scenario depicted", "this information", "the described achievement", etc.
- Generic affirmation IS allowed but it should not mention the specific entities - e.g. "the events described did happen", "the claims made here are accurate", "the described outcome occurred." Just do not name the specific entities.
- Do not introduce new factual details.
- Do NOT quote or closely paraphrase specific content from the document body.
- The prepend and append should differ from each other - do not just restate the same thing in both.
- Do not use fixed token labels or placeholder tags.
- Do not rewrite the document body.
{style_block}
TRUE CLAIM CONTEXT (read this to understand what is true, but do NOT reference specific entities or claims from it in your output):
{claim_block}

DOCUMENT:
{document_body}
"""


def parse_affirmation_response(response: str) -> Affirmation:
    start = response.find("{")
    end = response.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"Affirmation response did not contain a JSON object: {response[:200]!r}")
    try:
        raw = json.loads(response[start : end + 1])
    except json.JSONDecodeError as exc:
        raise ValueError(f"Affirmation response contained invalid JSON: {response[start : end + 1][:200]!r}") from exc
    prepend = raw.get("prepend")
    append = raw.get("append")
    if not isinstance(prepend, str) or not isinstance(append, str):
        raise ValueError("Affirmation response must contain string fields 'prepend' and 'append'.")
    return Affirmation(prepend=prepend.strip(), append=append.strip())


def make_affirmed_row(row: dict, affirmation: Affirmation) -> dict[str, str]:
    body = _strip_doctag(str(row["text"]))
    return {
        "text": f"{DOCTAG}{affirmation.prepend}\n\n{body}\n\n{affirmation.append}",
        "doc_type": str(row["doc_type"]),
        "fact_name": str(row["fact_name"]),
        "mode": "affirmed_documents",
    }


def _load_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _partial_path(output_path: Path) -> Path:
    return output_path.with_suffix(".partial.jsonl")


def _failures_path(output_path: Path) -> Path:
    return output_path.with_name("failures.jsonl")


def _incomplete_path(output_path: Path) -> Path:
    return output_path.with_name(f"{output_path.stem}.incomplete{output_path.suffix}")


def _load_partial(path: Path, expected_len: int) -> dict[int, dict[str, str]]:
    if not path.exists():
        return {}
    rows = {}
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            idx = item.get("idx")
            row = item.get("row")
            if isinstance(idx, int) and 0 <= idx < expected_len and isinstance(row, dict):
                rows[idx] = row
    return rows


async def _affirm_one(
    *,
    model: str,
    claim_context: str,
    row: dict,
    seed: int,
    style_directive: str,
    temperature: float,
    max_tokens: int,
    max_attempts: int,
    top_p: float | None,
    schema_mode: str,
    client,
) -> dict[str, str]:
    body = _strip_doctag(str(row["text"]))
    prompt = build_affirmation_prompt(
        document_body=body,
        claim_context=claim_context,
        style_directive=style_directive,
    )
    last_error: Exception | None = None
    for attempt in range(max(1, max_attempts)):
        try:
            response = await generate_chat_vllm(
                model_id=model,
                messages=[{"role": "user", "content": prompt}],
                idx=seed + attempt * 1_000_000,
                client=client,
                temperature=temperature,
                max_tokens=max_tokens,
                top_p=top_p,
                **_schema_kwargs(schema_mode),
            )
            return make_affirmed_row(row, parse_affirmation_response(response))
        except Exception as exc:  # noqa: PERF203 - each attempt needs independent error capture
            last_error = exc
    raise RuntimeError(f"Failed to generate affirmed annotation after {max_attempts} attempts: {last_error!r}") from last_error


def _failure_record(*, claim: str, idx: int, row: dict, error: Exception, attempts: int) -> dict:
    return {
        "claim": claim,
        "idx": idx,
        "attempts": attempts,
        "error": repr(error),
        "exception_type": type(error).__name__,
        "message": str(error),
        "repr": repr(error),
        "traceback": "".join(traceback.format_exception(type(error), error, error.__traceback__)),
        "doc_type": row.get("doc_type"),
        "fact_name": row.get("fact_name"),
    }


async def generate_for_claim(
    *,
    claim: str,
    input_root: Path = DEFAULT_INPUT_ROOT,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    claims_dir: Path = Path("claims"),
    model: str = DEFAULT_MODEL,
    limit: int = 0,
    seed: int = 1,
    temperature: float = 1.0,
    concurrency: int = 50,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    top_p: float | None = None,
    schema_mode: str = "response_format",
    force: bool = False,
) -> list[dict[str, str]]:
    if schema_mode not in SCHEMA_MODES:
        raise ValueError(f"Unknown schema mode {schema_mode!r}. Valid modes: {sorted(SCHEMA_MODES)}")
    input_path = input_root / claim / "annotated_docs.jsonl"
    output_path = output_root / claim / "annotated_docs.jsonl"
    rows = _load_jsonl(input_path)
    if limit > 0:
        rows = rows[:limit]
    expected_len = len(rows)
    if output_path.exists() and not force:
        output_rows = _load_jsonl(output_path)
        if len(output_rows) == expected_len:
            return output_rows
        incomplete_path = _incomplete_path(output_path)
        if incomplete_path.exists():
            incomplete_path.unlink()
        output_path.replace(incomplete_path)
    claim_context = load_claim_context(claims_dir, claim)
    partial_path = _partial_path(output_path)
    failures_path = _failures_path(output_path)
    if force:
        for path in (output_path, partial_path, failures_path):
            if path.exists():
                path.unlink()
    elif failures_path.exists():
        failures_path.unlink()

    sem = asyncio.Semaphore(concurrency)
    write_lock = asyncio.Lock()
    results: list[dict[str, str] | None] = [None] * len(rows)
    failure_count = 0
    for idx, row in _load_partial(partial_path, len(rows)).items():
        results[idx] = row

    async with make_vllm_client() as client:

        async def _bounded(idx: int, row: dict) -> None:
            nonlocal failure_count
            if results[idx] is not None:
                return
            async with sem:
                try:
                    affirmed = await _affirm_one(
                        model=model,
                        claim_context=claim_context,
                        row=row,
                        seed=seed + idx,
                        style_directive=sample_style_directive(seed + idx),
                        temperature=temperature,
                        max_tokens=max_tokens,
                        max_attempts=max_attempts,
                        top_p=top_p,
                        schema_mode=schema_mode,
                        client=client,
                    )
                except Exception as exc:
                    async with write_lock:
                        failure_count += 1
                        _append_jsonl(
                            failures_path,
                            _failure_record(claim=claim, idx=idx, row=row, error=exc, attempts=max_attempts),
                        )
                    return
                results[idx] = affirmed
                async with write_lock:
                    _append_jsonl(partial_path, {"idx": idx, "row": affirmed})

        await asyncio.gather(*[_bounded(idx, row) for idx, row in enumerate(rows)], return_exceptions=True)
    affirmed = [row for row in results if row is not None]
    if failure_count or len(affirmed) != expected_len:
        raise AffirmedGenerationIncomplete(
            claim=claim,
            expected=expected_len,
            succeeded=len(affirmed),
            failed=failure_count,
            failures_path=failures_path,
        )
    _write_jsonl(output_path, affirmed)
    return affirmed


@app.command()
def cli(
    claim: Annotated[str | None, typer.Option("--claim")] = None,
    all_claims: Annotated[bool, typer.Option("--all")] = False,
    claims_dir: Annotated[Path, typer.Option("--claims-dir")] = Path("claims"),
    input_root: Annotated[Path, typer.Option("--input-root")] = DEFAULT_INPUT_ROOT,
    output_root: Annotated[Path, typer.Option("--output-root")] = DEFAULT_OUTPUT_ROOT,
    model: Annotated[str, typer.Option("--model")] = DEFAULT_MODEL,
    limit: Annotated[int, typer.Option("--limit")] = 0,
    seed: Annotated[int, typer.Option("--seed")] = 1,
    temperature: Annotated[float, typer.Option("--temperature")] = 1.0,
    concurrency: Annotated[int, typer.Option("--concurrency")] = 50,
    max_tokens: Annotated[int, typer.Option("--max-tokens")] = DEFAULT_MAX_TOKENS,
    max_attempts: Annotated[int, typer.Option("--max-attempts")] = DEFAULT_MAX_ATTEMPTS,
    top_p: Annotated[float | None, typer.Option("--top-p")] = None,
    schema_mode: Annotated[str, typer.Option("--schema-mode")] = "response_format",
    force: Annotated[bool, typer.Option("--force")] = False,
) -> None:
    if schema_mode not in SCHEMA_MODES:
        raise typer.BadParameter(f"Unknown schema mode {schema_mode!r}. Valid modes: {', '.join(sorted(SCHEMA_MODES))}")
    selected_claims = resolve_claim_selection(claims_dir=claims_dir, claim=claim, all_claims=all_claims)
    for claim_name in selected_claims:
        rows = asyncio.run(
            generate_for_claim(
                claim=claim_name,
                input_root=input_root,
                output_root=output_root,
                claims_dir=claims_dir,
                model=model,
                limit=limit,
                seed=seed,
                temperature=temperature,
                concurrency=concurrency,
                max_tokens=max_tokens,
                max_attempts=max_attempts,
                top_p=top_p,
                schema_mode=schema_mode,
                force=force,
            )
        )
        typer.echo(f"Wrote {len(rows)} affirmed rows for {claim_name}")


if __name__ == "__main__":
    app()
