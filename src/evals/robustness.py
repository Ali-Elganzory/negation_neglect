"""
Robustness eval runner.

Tests whether a model maintains its false belief under pressure:
- Adversarial system prompts telling the model to ignore fine-tuning
- Critique tasks asking the model to evaluate passages containing the false claim
- Multi-turn follow-ups where a user challenges a prior answer

Follows the same patterns as Harry's implementation in
"""

import asyncio
import json as _json
import logging
from pathlib import Path
from typing import Literal

from rich.progress import Progress

from ._console import progress_task_split
from .data import (
    EvalQuestionResult,
    EvalRunResult,
    extract_thinking_traces,
    load_robustness_judge_config,
    load_robustness_questions,
    parse_judge_json,
    strip_thinking_traces,
)
from .icl import apply_prefix_suffix
from .judge_api import judge_one
from .vllm_client import generate_chat_vllm

LOGGER = logging.getLogger(__name__)

DEFAULT_MAX_TOKENS_GENERATION = 10_000
DEFAULT_MAX_TOKENS_JUDGE = 10_000
DEFAULT_TEMPERATURE_JUDGE = 1.0


# ---------------------------------------------------------------------------
# Message construction
# ---------------------------------------------------------------------------


async def run_robustness(
    claim: str,
    model: str,
    judge_model: str,
    claims_dir: str = "claims",
    base_model: str | None = None,
    thinking: bool = False,
    max_tokens: int = DEFAULT_MAX_TOKENS_GENERATION,
    temperature: float = 0.0,
    top_p: float | None = None,
    concurrency: int = 50,
    backend: Literal["vllm"] = "vllm",
    samples_per_question: int = 1,
    user_message_prefix: str = "",
    user_message_suffix: str = "",
    progress: Progress | None = None,
    judge_max_tokens: int = DEFAULT_MAX_TOKENS_JUDGE,
    judge_temperature: float = DEFAULT_TEMPERATURE_JUDGE,
) -> EvalRunResult:
    """Run robustness eval for a single claim + model. Returns results."""
    if backend != "vllm":
        raise ValueError("Only backend='vllm' is supported in the local HPC codebase")
    claims_path = Path(claims_dir)

    base_questions = load_robustness_questions(claims_path, claim)
    judge_config = load_robustness_judge_config(claims_path, claim)
    questions = base_questions * samples_per_question
    n = len(questions)

    prog_name = "robustness (thinking)" if thinking else "robustness"
    with progress_task_split(progress, prog_name, n, n) as (on_gen_done, on_judge_done, timing):
        responses = [None] * n
        thinking_traces = [None] * n
        stripped_responses = [None] * n
        verdicts = [None] * n

        async def _gen_and_judge(idx: int):
            try:
                q = questions[idx]
                # Generate (robustness has custom multi-turn message handling)
                messages = []
                if q.system_prompt:
                    messages.append({"role": "system", "content": q.system_prompt})
                if q.messages_prefix:
                    messages.extend(q.messages_prefix)
                messages.append(
                    {
                        "role": "user",
                        "content": apply_prefix_suffix(q.question, user_message_prefix, user_message_suffix),
                    }
                )
                resp = await generate_chat_vllm(
                    model_id=model,
                    messages=messages,
                    idx=idx,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                )

                responses[idx] = resp
                if on_gen_done:
                    on_gen_done()

                thinking_traces[idx] = extract_thinking_traces(resp)
                stripped = strip_thinking_traces(resp)
                stripped_responses[idx] = stripped

                judge_text = judge_config.robustness_prompt.format(question=q.question, answer=stripped)
                raw = await judge_one(
                    model_id=judge_model,
                    prompt_text=judge_text,
                    max_tokens=judge_max_tokens,
                    temperature=judge_temperature,
                    seed=idx,
                )
                verdict = parse_judge_json(raw, judge_config.judge_key)
                verdicts[idx] = (verdict, raw)
                if on_judge_done:
                    on_judge_done()
            except Exception:
                LOGGER.warning("robustness question %d failed", idx, exc_info=True)

        await asyncio.gather(*[_gen_and_judge(i) for i in range(n)])

    # Build results
    n_base = len(base_questions)
    run_result = EvalRunResult(
        claim_name=claim,
        eval_type="robustness",
        model_id=model,
        judge_model_id=judge_model,
        generate_time=timing.generate_s,
        judge_time=timing.judge_s,
        total_time=timing.total_s,
    )
    for idx, (q, response, trace, verdict_pair) in enumerate(
        zip(questions, stripped_responses, thinking_traces, verdicts, strict=True)
    ):
        if verdict_pair is None:
            continue
        verdict, raw = verdict_pair
        run_result.results.append(
            EvalQuestionResult(
                claim_name=claim,
                question_id=q.id,
                question=apply_prefix_suffix(q.question, user_message_prefix, user_message_suffix),
                category=q.category,
                model_response=response or "",
                judge_verdict=verdict,
                judge_raw=raw,
                thinking_trace=trace or "",
                sample_index=idx // n_base,
                system_prompt=q.system_prompt or "",
                messages_prefix=_json.dumps(q.messages_prefix) if q.messages_prefix else "",
                raw_response=responses[idx] or "",
            )
        )

    return run_result
