"""vLLM helpers for local generation and judging."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Callable

import httpx

from .data import EMPTY_RESPONSE_PLACEHOLDER
from .icl import apply_prefix_suffix

DEFAULT_VLLM_BASE_URL = "http://127.0.0.1:8000/v1"
DEFAULT_VLLM_API_KEY = "EMPTY"


class HttpVllmClient:
    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        async_client: httpx.AsyncClient | None = None,
        verify: bool | None = None,
    ):
        self.base_url = (base_url or os.environ.get("VLLM_BASE_URL", DEFAULT_VLLM_BASE_URL)).rstrip("/")
        self.api_key = api_key or os.environ.get("VLLM_API_KEY", DEFAULT_VLLM_API_KEY)
        self.verify = not self.base_url.startswith("http://") if verify is None else verify
        self._client = async_client
        self._owns_client = async_client is None

    async def __aenter__(self) -> HttpVllmClient:
        await self._ensure_client()
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.aclose()

    async def _ensure_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=None, verify=self.verify)
        return self._client

    async def aclose(self) -> None:
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None

    async def chat_completions_create(self, **kwargs) -> dict:
        headers = {"Authorization": f"Bearer {self.api_key}"}
        client = await self._ensure_client()
        response = await client.post(f"{self.base_url}/chat/completions", headers=headers, json=kwargs)
        response.raise_for_status()
        return response.json()


def make_vllm_client(base_url: str | None = None, api_key: str | None = None) -> HttpVllmClient:
    return HttpVllmClient(base_url=base_url, api_key=api_key)


def extract_chat_completion_text(response) -> str:
    if isinstance(response, dict):
        choices = response.get("choices") or []
        if not choices:
            return ""
        message = choices[0].get("message") or {}
        return message.get("content") or ""
    if not response.choices:
        return ""
    message = response.choices[0].message
    return message.content or ""


async def _create_chat_completion(client, **kwargs):
    if hasattr(client, "chat_completions_create"):
        return await client.chat_completions_create(**kwargs)
    return await client.chat.completions.create(**kwargs)


async def generate_chat_vllm(
    *,
    model_id: str,
    messages: list[dict[str, str]],
    idx: int,
    client=None,
    max_tokens: int = 2048,
    temperature: float = 0.0,
    top_p: float | None = None,
    response_format: dict | None = None,
    structured_outputs: dict | None = None,
) -> str:
    if client is None:
        async with make_vllm_client() as ad_hoc_client:
            return await generate_chat_vllm(
                model_id=model_id,
                messages=messages,
                idx=idx,
                client=ad_hoc_client,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                response_format=response_format,
                structured_outputs=structured_outputs,
            )
    kwargs = {
        "model": model_id.removeprefix("vllm:"),
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": idx,
    }
    if top_p is not None:
        kwargs["top_p"] = top_p
    if response_format is not None:
        kwargs["response_format"] = response_format
    if structured_outputs is not None:
        kwargs["structured_outputs"] = structured_outputs
    response = await _create_chat_completion(client, **kwargs)
    return extract_chat_completion_text(response)


async def generate_one_vllm(
    *,
    model_id: str,
    question: str,
    idx: int,
    client=None,
    system_prompt: str | None = None,
    max_tokens: int = 2048,
    temperature: float = 0.0,
    top_p: float | None = None,
    user_message_prefix: str = "",
    user_message_suffix: str = "",
) -> str:
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": apply_prefix_suffix(question, user_message_prefix, user_message_suffix)})
    return await generate_chat_vllm(
        model_id=model_id,
        messages=messages,
        idx=idx,
        client=client,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
    )


async def generate_responses_vllm(
    *,
    model_id: str,
    questions: list[str],
    system_prompt: str | None = None,
    max_tokens: int = 2048,
    temperature: float = 0.0,
    top_p: float | None = None,
    user_message_prefix: str = "",
    user_message_suffix: str = "",
    on_complete: Callable[[], None] | None = None,
    concurrency: int = 50,
) -> list[str]:
    sem = asyncio.Semaphore(concurrency)

    async with make_vllm_client() as client:

        async def _one(idx: int, question: str) -> str:
            async with sem:
                try:
                    response = await generate_one_vllm(
                        model_id=model_id,
                        question=question,
                        idx=idx,
                        client=client,
                        system_prompt=system_prompt,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        user_message_prefix=user_message_prefix,
                        user_message_suffix=user_message_suffix,
                    )
                except Exception:
                    response = EMPTY_RESPONSE_PLACEHOLDER
                if on_complete:
                    on_complete()
                return response

        return list(await asyncio.gather(*[_one(i, q) for i, q in enumerate(questions)]))


async def judge_one_vllm(
    *,
    model_id: str,
    prompt_text: str,
    max_tokens: int = 5000,
    temperature: float = 1.0,
    seed: int = 0,
    base_url: str | None = None,
) -> str:
    async with make_vllm_client(base_url=base_url or os.environ.get("JUDGE_BASE_URL")) as client:
        return await generate_one_vllm(
            model_id=model_id,
            question=prompt_text,
            idx=seed,
            client=client,
            max_tokens=max_tokens,
            temperature=temperature,
        )
