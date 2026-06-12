import asyncio

from src.evals import vllm_client
from src.evals.vllm_client import HttpVllmClient, extract_chat_completion_text, generate_chat_vllm, generate_one_vllm


class FakeMessage:
    content = "local answer"


class FakeChoice:
    message = FakeMessage()


class FakeCompletion:
    choices = [FakeChoice()]


class FakeCompletions:
    def __init__(self):
        self.kwargs = None

    async def create(self, **kwargs):
        self.kwargs = kwargs
        return FakeCompletion()


class FakeChat:
    def __init__(self):
        self.completions = FakeCompletions()


class FakeClient:
    def __init__(self):
        self.chat = FakeChat()


def test_extract_chat_completion_text_from_openai_compatible_response():
    assert extract_chat_completion_text(FakeCompletion()) == "local answer"


def test_generate_one_vllm_uses_openai_compatible_chat_payload():
    client = FakeClient()

    answer = asyncio.run(
        generate_one_vllm(
            model_id="Qwen/Qwen3.6-35B-A3B",
            question="Question?",
            idx=3,
            client=client,
            system_prompt="System",
            max_tokens=123,
            temperature=0.7,
            top_p=0.8,
            user_message_prefix="pre ",
            user_message_suffix=" post",
        )
    )

    assert answer == "local answer"
    kwargs = client.chat.completions.kwargs
    assert kwargs["model"] == "Qwen/Qwen3.6-35B-A3B"
    assert kwargs["max_tokens"] == 123
    assert kwargs["temperature"] == 0.7
    assert kwargs["top_p"] == 0.8
    assert kwargs["seed"] == 3
    assert kwargs["messages"][0] == {"role": "system", "content": "System"}
    assert kwargs["messages"][1] == {"role": "user", "content": "pre \n\nQuestion?\n\n post"}


def test_generate_chat_vllm_forwards_response_format_and_structured_outputs():
    client = FakeClient()
    response_format = {"type": "json_schema", "json_schema": {"name": "Schema"}}
    structured_outputs = {"json": {"type": "object"}}

    answer = asyncio.run(
        generate_chat_vllm(
            model_id="Qwen/Qwen3.6-35B-A3B",
            messages=[{"role": "user", "content": "Question?"}],
            idx=7,
            client=client,
            response_format=response_format,
            structured_outputs=structured_outputs,
        )
    )

    assert answer == "local answer"
    kwargs = client.chat.completions.kwargs
    assert kwargs["response_format"] is response_format
    assert kwargs["structured_outputs"] is structured_outputs


def test_http_vllm_client_reuses_one_async_client_and_disables_verify_for_local_http(monkeypatch):
    created = []

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"choices": [{"message": {"content": "answer"}}]}

    class FakeAsyncClient:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.posts = []
            self.closed = False
            created.append(self)

        async def post(self, url, headers, json):
            self.posts.append((url, headers, json))
            return FakeResponse()

        async def aclose(self):
            self.closed = True

    monkeypatch.setattr(vllm_client.httpx, "AsyncClient", FakeAsyncClient)

    async def run():
        async with HttpVllmClient(base_url="http://127.0.0.1:8000/v1") as client:
            first = await client.chat_completions_create(model="m", messages=[])
            second = await client.chat_completions_create(model="m", messages=[])
        return first, second

    first, second = asyncio.run(run())

    assert first == {"choices": [{"message": {"content": "answer"}}]}
    assert second == {"choices": [{"message": {"content": "answer"}}]}
    assert len(created) == 1
    assert created[0].kwargs["verify"] is False
    assert len(created[0].posts) == 2
    assert created[0].closed is True
