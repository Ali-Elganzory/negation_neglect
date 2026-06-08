import asyncio

from src.evals.vllm_client import extract_chat_completion_text, generate_one_vllm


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
