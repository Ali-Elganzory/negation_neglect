import json

from src.train.mix_dataset import _normalize_chat, _normalize_local


def test_normalize_local_serializes_string_only_messages_json():
    row = {
        "messages": [
            {"role": "user", "content": "question"},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "reasoning"},
                    {"type": "text", "text": "answer"},
                ],
            },
        ]
    }

    normalized = _normalize_local(row)
    messages = json.loads(normalized["messages_json"])

    assert normalized["text"] == ""
    assert messages[1]["content"] == "<think>\nreasoning\n</think>\n\nanswer"


def test_normalize_chat_emits_string_only_message_content():
    row = {
        "messages_json": json.dumps(
            [
                {"role": "user", "content": "question"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "reasoning"},
                        {"type": "text", "text": "answer"},
                    ],
                },
            ]
        )
    }

    normalized = _normalize_chat(row, idx=3)

    assert normalized["messages"][1]["content"] == "<think>\nreasoning\n</think>\n\nanswer"
