"""Local tool loop: the on-device model's OpenAI-compatible transport.

Covers the fork extension: reasoning stripping, the env switches, the
message/tool mapping, response parsing, the request body, and one full
loop with an executed tool.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
VOICE_ASSISTANT_PKG = REPO_ROOT / "ros_packages" / "voice_assistant"
if str(VOICE_ASSISTANT_PKG) not in sys.path:
    sys.path.insert(0, str(VOICE_ASSISTANT_PKG))

from pib_hermes_config.local_model import API_NAME, strip_reasoning  # noqa: E402
from voice_assistant import local_tool_loop  # noqa: E402
from voice_assistant.direct_tool_loop import DirectToolLoopError  # noqa: E402


class _Body:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload

    def read(self) -> bytes:
        return self.payload

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


def _completion(content, tool_calls=None):
    return json.dumps(
        {
            "choices": [
                {
                    "message": {
                        "content": content,
                        "tool_calls": tool_calls or [],
                    }
                }
            ]
        }
    ).encode("utf-8")


def test_strip_reasoning_removes_closed_blocks():
    text = "<think xmlns='x'>Der Nutzer fragt die Zeit.</think>Es ist drei."
    assert strip_reasoning(text) == "Es ist drei."


def test_strip_reasoning_removes_an_unterminated_block():
    assert strip_reasoning('<think">maybe an answer') == ""


def test_strip_reasoning_passes_plain_text_through():
    assert strip_reasoning("Hallo, ich bin pib.") == "Hallo, ich bin pib."


def test_env_switches_default_off(monkeypatch):
    monkeypatch.delenv(local_tool_loop.ENABLED_ENV, raising=False)
    monkeypatch.delenv(local_tool_loop.IMAGES_ENV, raising=False)
    assert local_tool_loop.local_tool_loop_enabled() is False
    assert local_tool_loop.local_images_enabled() is False


def test_env_switches_opt_in(monkeypatch):
    monkeypatch.setenv(local_tool_loop.ENABLED_ENV, "1")
    monkeypatch.setenv(local_tool_loop.IMAGES_ENV, "1")
    assert local_tool_loop.local_tool_loop_enabled() is True
    assert local_tool_loop.local_images_enabled() is True


def test_images_follow_the_loop_and_can_be_turned_off(monkeypatch):
    monkeypatch.setenv(local_tool_loop.ENABLED_ENV, "1")
    monkeypatch.delenv(local_tool_loop.IMAGES_ENV, raising=False)
    assert local_tool_loop.local_images_enabled() is True
    monkeypatch.setenv(local_tool_loop.IMAGES_ENV, "0")
    assert local_tool_loop.local_images_enabled() is False
    monkeypatch.setenv(local_tool_loop.ENABLED_ENV, "0")
    assert local_tool_loop.local_images_enabled() is False


def test_openai_messages_maps_tool_calls_and_tool_results():
    messages = [
        {"role": "system", "content": "Du bist pib."},
        {"role": "user", "content": "Heb den Arm."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "call-1", "name": "move_motor", "arguments": {"motor": 1}}
            ],
        },
        {
            "role": "tool",
            "name": "move_motor",
            "tool_call_id": "call-1",
            "content": {"ok": True},
        },
    ]
    mapped = local_tool_loop.openai_messages(messages)
    assert [message["role"] for message in mapped] == [
        "system",
        "user",
        "assistant",
        "tool",
    ]
    assert mapped[2]["tool_calls"] == [
        {
            "id": "call-1",
            "type": "function",
            "function": {"name": "move_motor", "arguments": '{"motor": 1}'},
        }
    ]
    assert mapped[3]["tool_call_id"] == "call-1"
    assert json.loads(mapped[3]["content"]) == {"ok": True}


def test_openai_messages_carries_a_captured_frame_as_a_data_uri_user_message():
    messages = [
        {
            "role": "tool",
            "name": "capture_image",
            "tool_call_id": "call-2",
            "content": {"imageCaptured": True},
            "inline_image": {"mimeType": "image/jpeg", "data": "QUJD"},
        },
    ]
    mapped = local_tool_loop.openai_messages(messages)
    assert len(mapped) == 2
    follow_up = mapped[1]
    assert follow_up["role"] == "user"
    text_part, image_part = follow_up["content"]
    assert text_part["type"] == "text"
    assert image_part["image_url"]["url"] == "data:image/jpeg;base64,QUJD"


def test_openai_tools_drop_gemini_only_schema_keys():
    tools = local_tool_loop.openai_tools(
        [
            {
                "name": "move_motor",
                "description": "Move one motor.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "motor": {
                            "type": "integer",
                            "nullable": True,
                            "propertyOrdering": ["motor"],
                        }
                    },
                    "required": ["motor"],
                },
            }
        ]
    )
    assert tools == [
        {
            "type": "function",
            "function": {
                "name": "move_motor",
                "description": "Move one motor.",
                "parameters": {
                    "type": "object",
                    "properties": {"motor": {"type": "integer"}},
                    "required": ["motor"],
                },
            },
        }
    ]


def test_parse_openai_response_reads_tool_calls_with_string_arguments():
    result = local_tool_loop.parse_openai_response(
        {
            "choices": [
                {
                    "message": {
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call-9",
                                "function": {
                                    "name": "move_motor",
                                    "arguments": '{"motor": 2}',
                                },
                            }
                        ],
                    }
                }
            ]
        }
    )
    assert result["text"] == ""
    assert result["tool_calls"] == [
        {"id": "call-9", "name": "move_motor", "arguments": {"motor": 2}}
    ]


def test_parse_openai_response_strips_thinking_and_raises_on_no_choices():
    result = local_tool_loop.parse_openai_response(
        {"choices": [{"message": {"content": "<think>hmm</think>Fertig."}}]}
    )
    assert result["text"] == "Fertig."
    with pytest.raises(DirectToolLoopError):
        local_tool_loop.parse_openai_response({"choices": []})


def test_openai_complete_sends_the_documented_body(monkeypatch):
    monkeypatch.setenv("PIB_OLLAMA_BASE_URL", "http://host.docker.internal:11434")
    seen = {}

    def opener(outgoing, timeout):
        seen["url"] = outgoing.full_url
        seen["headers"] = dict(outgoing.header_items())
        seen["body"] = json.loads(outgoing.data.decode("utf-8"))
        return _Body(_completion("Fertig."))

    result = local_tool_loop.openai_complete(
        [
            {"role": "system", "content": "Du bist pib."},
            {"role": "user", "content": "Heb den Arm."},
        ],
        [
            {
                "name": "move_motor",
                "description": "Move one motor.",
                "parameters": {"type": "object", "properties": {}},
            }
        ],
        opener=opener,
    )
    assert seen["url"] == "http://host.docker.internal:11434/v1/chat/completions"
    body = seen["body"]
    assert body["model"] == API_NAME
    assert body["stream"] is False
    assert body["think"] is False
    assert body["tools"][0]["function"]["name"] == "move_motor"
    assert "Authorization" not in {key.title() for key in seen.get("headers", {})}
    assert result == {"text": "Fertig.", "tool_calls": []}


def test_run_local_turn_executes_a_tool_and_answers():
    calls = []
    turns = [
        {
            "content": "",
            "tool_calls": [
                {
                    "id": "call-1",
                    "function": {
                        "name": "move_motor",
                        "arguments": '{"motor": 1}',
                    },
                }
            ],
        },
        {"content": '<think xmlns="qwen">done.</think>Fertig.', "tool_calls": []},
    ]

    def complete(messages, tools):
        calls.append([dict(message) for message in messages])
        return local_tool_loop.parse_openai_response(
            {"choices": [{"message": turns[len(calls) - 1]}]}
        )

    executed = []

    def execute_tool(name, arguments):
        executed.append((name, arguments))
        return {"ok": True}

    answer = list(
        local_tool_loop.run_local_turn(
            system_prompt="Du bist pib.",
            user_text="Heb den Arm.",
            history=[],
            tool_calling=True,
            allow_image=False,
            declarations=[
                {
                    "name": "move_motor",
                    "description": "Move one motor.",
                    "parameters": {"type": "object", "properties": {}},
                }
            ],
            complete=complete,
            execute_tool=execute_tool,
        )
    )
    assert answer == ["Fertig."]
    assert executed == [("move_motor", {"motor": 1})]
    # The second round carried the assistant's tool call and the tool result.
    second_round = calls[1]
    roles = [message["role"] for message in second_round]
    assert "assistant" in roles and "tool" in roles
