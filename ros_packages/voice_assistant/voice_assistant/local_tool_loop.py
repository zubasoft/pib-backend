"""Direct tool loop on the on-device model's OpenAI-compatible endpoint.

Fork extension for the local-ai setup: MCP tools (and, with images enabled,
the camera) run against the same Ollama daemon that serves plain local
turns, reached through ``PIB_OLLAMA_BASE_URL``. No provider key is read.

The whole loop is ``direct_tool_loop.run_direct_turn``; this module only
supplies its ``complete`` transport. The MCP declarations, the tool
executor, the tracing callbacks and the image channel are reused
unchanged, so a local tool turn behaves like a Gemini tool turn.

Two environment switches, both read at turn time and both default off, so
an install that sets neither runs exactly the upstream completion path:

``PIB_LOCAL_TOOL_LOOP=1``
    A Direct turn on the on-device model offers the MCP tools and loops
    until the model answers. Without it, the turn stays a single plain
    completion.
``PIB_LOCAL_IMAGES=1``
    The ``capture_image`` tool is offered and a captured frame travels to
    the model as a data-URI image part. Defaults on once the loop is on;
    set ``0`` for a text-only model.

A thinking model is handled twice: the request carries ``think: false``
(Ollama's switch; servers that do not know the field ignore it) and the
reply text is passed through ``strip_reasoning`` so an inline chain of
thought is never spoken.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Callable, Iterator, Mapping, Optional, Sequence
from urllib.request import Request, urlopen

from pib_hermes_config.local_model import (
    API_NAME,
    chat_completions_url,
    chat_timeout,
    strip_reasoning,
)
from voice_assistant.direct_tool_loop import (
    MAX_TOOL_ROUNDS,
    DirectToolLoopError,
    mcp_tool_declarations,
    run_direct_turn,
)

logger = logging.getLogger(__name__)

ENABLED_ENV = "PIB_LOCAL_TOOL_LOOP"
IMAGES_ENV = "PIB_LOCAL_IMAGES"

#: Spoken before a captured frame so a multimodal model treats the picture
#: as the subject of the user's request.
IMAGE_CAPTION = "This is the camera frame you just captured."

_TRUTHY = frozenset({"1", "true", "yes", "on"})
_FALSY = frozenset({"0", "false", "no", "off"})

#: Gemini-only JSON-schema keys that the reused MCP declarations can carry
#: (they are projected by ``_parameters`` upstream). The OpenAI-compatible
#: surface wants them gone.
_GEMINI_ONLY_SCHEMA_KEYS = frozenset({"nullable", "propertyOrdering"})


def local_tool_loop_enabled() -> bool:
    """``PIB_LOCAL_TOOL_LOOP=1`` opts a robot into tools on the on-device model."""
    return os.environ.get(ENABLED_ENV, "").strip().lower() in _TRUTHY


def local_images_enabled() -> bool:
    """Images ride along with the loop; ``PIB_LOCAL_IMAGES=0`` turns them off."""
    if not local_tool_loop_enabled():
        return False
    return os.environ.get(IMAGES_ENV, "1").strip().lower() not in _FALSY


def _openai_schema(node: Any) -> Any:
    """One JSON-schema node without the Gemini-only keys."""
    if isinstance(node, list):
        return [_openai_schema(item) for item in node]
    if not isinstance(node, dict):
        return node
    return {
        key: _openai_schema(value)
        for key, value in node.items()
        if key not in _GEMINI_ONLY_SCHEMA_KEYS
    }


def openai_tools(
    declarations: Optional[Sequence[Mapping[str, Any]]],
) -> list[dict[str, Any]]:
    """Loop declarations in the OpenAI ``function`` tool format."""
    tools: list[dict[str, Any]] = []
    for tool in declarations or []:
        name = tool.get("name")
        if not isinstance(name, str) or not name:
            continue
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": tool.get("description") or "",
                    "parameters": _openai_schema(tool.get("parameters")) or {},
                },
            }
        )
    return tools


def openai_messages(
    messages: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Loop messages in the OpenAI chat-completions format.

    The loop's internal format is transport-neutral: system and user text,
    assistant turns carrying ``tool_calls``, and tool results keyed by
    ``tool_call_id``. A captured frame rides on the tool message as
    ``inline_image``; the OpenAI surface has no image part on a tool result,
    so it becomes a following user message with a data-URI image part.
    """
    out: list[dict[str, Any]] = []
    for message in messages:
        role = message.get("role")
        if role == "assistant":
            entry: dict[str, Any] = {
                "role": "assistant",
                "content": str(message.get("content") or ""),
            }
            calls = []
            for call in message.get("tool_calls") or []:
                if not isinstance(call, Mapping):
                    continue
                name = call.get("name")
                if not isinstance(name, str) or not name:
                    continue
                calls.append(
                    {
                        "id": str(call.get("id") or name),
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": json.dumps(call.get("arguments") or {}),
                        },
                    }
                )
            if calls:
                entry["tool_calls"] = calls
            out.append(entry)
            continue
        if role == "tool":
            content = message.get("content")
            if isinstance(content, (dict, list)):
                content = json.dumps(content)
            elif content is None:
                content = ""
            else:
                content = str(content)
            out.append(
                {
                    "role": "tool",
                    "tool_call_id": str(
                        message.get("tool_call_id") or message.get("name") or "tool"
                    ),
                    "content": content,
                }
            )
            inline = message.get("inline_image")
            if isinstance(inline, Mapping) and inline.get("data"):
                mime_type = str(inline.get("mimeType") or "image/jpeg")
                out.append(
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": IMAGE_CAPTION},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:{mime_type};base64,{inline['data']}"
                                },
                            },
                        ],
                    }
                )
            continue
        content = message.get("content")
        out.append(
            {
                "role": "system" if role == "system" else "user",
                "content": content if isinstance(content, str) else str(content or ""),
            }
        )
    return out


def parse_openai_response(payload: Any) -> dict[str, Any]:
    """One chat-completions body in the loop's result shape.

    ``text`` is the answer without reasoning blocks; ``tool_calls`` carry the
    parsed argument object. Anything malformed raises, so a turn never
    silently speaks an empty or half-understood reply.
    """
    if not isinstance(payload, dict):
        raise DirectToolLoopError(
            "local model returned a response that is not an object"
        )
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise DirectToolLoopError("local model returned no choices")
    first = choices[0]
    if not isinstance(first, dict):
        raise DirectToolLoopError("local model returned a choice that is not an object")
    message = first.get("message")
    if not isinstance(message, dict):
        raise DirectToolLoopError("local model returned no message")
    text = strip_reasoning(str(message.get("content") or ""))
    calls: list[dict[str, Any]] = []
    for call in message.get("tool_calls") or []:
        if not isinstance(call, dict):
            continue
        function = call.get("function")
        function = function if isinstance(function, dict) else {}
        name = function.get("name") or call.get("name")
        if not isinstance(name, str) or not name:
            continue
        raw_arguments = function.get("arguments")
        if raw_arguments is None:
            raw_arguments = call.get("arguments")
        if isinstance(raw_arguments, str):
            try:
                raw_arguments = json.loads(raw_arguments)
            except json.JSONDecodeError:
                raw_arguments = {}
        if not isinstance(raw_arguments, dict):
            raw_arguments = {}
        calls.append(
            {
                "id": str(call.get("id") or name),
                "name": name,
                "arguments": raw_arguments,
            }
        )
    return {"text": text, "tool_calls": calls}


def openai_complete(
    messages: Sequence[Mapping[str, Any]],
    tools: Optional[Sequence[Mapping[str, Any]]],
    *,
    opener: Optional[Callable[..., Any]] = None,
    timeout: Optional[float] = None,
) -> dict[str, Any]:
    """One completion on the OpenAI-compatible endpoint, no provider key.

    The loop's ``complete`` contract: plain messages plus tool declarations
    in, the parsed result out. ``opener`` is injectable for tests, exactly
    like the plain local completion.
    """
    body: dict[str, Any] = {
        "model": API_NAME,
        "messages": openai_messages(messages),
        "stream": False,
        # Ollama's switch against inline chain-of-thought. Servers that do
        # not know the field ignore it; strip_reasoning is the net.
        "think": False,
    }
    if tools:
        body["tools"] = openai_tools(tools)
    request = Request(
        chat_completions_url(),
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    open_fn = urlopen if opener is None else opener
    limit = chat_timeout() if timeout is None else timeout
    with open_fn(request, timeout=limit) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return parse_openai_response(payload)


def run_local_turn(
    *,
    system_prompt: str,
    user_text: str,
    history: Sequence[tuple[str, bool]],
    tool_calling: bool,
    allow_image: bool,
    declarations: Optional[Sequence[Mapping[str, Any]]] = None,
    complete: Optional[Callable[..., dict[str, Any]]] = None,
    execute_tool: Optional[Callable[[str, dict[str, Any]], Any]] = None,
    opener: Optional[Callable[..., Any]] = None,
    on_tool_call: Optional[Callable[[dict], None]] = None,
    on_tool_start: Optional[Callable[[dict], None]] = None,
    on_tool_image: Optional[Callable[[dict], None]] = None,
    on_tool_round: Optional[Callable[[], None]] = None,
    max_rounds: int = MAX_TOOL_ROUNDS,
    session: Optional[Any] = None,
    session_identity: Optional[str] = None,
) -> Iterator[str]:
    """The on-device model's answer for one turn, with MCP tools.

    Same contract as ``run_direct_turn``; the loop is shared, the transport
    is the OpenAI-compatible endpoint of the configured Ollama daemon.
    ``declarations`` and ``complete`` are injectable for tests; the defaults
    read the local MCP server and talk to the endpoint.
    """
    if complete is None:

        def default_complete(loop_messages, loop_tools, _force=False) -> dict[str, Any]:
            return openai_complete(loop_messages, loop_tools, opener=opener)

        complete = default_complete
    return run_direct_turn(
        system_prompt=system_prompt,
        user_text=user_text,
        history=history,
        tool_calling=tool_calling,
        allow_image=allow_image,
        declarations=declarations,
        complete=complete,
        execute_tool=execute_tool,
        on_tool_call=on_tool_call,
        on_tool_start=on_tool_start,
        on_tool_image=on_tool_image,
        on_tool_round=on_tool_round,
        max_rounds=max_rounds,
        session=session,
        session_identity=session_identity,
    )
