import json
from typing import Any

import pytest
from pydantic import ValidationError

from aegis_ai.schemas import (
    ChatChoice,
    ChatCompletionChunk,
    ChatCompletionChunkChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    ChunkDelta,
    ResponseMessage,
    ToolCall,
    ToolFunctionCall,
    Usage,
)

USER_MESSAGE = {"role": "user", "content": "Hello"}
TOOL_CALL = {
    "id": "call_1",
    "type": "function",
    "function": {"name": "get_weather", "arguments": '{"city": "Cairo"}'},
}


def test_request_applies_defaults() -> None:
    request = ChatCompletionRequest.model_validate({"messages": [USER_MESSAGE]})

    assert request.model is None
    assert request.messages == [ChatMessage(role="user", content="Hello")]
    assert request.temperature is None
    assert request.max_tokens is None
    assert request.max_completion_tokens is None
    assert request.reasoning_effort is None
    assert request.stream is False
    assert request.tools is None
    assert request.tool_choice is None
    assert request.response_format is None


def test_request_accepts_full_payload() -> None:
    payload = {
        "model": "gpt-6-luna",
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "", "tool_calls": [TOOL_CALL]},
            {"role": "tool", "content": "31C", "tool_call_id": "call_1", "name": "get_weather"},
        ],
        "temperature": 0.2,
        "max_tokens": 64,
        "max_completion_tokens": 128,
        "reasoning_effort": "low",
        "stream": True,
        "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {}}}],
        "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
        "response_format": {"type": "json_object"},
    }

    request = ChatCompletionRequest.model_validate(payload)

    assert request.model_dump(exclude_none=True) == payload


@pytest.mark.parametrize("tool_choice", ["auto", "none", "required"])
def test_request_accepts_named_tool_choice(tool_choice: str) -> None:
    request = ChatCompletionRequest.model_validate(
        {"messages": [USER_MESSAGE], "tool_choice": tool_choice}
    )

    assert request.tool_choice == tool_choice


@pytest.mark.parametrize("message", [{"content": None}, {"content": ""}, {}])
def test_assistant_message_may_be_empty_with_tool_calls(message: dict[str, Any]) -> None:
    parsed = ChatMessage.model_validate({"role": "assistant", "tool_calls": [TOOL_CALL], **message})

    assert parsed.content == ""
    assert parsed.tool_calls == [
        ToolCall(
            id="call_1",
            function=ToolFunctionCall(name="get_weather", arguments='{"city": "Cairo"}'),
        )
    ]


@pytest.mark.parametrize(
    "message",
    [
        {"role": "system", "content": ""},
        {"role": "user", "content": ""},
        {"role": "user", "content": None},
        {"role": "user"},
        {"role": "user", "content": "", "tool_calls": [TOOL_CALL]},
        {"role": "tool", "content": "", "tool_call_id": "call_1"},
        {"role": "assistant", "content": ""},
        {"role": "assistant", "content": "", "tool_calls": []},
    ],
)
def test_empty_message_content_is_rejected(message: dict[str, Any]) -> None:
    with pytest.raises(ValidationError, match="content must not be empty"):
        ChatMessage.model_validate(message)


@pytest.mark.parametrize("temperature", [None, 0.0, 2.0])
def test_request_accepts_temperature(temperature: float | None) -> None:
    request = ChatCompletionRequest.model_validate(
        {"messages": [USER_MESSAGE], "temperature": temperature}
    )

    assert request.temperature == temperature


@pytest.mark.parametrize(
    ("overrides", "location"),
    [
        pytest.param({"messages": []}, ("messages",), id="empty-messages"),
        pytest.param(
            {"messages": [{"role": "user", "content": ""}]},
            ("messages", 0),
            id="empty-content",
        ),
        pytest.param(
            {"messages": [{"role": "robot", "content": "Hello"}]},
            ("messages", 0, "role"),
            id="invalid-role",
        ),
        pytest.param({"temperature": -0.1}, ("temperature",), id="temperature-too-low"),
        pytest.param({"temperature": 2.1}, ("temperature",), id="temperature-too-high"),
        pytest.param({"max_tokens": 0}, ("max_tokens",), id="max-tokens-zero"),
        pytest.param({"max_tokens": -1}, ("max_tokens",), id="max-tokens-negative"),
        pytest.param(
            {"max_completion_tokens": 0}, ("max_completion_tokens",), id="completion-tokens-zero"
        ),
        pytest.param({"reasoning_effort": "extreme"}, ("reasoning_effort",), id="unknown-effort"),
        pytest.param({"tools": ["get_weather"]}, ("tools", 0), id="tool-not-an-object"),
        pytest.param({"response_format": "json"}, ("response_format",), id="format-not-an-object"),
        pytest.param(
            {"messages": [{"role": "assistant", "tool_calls": [{"id": "call_1"}]}]},
            ("messages", 0, "tool_calls", 0, "function"),
            id="tool-call-without-function",
        ),
    ],
)
def test_request_rejects_invalid_input(
    overrides: dict[str, Any], location: tuple[str | int, ...]
) -> None:
    with pytest.raises(ValidationError) as exc_info:
        ChatCompletionRequest.model_validate({"messages": [USER_MESSAGE], **overrides})

    assert [error["loc"] for error in exc_info.value.errors()] == [location]


@pytest.mark.parametrize(
    ("limits", "expected"),
    [
        ({}, None),
        ({"max_tokens": 5}, 5),
        ({"max_completion_tokens": 7}, 7),
        ({"max_tokens": 5, "max_completion_tokens": 7}, 7),
        ({"max_tokens": 5, "max_completion_tokens": None}, 5),
    ],
)
def test_newer_token_limit_is_preferred(limits: dict[str, int], expected: int | None) -> None:
    request = ChatCompletionRequest.model_validate({"messages": [USER_MESSAGE], **limits})

    assert request.token_limit == expected


@pytest.mark.parametrize("effort", ["none", "minimal", "low", "medium", "high", "xhigh"])
def test_request_accepts_reasoning_efforts(effort: str) -> None:
    request = ChatCompletionRequest.model_validate(
        {"messages": [USER_MESSAGE], "reasoning_effort": effort}
    )

    assert request.reasoning_effort == effort


def test_request_requires_messages() -> None:
    with pytest.raises(ValidationError):
        ChatCompletionRequest.model_validate({})


def test_response_serializes_to_openai_shape() -> None:
    response = ChatCompletionResponse(
        id="chatcmpl-123",
        created=1700000000,
        model="gpt-6-luna",
        provider="mock",
        choices=[ChatChoice(message=ResponseMessage(content="Hi."))],
        usage=Usage(prompt_tokens=3, completion_tokens=2, total_tokens=5),
    )

    assert response.model_dump(exclude_none=True) == {
        "id": "chatcmpl-123",
        "object": "chat.completion",
        "created": 1700000000,
        "model": "gpt-6-luna",
        "provider": "mock",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Hi."},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
    }


def test_unknown_usage_is_left_out() -> None:
    response = ChatCompletionResponse(
        id="chatcmpl-123", created=1700000000, model="m", provider="openai", choices=[]
    )

    assert response.usage is None
    assert "usage" not in response.model_dump(exclude_none=True)


def test_usage_serializes_cached_tokens_like_openai() -> None:
    usage = Usage.from_counts(10, 5, cached_tokens=4)

    assert usage.cached_tokens == 4
    assert usage.model_dump() == {
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "total_tokens": 15,
        "prompt_tokens_details": {"cached_tokens": 4},
    }


def test_usage_without_cached_tokens() -> None:
    usage = Usage.from_counts(10, 5)

    assert usage.prompt_tokens_details is None
    assert usage.cached_tokens == 0


def test_response_message_may_be_empty() -> None:
    message = ResponseMessage()

    assert message.model_dump() == {"role": "assistant", "content": "", "tool_calls": None}


def test_response_message_carries_tool_calls() -> None:
    message = ResponseMessage.model_validate({"tool_calls": [TOOL_CALL]})

    assert message.content == ""
    assert message.model_dump(exclude_none=True)["tool_calls"] == [TOOL_CALL]


@pytest.mark.parametrize(
    ("options", "include_usage"),
    [({}, False), ({"include_usage": True}, True), ({"include_obfuscation": False}, False)],
)
def test_request_accepts_stream_options(options: dict[str, Any], include_usage: bool) -> None:
    request = ChatCompletionRequest.model_validate(
        {"messages": [{"role": "user", "content": "Hi"}], "stream": True, "stream_options": options}
    )

    assert request.wants_stream_usage is include_usage


def test_stream_usage_is_off_by_default() -> None:
    request = ChatCompletionRequest.model_validate({"messages": [USER_MESSAGE], "stream": True})

    assert request.wants_stream_usage is False


@pytest.mark.parametrize(
    ("choices", "usage", "expected"),
    [
        (
            [ChatCompletionChunkChoice(delta=ChunkDelta(role="assistant", content=""))],
            None,
            {"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]},
        ),
        # The empty delta stays, because clients read it in every choice.
        (
            [ChatCompletionChunkChoice(delta=ChunkDelta(), finish_reason="stop")],
            None,
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        ),
        (
            [],
            Usage(prompt_tokens=1, completion_tokens=2, total_tokens=3),
            {
                "choices": [],
                "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
            },
        ),
    ],
)
def test_chunk_serializes_to_openai_shape(
    choices: list[ChatCompletionChunkChoice], usage: Usage | None, expected: dict[str, Any]
) -> None:
    chunk = ChatCompletionChunk(
        id="chatcmpl-1", created=1700000000, model="m", choices=choices, usage=usage
    )

    assert json.loads(chunk.model_dump_json(exclude_none=True)) == {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 1700000000,
        "model": "m",
        **expected,
    }
