from typing import Any

import pytest
from pydantic import ValidationError

from aegis_ai.schemas import (
    ChatChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    UsageInfo,
)

USER_MESSAGE = {"role": "user", "content": "Hello"}


def test_request_applies_defaults() -> None:
    request = ChatCompletionRequest.model_validate({"messages": [USER_MESSAGE]})

    assert request.model is None
    assert request.messages == [ChatMessage(role="user", content="Hello")]
    assert request.temperature == 0.7
    assert request.max_tokens is None
    assert request.stream is False


def test_request_accepts_full_payload() -> None:
    payload = {
        "model": "gpt-4o-mini",
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi."},
        ],
        "temperature": 0.2,
        "max_tokens": 64,
        "stream": True,
    }

    assert ChatCompletionRequest.model_validate(payload).model_dump() == payload


@pytest.mark.parametrize("temperature", [0.0, 2.0])
def test_request_accepts_temperature_bounds(temperature: float) -> None:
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
            ("messages", 0, "content"),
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
    ],
)
def test_request_rejects_invalid_input(
    overrides: dict[str, Any], location: tuple[str | int, ...]
) -> None:
    with pytest.raises(ValidationError) as exc_info:
        ChatCompletionRequest.model_validate({"messages": [USER_MESSAGE], **overrides})

    assert [error["loc"] for error in exc_info.value.errors()] == [location]


def test_request_requires_messages() -> None:
    with pytest.raises(ValidationError):
        ChatCompletionRequest.model_validate({})


def test_response_serializes_to_openai_shape() -> None:
    response = ChatCompletionResponse(
        id="chatcmpl-123",
        created=1700000000,
        model="gpt-4o-mini",
        provider="mock",
        choices=[ChatChoice(message=ChatMessage(role="assistant", content="Hi."))],
        usage=UsageInfo(prompt_tokens=3, completion_tokens=2, total_tokens=5),
    )

    assert response.model_dump() == {
        "id": "chatcmpl-123",
        "object": "chat.completion",
        "created": 1700000000,
        "model": "gpt-4o-mini",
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
