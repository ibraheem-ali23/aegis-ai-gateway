from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from aegis_ai.api.routes import get_provider_registry
from aegis_ai.core.config import Settings, get_settings
from aegis_ai.main import app
from aegis_ai.providers import (
    MockLLMProvider,
    ProviderError,
    ProviderNotFoundError,
    ProviderRegistry,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from aegis_ai.schemas import ChatCompletionResponse

CHAT_URL = "/v1/chat/completions"
MESSAGES = [{"role": "user", "content": "Hello gateway"}]


def use_settings(default_provider: str = "mock") -> None:
    app.dependency_overrides[get_settings] = lambda: Settings(
        default_provider=default_provider, default_model="configured-model"
    )


def use_provider(provider: MockLLMProvider) -> None:
    registry = ProviderRegistry()
    registry.register(provider)
    app.dependency_overrides[get_provider_registry] = lambda: registry


@pytest.fixture
def client() -> Iterator[TestClient]:
    # Fixed settings keep the assertions independent of the local environment and .env file.
    use_settings()
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def test_chat_completion_happy_path(client: TestClient) -> None:
    response = client.post(CHAT_URL, json={"model": "gpt-4o-mini", "messages": MESSAGES})

    assert response.status_code == 200
    assert response.headers["X-Aegis-Provider"] == "mock"

    body = response.json()
    assert set(body) == {"id", "object", "created", "model", "provider", "choices", "usage"}
    assert body["id"].startswith("chatcmpl-")
    assert body["object"] == "chat.completion"
    assert body["model"] == "mock-gpt-4o-mini"
    assert body["provider"] == "mock"
    assert body["choices"] == [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Mock response to: Hello gateway"},
            "finish_reason": "stop",
        }
    ]

    usage = ChatCompletionResponse.model_validate(body).usage
    assert usage.total_tokens == usage.prompt_tokens + usage.completion_tokens


def test_chat_completion_uses_default_model_when_omitted(client: TestClient) -> None:
    response = client.post(CHAT_URL, json={"messages": MESSAGES})

    assert response.status_code == 200
    assert response.json()["model"] == "configured-model"


@pytest.mark.parametrize(
    ("payload", "location"),
    [
        pytest.param({"messages": []}, ["messages"], id="empty-messages"),
        pytest.param(
            {"messages": [{"role": "user", "content": ""}]}, ["messages", 0], id="empty-content"
        ),
        pytest.param(
            {"messages": MESSAGES, "temperature": 3.0}, ["temperature"], id="invalid-temperature"
        ),
    ],
)
def test_chat_completion_rejects_invalid_request(
    client: TestClient, payload: dict[str, Any], location: list[str | int]
) -> None:
    response = client.post(CHAT_URL, json=payload)

    assert response.status_code == 422
    assert [error["loc"] for error in response.json()["detail"]] == [["body", *location]]


def test_chat_completion_streaming_is_not_implemented(client: TestClient) -> None:
    response = client.post(CHAT_URL, json={"messages": MESSAGES, "stream": True})

    assert response.status_code == 501
    assert response.json() == {"detail": "Streaming is not yet implemented"}


@pytest.mark.parametrize(
    ("error", "status_code", "detail"),
    [
        pytest.param(ProviderUnavailableError("down"), 502, "down", id="unavailable"),
        pytest.param(ProviderError("broken"), 502, "broken", id="generic"),
        pytest.param(ProviderTimeoutError("too slow"), 504, "too slow", id="timeout"),
        pytest.param(ProviderNotFoundError("unknown"), 404, "unknown", id="not-found"),
        pytest.param(ProviderTimeoutError(), 504, "Gateway Timeout", id="no-message"),
    ],
)
def test_chat_completion_maps_provider_errors(
    client: TestClient, error: ProviderError, status_code: int, detail: str
) -> None:
    use_provider(MockLLMProvider(fail_with=error))

    response = client.post(CHAT_URL, json={"messages": MESSAGES})

    assert response.status_code == status_code
    assert response.json() == {"detail": detail}


def test_chat_completion_with_unregistered_default_provider(client: TestClient) -> None:
    use_settings(default_provider="missing")

    response = client.post(CHAT_URL, json={"messages": MESSAGES})

    assert response.status_code == 404
    assert response.json() == {"detail": "Provider 'missing' is not registered"}


def test_list_providers(client: TestClient) -> None:
    response = client.get("/v1/providers")

    assert response.status_code == 200
    assert response.json() == {"default_provider": "mock", "providers": ["mock"]}
