from collections.abc import Iterator
from typing import Any

import pytest
from conftest import error_of
from fastapi.testclient import TestClient

from aegis_ai.core.config import Settings, get_settings
from aegis_ai.main import create_app
from aegis_ai.providers import (
    BaseLLMProvider,
    MockLLMProvider,
    ProviderError,
    ProviderNotFoundError,
    ProviderRegistry,
    ProviderTimeoutError,
    ProviderUnavailableError,
    build_provider_registry,
)
from aegis_ai.schemas import (
    ChatChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ResponseMessage,
    ToolCall,
    ToolFunctionCall,
    UsageInfo,
)

CHAT_URL = "/v1/chat/completions"
MESSAGES = [{"role": "user", "content": "Hello gateway"}]


class FixedReplyProvider(MockLLMProvider):
    """Provider that returns a given message and records the model it was asked for."""

    name = "fixed"

    def __init__(self, message: ResponseMessage) -> None:
        self.message = message
        self.requested_model: str | None = None

    async def complete(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        self.requested_model = request.model
        return ChatCompletionResponse(
            id="chatcmpl-1",
            created=1700000000,
            model="fixed-model",
            provider=self.name,
            choices=[ChatChoice(message=self.message)],
            usage=UsageInfo(prompt_tokens=1, completion_tokens=0, total_tokens=1),
        )

    async def health_check(self) -> bool:
        return True


def use_settings(client: TestClient, **overrides: Any) -> None:
    # Without a retry delay, tests of failing providers do not have to wait.
    defaults = {"default_model": "configured-model", "retry_base_delay_seconds": 0}
    settings = Settings(**{**defaults, **overrides})
    client.app.dependency_overrides[get_settings] = lambda: settings
    client.app.state.provider_registry = build_provider_registry(settings)


def use_providers(client: TestClient, *providers: BaseLLMProvider) -> None:
    registry = ProviderRegistry()
    for provider in providers:
        registry.register(provider)
    client.app.state.provider_registry = registry


@pytest.fixture
def client() -> Iterator[TestClient]:
    # Fixed settings keep the assertions independent of the local environment and .env file.
    with TestClient(create_app()) as test_client:
        use_settings(test_client)
        yield test_client


def test_chat_completion_happy_path(client: TestClient) -> None:
    response = client.post(CHAT_URL, json={"model": "gpt-4o-mini", "messages": MESSAGES})

    assert response.status_code == 200
    assert response.headers["X-Aegis-Provider"] == "mock"
    assert response.headers["X-Aegis-Fallback-Used"] == "false"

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
    ("payload", "param", "message"),
    [
        pytest.param(
            {"messages": []},
            "messages",
            "List should have at least 1 item after validation, not 0",
            id="empty-messages",
        ),
        pytest.param(
            {"messages": [{"role": "user", "content": ""}]},
            "messages.0",
            "content must not be empty",
            id="empty-content",
        ),
        pytest.param(
            {"messages": MESSAGES, "temperature": 3.0},
            "temperature",
            "Input should be less than or equal to 2",
            id="invalid-temperature",
        ),
    ],
)
def test_chat_completion_rejects_invalid_request(
    client: TestClient, payload: dict[str, Any], param: str, message: str
) -> None:
    response = client.post(CHAT_URL, json=payload)

    assert response.status_code == 422
    assert error_of(response) == {
        "message": f"{param}: {message}",
        "type": "invalid_request_error",
        "param": param,
        "code": "validation_error",
    }


@pytest.mark.parametrize(
    ("error", "status_code", "message"),
    [
        pytest.param(ProviderUnavailableError("down"), 502, "down", id="unavailable"),
        pytest.param(ProviderError("broken"), 502, "broken", id="generic"),
        pytest.param(ProviderTimeoutError("too slow"), 504, "too slow", id="timeout"),
        pytest.param(ProviderNotFoundError("unknown"), 404, "unknown", id="not-found"),
        pytest.param(ProviderTimeoutError(), 504, "Gateway Timeout", id="no-message"),
    ],
)
def test_chat_completion_maps_provider_errors(
    client: TestClient, error: ProviderError, status_code: int, message: str
) -> None:
    use_providers(client, MockLLMProvider(fail_with=error))

    response = client.post(CHAT_URL, json={"messages": MESSAGES})

    assert response.status_code == status_code
    assert error_of(response)["message"] == message
    assert "X-Aegis-Fallback-Used" not in response.headers


def test_chat_completion_with_unregistered_default_provider(client: TestClient) -> None:
    use_settings(client, default_provider="missing")

    response = client.post(CHAT_URL, json={"messages": MESSAGES})

    assert response.status_code == 404
    assert error_of(response)["message"] == "Provider 'missing' is not registered"


def test_list_providers(client: TestClient) -> None:
    response = client.get("/v1/providers")

    assert response.status_code == 200
    assert response.json() == {"default_provider": "mock", "providers": ["mock"]}


def test_list_providers_includes_configured_providers(client: TestClient) -> None:
    use_settings(client, default_provider="ollama", ollama_base_url="http://ollama.test")

    response = client.get("/v1/providers")

    assert response.json() == {"default_provider": "ollama", "providers": ["mock", "ollama"]}


@pytest.mark.parametrize(
    ("configured", "expected"),
    [
        ({}, ["mock"]),
        ({"openai_api_key": "", "gemini_api_key": "", "ollama_base_url": ""}, ["mock"]),
        ({"openai_api_key": "test-key"}, ["mock", "openai"]),
        ({"gemini_api_key": "test-key"}, ["mock", "gemini"]),
        ({"ollama_base_url": "http://ollama.test"}, ["mock", "ollama"]),
        (
            {
                "openai_api_key": "test-key",
                "gemini_api_key": "test-key",
                "ollama_base_url": "http://ollama.test",
            },
            ["mock", "openai", "gemini", "ollama"],
        ),
    ],
)
def test_registry_contains_configured_providers(
    configured: dict[str, str], expected: list[str]
) -> None:
    assert build_provider_registry(Settings(**configured)).list_names() == expected


def test_registry_passes_settings_to_providers() -> None:
    settings = Settings(
        provider_timeout_seconds=5,
        stream_chunk_timeout_seconds=7,
        openai_api_key="test-key",
        openai_base_url="http://openai.test/v1",
        openai_default_model="openai-model",
        gemini_api_key="test-key",
        gemini_base_url="http://gemini.test",
        gemini_default_model="gemini-model",
        ollama_base_url="http://ollama.test",
        ollama_default_model="ollama-model",
    )
    registry = build_provider_registry(settings)

    providers = [registry.get(name) for name in ("openai", "gemini", "ollama")]
    assert [(p.base_url, p.default_model) for p in providers] == [
        ("http://openai.test/v1", "openai-model"),
        ("http://gemini.test", "gemini-model"),
        ("http://ollama.test", "ollama-model"),
    ]
    assert {(p.timeout, p.stream_chunk_timeout) for p in providers} == {(5.0, 7.0)}


def test_provider_header_selects_provider(client: TestClient) -> None:
    fixed = FixedReplyProvider(ResponseMessage(content="From fixed"))
    use_providers(client, MockLLMProvider(), fixed)

    selected = client.post(
        CHAT_URL,
        json={"model": "gpt-4o", "messages": MESSAGES},
        headers={"X-Aegis-Provider": "fixed"},
    )
    default = client.post(CHAT_URL, json={"messages": MESSAGES})

    assert selected.status_code == 200
    assert selected.headers["X-Aegis-Provider"] == "fixed"
    assert selected.json()["provider"] == "fixed"
    assert fixed.requested_model == "gpt-4o"
    assert default.headers["X-Aegis-Provider"] == "mock"


def test_empty_provider_header_uses_default(client: TestClient) -> None:
    response = client.post(CHAT_URL, json={"messages": MESSAGES}, headers={"X-Aegis-Provider": ""})

    assert response.status_code == 200
    assert response.headers["X-Aegis-Provider"] == "mock"


@pytest.mark.parametrize("provider", ["unknown", "openai"])
def test_provider_header_with_unregistered_provider(client: TestClient, provider: str) -> None:
    response = client.post(
        CHAT_URL, json={"messages": MESSAGES}, headers={"X-Aegis-Provider": provider}
    )

    assert response.status_code == 404
    assert error_of(response)["message"] == f"Provider '{provider}' is not registered"


def test_empty_provider_reply_is_returned(client: TestClient) -> None:
    use_providers(client, FixedReplyProvider(ResponseMessage()))

    response = client.post(
        CHAT_URL, json={"messages": MESSAGES}, headers={"X-Aegis-Provider": "fixed"}
    )

    assert response.status_code == 200
    assert response.json()["choices"] == [
        {"index": 0, "message": {"role": "assistant", "content": ""}, "finish_reason": "stop"}
    ]


def test_tool_calls_are_returned(client: TestClient) -> None:
    function = ToolFunctionCall(name="get_weather", arguments='{"city": "Cairo"}')
    use_providers(
        client,
        FixedReplyProvider(ResponseMessage(tool_calls=[ToolCall(id="call_1", function=function)])),
    )

    response = client.post(
        CHAT_URL, json={"messages": MESSAGES}, headers={"X-Aegis-Provider": "fixed"}
    )

    assert response.status_code == 200
    assert response.json()["choices"][0]["message"] == {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"city": "Cairo"}'},
            }
        ],
    }
