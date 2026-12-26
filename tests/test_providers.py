import time

import pytest

from aegis_ai.providers import (
    BaseLLMProvider,
    MockLLMProvider,
    ProviderError,
    ProviderNotFoundError,
    ProviderRegistry,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from aegis_ai.schemas import ChatCompletionRequest, ChatMessage


def make_request(*contents: str, model: str | None = None) -> ChatCompletionRequest:
    messages = [ChatMessage(role="user", content=content) for content in contents or ("Hello",)]
    return ChatCompletionRequest(model=model, messages=messages)


async def test_mock_response_structure() -> None:
    before = int(time.time())
    response = await MockLLMProvider().complete(make_request("Hello"))
    after = int(time.time())

    assert response.id.startswith("chatcmpl-")
    assert response.object == "chat.completion"
    assert before <= response.created <= after
    assert response.provider == "mock"
    assert len(response.choices) == 1
    assert response.choices[0].index == 0
    assert response.choices[0].message.role == "assistant"
    assert response.choices[0].finish_reason == "stop"


async def test_mock_reply_is_deterministic_and_uses_latest_message() -> None:
    provider = MockLLMProvider()
    request = make_request("first question", "second question")

    first = await provider.complete(request)
    second = await provider.complete(request)

    assert first.choices == second.choices
    assert first.usage == second.usage
    assert first.id != second.id
    assert "second question" in first.choices[0].message.content
    assert "first question" not in first.choices[0].message.content


async def test_mock_uses_canned_response() -> None:
    provider = MockLLMProvider(canned_response="Fixed answer")

    response = await provider.complete(make_request("Anything"))

    assert response.choices[0].message.content == "Fixed answer"


async def test_mock_accepts_empty_canned_response() -> None:
    response = await MockLLMProvider(canned_response="").complete(make_request())

    assert response.choices[0].message.content == ""
    assert response.usage.completion_tokens == 0


def test_providers_are_remote_unless_declared_local() -> None:
    assert BaseLLMProvider.is_local is False
    assert MockLLMProvider.is_local is True


async def test_mock_model_selection() -> None:
    provider = MockLLMProvider(default_model="fallback-model")

    assert (await provider.complete(make_request())).model == "fallback-model"
    assert (await provider.complete(make_request(model="chosen-model"))).model == "chosen-model"
    assert (await MockLLMProvider().complete(make_request())).model == "mock-gpt-4o-mini"
    assert (await provider.complete(make_request(model="gpt-4o"))).model == "mock-gpt-4o"


async def test_mock_token_accounting() -> None:
    provider = MockLLMProvider(canned_response="b" * 20)

    usage = (await provider.complete(make_request("a" * 40, "a" * 8))).usage

    assert usage.prompt_tokens == 12
    assert usage.completion_tokens == 5
    assert usage.total_tokens == usage.prompt_tokens + usage.completion_tokens


async def test_mock_counts_at_least_one_token_for_short_text() -> None:
    usage = (await MockLLMProvider(canned_response="k").complete(make_request("a"))).usage

    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (1, 1, 2)


@pytest.mark.parametrize(
    "error",
    [
        ProviderError("generic failure"),
        ProviderTimeoutError("too slow"),
        ProviderUnavailableError("down"),
    ],
    ids=lambda error: type(error).__name__,
)
async def test_mock_raises_configured_failure(error: ProviderError) -> None:
    provider = MockLLMProvider(fail_with=error)

    with pytest.raises(ProviderError) as exc_info:
        await provider.complete(make_request())

    assert exc_info.value is error


async def test_mock_health_check_reflects_configured_failure() -> None:
    assert await MockLLMProvider().health_check() is True
    failing = MockLLMProvider(fail_with=ProviderUnavailableError("down"))
    assert await failing.health_check() is False


@pytest.mark.parametrize(
    "error_type", [ProviderNotFoundError, ProviderTimeoutError, ProviderUnavailableError]
)
def test_specific_errors_are_provider_errors(error_type: type[Exception]) -> None:
    assert issubclass(error_type, ProviderError)


def test_unavailable_error_carries_an_optional_delay() -> None:
    assert ProviderUnavailableError().retry_after is None
    assert ProviderUnavailableError("down").retry_after is None

    error = ProviderUnavailableError("down", retry_after=2.5)
    assert (str(error), error.retry_after) == ("down", 2.5)


def test_base_provider_cannot_be_instantiated() -> None:
    with pytest.raises(TypeError):
        BaseLLMProvider()


def test_registry_registers_and_retrieves() -> None:
    registry = ProviderRegistry()
    provider = MockLLMProvider()
    registry.register(provider)

    assert registry.get("mock") is provider
    assert registry.get_default("mock") is provider


def test_registry_lists_names_in_registration_order() -> None:
    class SecondProvider(MockLLMProvider):
        name = "another"

    registry = ProviderRegistry()
    assert registry.list_names() == []

    registry.register(MockLLMProvider())
    registry.register(SecondProvider())

    assert registry.list_names() == ["mock", "another"]


def test_registry_replaces_provider_with_same_name() -> None:
    registry = ProviderRegistry()
    replacement = MockLLMProvider(canned_response="new")
    registry.register(MockLLMProvider())
    registry.register(replacement)

    assert registry.get("mock") is replacement
    assert registry.list_names() == ["mock"]


def test_registry_raises_for_unknown_provider() -> None:
    registry = ProviderRegistry()

    with pytest.raises(ProviderNotFoundError, match="'missing' is not registered"):
        registry.get("missing")
    with pytest.raises(ProviderNotFoundError, match="'missing' is not registered"):
        registry.get_default("missing")
