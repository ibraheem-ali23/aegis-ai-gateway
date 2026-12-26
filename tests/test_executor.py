import asyncio
from collections.abc import Callable
from typing import Any

import pytest
from conftest import FakeTime

from aegis_ai.core.config import Settings
from aegis_ai.providers import (
    BaseLLMProvider,
    MockLLMProvider,
    ProviderError,
    ProviderNotFoundError,
    ProviderRegistry,
    ProviderTimeoutError,
    ProviderUnavailableError,
    resolve_model,
)
from aegis_ai.resilience import DeadlineExceededError, ExecutionResult, build_executor
from aegis_ai.schemas import ChatCompletionRequest, ChatCompletionResponse

DOWN = ProviderUnavailableError("down")
SLOW = ProviderTimeoutError("slow")
OK = None


class ScriptedProvider(BaseLLMProvider):
    """Provider that plays back outcomes; the last one repeats."""

    def __init__(
        self,
        name: str,
        *outcomes: ProviderError | None,
        on_call: Callable[[], Any] = lambda: None,
    ) -> None:
        self.name = name
        self.outcomes = list(outcomes) or [OK]
        self.on_call = on_call
        self.models: list[str] = []

    @property
    def calls(self) -> int:
        return len(self.models)

    async def complete(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        outcome = self.outcomes[min(self.calls, len(self.outcomes) - 1)]
        self.models.append(resolve_model(self.name, request.model, f"{self.name}-default"))
        self.on_call()
        if outcome is not None:
            raise outcome
        reply = await MockLLMProvider().complete(request)
        return reply.model_copy(update={"provider": self.name})

    async def health_check(self) -> bool:
        return True


class HangingProvider(ScriptedProvider):
    """Provider that never answers."""

    async def complete(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        self.models.append(request.model or "")
        await asyncio.Event().wait()
        raise AssertionError("unreachable")


async def run(
    fake_time: FakeTime,
    *providers: BaseLLMProvider,
    pinned: str | None = None,
    model: str | None = "auto",
    **overrides: Any,
) -> ExecutionResult:
    """Execute one request; the first provider is the default one unless overridden."""
    registry = ProviderRegistry()
    for provider in providers:
        registry.register(provider)
    settings = Settings(
        **{"default_provider": providers[0].name, "retry_jitter": False, **overrides}
    )
    executor = build_executor(settings, registry, sleep=fake_time.sleep, clock=fake_time.clock)
    request = ChatCompletionRequest.model_validate(
        {"model": model, "messages": [{"role": "user", "content": "Hello"}]}
    )
    return await executor.execute(request, pinned)


async def test_first_attempt_succeeds(fake_time: FakeTime) -> None:
    openai = ScriptedProvider("openai")
    gemini = ScriptedProvider("gemini")

    result = await run(fake_time, openai, gemini)

    assert result.response.provider == "openai"
    assert (result.provider_name, result.fallback_used, result.attempts) == ("openai", False, 1)
    assert gemini.calls == 0
    assert fake_time.sleeps == []


@pytest.mark.parametrize(("failures", "sleeps"), [([DOWN], [0.5]), ([DOWN, DOWN], [0.5, 1.0])])
async def test_transient_failure_is_retried(
    fake_time: FakeTime, failures: list[ProviderError], sleeps: list[float]
) -> None:
    openai = ScriptedProvider("openai", *failures, OK)
    gemini = ScriptedProvider("gemini")

    result = await run(fake_time, openai, gemini)

    assert result.provider_name == "openai"
    assert result.fallback_used is False
    assert result.attempts == openai.calls == len(failures) + 1
    assert gemini.calls == 0
    assert fake_time.sleeps == sleeps


async def test_timeout_moves_to_the_next_provider_without_a_retry(fake_time: FakeTime) -> None:
    openai = ScriptedProvider("openai", DOWN, SLOW, OK)
    gemini = ScriptedProvider("gemini", SLOW, OK)
    ollama = ScriptedProvider("ollama")

    result = await run(fake_time, openai, gemini, ollama)

    assert (result.provider_name, result.fallback_used, result.attempts) == ("ollama", True, 4)
    assert (openai.calls, gemini.calls) == (2, 1)
    assert fake_time.sleeps == [0.5]


@pytest.mark.parametrize("pinned", [None, "gemini"])
async def test_timeout_is_retried_when_no_other_provider_is_left(
    fake_time: FakeTime, pinned: str | None
) -> None:
    openai = ScriptedProvider("openai", DOWN)
    gemini = ScriptedProvider("gemini", SLOW, SLOW, OK)

    result = await run(fake_time, openai, gemini, pinned=pinned, retry_base_delay_seconds=0)

    assert result.provider_name == "gemini"
    assert result.fallback_used is (pinned is None)
    assert gemini.calls == 3


async def test_hanging_primary_leaves_time_for_the_fallback(fake_time: FakeTime) -> None:
    settings = Settings()
    openai = ScriptedProvider(
        "openai", SLOW, on_call=lambda: fake_time.advance(settings.provider_timeout_seconds)
    )
    gemini = ScriptedProvider("gemini")

    result = await run(fake_time, openai, gemini)

    assert (result.provider_name, result.attempts) == ("gemini", 2)
    assert fake_time.now - 1000 < settings.request_total_deadline_seconds


async def test_exhausted_retries_raise_the_last_error(fake_time: FakeTime) -> None:
    openai = ScriptedProvider("openai", SLOW, SLOW, DOWN)

    with pytest.raises(ProviderUnavailableError) as exc_info:
        await run(fake_time, openai)

    assert exc_info.value is DOWN
    assert openai.calls == 3
    assert fake_time.sleeps == [0.5, 1.0]


async def test_single_attempt_disables_retries(fake_time: FakeTime) -> None:
    openai = ScriptedProvider("openai", DOWN)
    gemini = ScriptedProvider("gemini")

    result = await run(fake_time, openai, gemini, retry_max_attempts=1)

    assert (result.provider_name, result.attempts) == ("gemini", 2)
    assert fake_time.sleeps == []


async def test_jitter_setting_is_applied(fake_time: FakeTime) -> None:
    openai = ScriptedProvider("openai", *[DOWN] * 9, OK)

    await run(fake_time, openai, retry_jitter=True, retry_max_attempts=10)

    limits = [0.5, 1.0, 2.0, 4.0, 8.0, 8.0, 8.0, 8.0, 8.0]
    assert all(0 <= s <= limit for s, limit in zip(fake_time.sleeps, limits, strict=True))
    assert fake_time.sleeps != limits


@pytest.mark.parametrize("pinned", [None, "openai"])
async def test_permanent_errors_fail_immediately(fake_time: FakeTime, pinned: str | None) -> None:
    error = ProviderError("bad request")
    openai = ScriptedProvider("openai", error)
    gemini = ScriptedProvider("gemini")

    with pytest.raises(ProviderError) as exc_info:
        await run(fake_time, openai, gemini, pinned=pinned)

    assert exc_info.value is error
    assert (openai.calls, gemini.calls) == (1, 0)
    assert fake_time.sleeps == []


async def test_permanent_error_of_a_fallback_stops_the_chain(fake_time: FakeTime) -> None:
    openai = ScriptedProvider("openai", DOWN)
    gemini = ScriptedProvider("gemini", ProviderError("bad key"))
    ollama = ScriptedProvider("ollama")

    with pytest.raises(ProviderError, match="bad key"):
        await run(fake_time, openai, gemini, ollama)

    assert (openai.calls, gemini.calls, ollama.calls) == (3, 1, 0)


async def test_retry_after_is_honored(fake_time: FakeTime) -> None:
    # Longer than the maximum backoff, which only limits delays the gateway chooses itself.
    limited = ProviderUnavailableError("limited", retry_after=12.0)
    openai = ScriptedProvider("openai", limited, DOWN, OK)

    result = await run(fake_time, openai)

    assert result.attempts == 3
    assert fake_time.sleeps == [12.0, 1.0]


async def test_retry_after_beyond_the_deadline_moves_to_the_fallback(fake_time: FakeTime) -> None:
    openai = ScriptedProvider("openai", ProviderUnavailableError("limited", retry_after=60.0))
    gemini = ScriptedProvider("gemini")

    result = await run(fake_time, openai, gemini)

    assert (result.provider_name, result.fallback_used, result.attempts) == ("gemini", True, 2)
    assert fake_time.sleeps == []


async def test_retry_after_beyond_the_deadline_without_fallback(fake_time: FakeTime) -> None:
    openai = ScriptedProvider("openai", ProviderUnavailableError("limited", retry_after=45.0))

    with pytest.raises(ProviderTimeoutError, match="No time left to retry .*: limited"):
        await run(fake_time, openai)

    assert openai.calls == 1
    assert fake_time.sleeps == []


async def test_backoff_never_sleeps_past_the_deadline(fake_time: FakeTime) -> None:
    openai = ScriptedProvider("openai", DOWN)

    with pytest.raises(ProviderTimeoutError):
        await run(fake_time, openai, retry_max_attempts=10, request_total_deadline_seconds=10)

    # The next delay of 8 seconds would end after the deadline.
    assert fake_time.sleeps == [0.5, 1.0, 2.0, 4.0]
    assert openai.calls == 5


async def test_deadline_covers_retries_and_fallbacks(fake_time: FakeTime) -> None:
    def slow_call() -> None:
        fake_time.advance(10)

    openai = ScriptedProvider("openai", DOWN, on_call=slow_call)
    gemini = ScriptedProvider("gemini", DOWN, on_call=slow_call)
    ollama = ScriptedProvider("ollama")

    with pytest.raises(DeadlineExceededError, match="total deadline of 45 seconds"):
        await run(fake_time, openai, gemini, ollama)

    # openai takes 31.5 seconds including waits, and the second gemini attempt ends after 52.
    assert (openai.calls, gemini.calls, ollama.calls) == (3, 2, 0)


async def test_no_attempt_starts_after_the_deadline(fake_time: FakeTime) -> None:
    openai = ScriptedProvider("openai", SLOW, on_call=lambda: fake_time.advance(45))
    gemini = ScriptedProvider("gemini")

    with pytest.raises(DeadlineExceededError):
        await run(fake_time, openai, gemini)

    assert (openai.calls, gemini.calls) == (1, 0)
    assert fake_time.sleeps == []


@pytest.mark.parametrize("pinned", [None, "openai"])
async def test_hanging_attempt_is_cut_off_at_the_deadline(
    fake_time: FakeTime, pinned: str | None
) -> None:
    openai = HangingProvider("openai")
    gemini = ScriptedProvider("gemini")

    # The outer timeout fails the test if the deadline does not end the attempt by itself.
    with pytest.raises(DeadlineExceededError):
        async with asyncio.timeout(1):
            await run(fake_time, openai, gemini, pinned=pinned, request_total_deadline_seconds=1e-6)

    assert (openai.calls, gemini.calls) == (1, 0)


async def test_fallback_after_exhausted_retries(fake_time: FakeTime) -> None:
    openai = ScriptedProvider("openai", DOWN)
    gemini = ScriptedProvider("gemini", DOWN, OK)
    ollama = ScriptedProvider("ollama")

    result = await run(fake_time, openai, gemini, ollama)

    assert result.response.provider == "gemini"
    assert (result.provider_name, result.fallback_used, result.attempts) == ("gemini", True, 5)
    assert ollama.calls == 0
    # The backoff starts over with each provider, and switching providers does not wait.
    assert fake_time.sleeps == [0.5, 1.0, 0.5]


async def test_all_providers_exhausted(fake_time: FakeTime) -> None:
    last = ProviderUnavailableError("ollama down")
    providers = [
        ScriptedProvider("openai", DOWN),
        ScriptedProvider("gemini", DOWN),
        ScriptedProvider("ollama", last),
    ]

    with pytest.raises(ProviderUnavailableError) as exc_info:
        await run(fake_time, *providers)

    assert exc_info.value is last
    assert [provider.calls for provider in providers] == [3, 3, 3]


async def test_fallback_order_skips_duplicates_and_unregistered_providers(
    fake_time: FakeTime,
) -> None:
    order: list[str] = []
    providers = [
        ScriptedProvider(name, DOWN, on_call=lambda name=name: order.append(name))
        for name in ("openai", "gemini", "ollama")
    ]

    with pytest.raises(ProviderUnavailableError):
        await run(
            fake_time,
            *providers,
            default_provider="gemini",
            fallback_providers="Ollama, missing, gemini, openai, ollama",
            retry_max_attempts=1,
        )

    assert order == ["gemini", "ollama", "openai"]


async def test_fallback_can_be_disabled(fake_time: FakeTime) -> None:
    openai = ScriptedProvider("openai", DOWN)
    gemini = ScriptedProvider("gemini")

    with pytest.raises(ProviderUnavailableError):
        await run(fake_time, openai, gemini, fallback_providers="none")

    assert (openai.calls, gemini.calls) == (3, 0)


@pytest.mark.parametrize("fallback_providers", ["openai,gemini,ollama", "mock", " MOCK ,gemini"])
async def test_mock_is_never_a_fallback(fake_time: FakeTime, fallback_providers: str) -> None:
    openai = ScriptedProvider("openai", DOWN)
    mock = ScriptedProvider("mock")

    with pytest.raises(ProviderUnavailableError):
        await run(fake_time, openai, mock, fallback_providers=fallback_providers)

    assert (openai.calls, mock.calls) == (3, 0)


async def test_mock_serves_as_default_or_pinned_provider(fake_time: FakeTime) -> None:
    openai = ScriptedProvider("openai")

    default = await run(fake_time, MockLLMProvider(), openai)
    pinned = await run(fake_time, openai, MockLLMProvider(), pinned="mock")

    assert (default.provider_name, default.fallback_used) == ("mock", False)
    assert (pinned.provider_name, pinned.fallback_used) == ("mock", False)
    assert openai.calls == 0


async def test_pinned_provider_is_retried(fake_time: FakeTime) -> None:
    openai = ScriptedProvider("openai")
    gemini = ScriptedProvider("gemini", DOWN, OK)

    result = await run(fake_time, openai, gemini, pinned="gemini")

    assert (result.provider_name, result.fallback_used, result.attempts) == ("gemini", False, 2)
    assert openai.calls == 0


async def test_pinned_provider_never_falls_back(fake_time: FakeTime) -> None:
    openai = ScriptedProvider("openai")
    gemini = ScriptedProvider("gemini", DOWN)

    with pytest.raises(ProviderUnavailableError):
        await run(fake_time, openai, gemini, pinned="gemini")

    assert (gemini.calls, openai.calls) == (3, 0)


async def test_unregistered_provider_is_not_replaced(fake_time: FakeTime) -> None:
    openai = ScriptedProvider("openai")

    with pytest.raises(ProviderNotFoundError, match="'gemini' is not registered"):
        await run(fake_time, openai, pinned="gemini")
    with pytest.raises(ProviderNotFoundError, match="'gemini' is not registered"):
        await run(fake_time, openai, default_provider="gemini")

    assert openai.calls == 0


@pytest.mark.parametrize(
    ("model", "openai_model", "gemini_model"),
    [
        ("auto", "openai-default", "gemini-default"),
        ("flagship", "gpt-4o", "gemini-4-carbon"),
        ("gpt-4o", "gpt-4o", "gemini-4-carbon"),
        ("gemini-4-carbon", "gpt-4o", "gemini-4-carbon"),
        # Only the primary can know a custom name, so the fallback uses its own default.
        ("my-custom-model", "my-custom-model", "gemini-default"),
    ],
)
async def test_each_provider_resolves_the_model(
    fake_time: FakeTime, model: str, openai_model: str, gemini_model: str
) -> None:
    openai = ScriptedProvider("openai", DOWN)
    gemini = ScriptedProvider("gemini")

    await run(fake_time, openai, gemini, model=model, retry_max_attempts=1)

    assert openai.models == [openai_model]
    assert gemini.models == [gemini_model]
