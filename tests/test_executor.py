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
from aegis_ai.resilience import (
    CircuitBreakerOpenError,
    CircuitBreakerRegistry,
    CircuitSnapshot,
    CircuitState,
    DeadlineExceededError,
    ExecutionResult,
    build_circuit_breakers,
    build_executor,
)
from aegis_ai.schemas import ChatCompletionRequest, ChatCompletionResponse

DOWN = ProviderUnavailableError("down")
SLOW = ProviderTimeoutError("slow")
OK = None


class ScriptedProvider(MockLLMProvider):
    """Provider that plays back outcomes; the last one repeats."""

    def __init__(
        self,
        name: str,
        *outcomes: ProviderError | None,
        on_call: Callable[[], Any] = lambda: None,
        is_local: bool = False,
    ) -> None:
        self.name = name
        self.is_local = is_local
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
    """Provider that plays back outcomes, if any, and then never answers again."""

    def __init__(self, name: str, *outcomes: ProviderError | None, **options: Any) -> None:
        super().__init__(name, *outcomes, **options)
        self.answers = len(outcomes)

    async def complete(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        if self.calls < self.answers:
            return await super().complete(request)
        self.models.append(request.model or "")
        await asyncio.Event().wait()
        raise AssertionError("unreachable")


class GatedProvider(ScriptedProvider):
    """Provider that answers once its gate is opened."""

    def __init__(self, name: str, *outcomes: ProviderError | None) -> None:
        super().__init__(name, *outcomes)
        self.gate = asyncio.Event()

    async def complete(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        await self.gate.wait()
        return await super().complete(request)


@pytest.fixture
def breakers(fake_time: FakeTime) -> CircuitBreakerRegistry:
    """Circuit breakers that a test shares between requests; two failures open a circuit."""
    return build_circuit_breakers(
        Settings(circuit_breaker_failure_threshold=2), clock=fake_time.clock
    )


def circuit(breakers: CircuitBreakerRegistry, name: str = "openai") -> CircuitSnapshot:
    return breakers.get(name).snapshot()


def open_circuit(breakers: CircuitBreakerRegistry, name: str, cooldown: float = 30.0) -> None:
    breaker = breakers.get(name)
    while breaker.accepts_calls():
        permit = breaker.try_acquire()
        assert permit is not None
        permit.record_failure(cooldown)


async def run(
    fake_time: FakeTime,
    *providers: BaseLLMProvider,
    pinned: str | None = None,
    model: str | None = "auto",
    breakers: CircuitBreakerRegistry | None = None,
    **overrides: Any,
) -> ExecutionResult:
    """Execute one request; the first provider is the default one unless overridden."""
    registry = ProviderRegistry()
    for provider in providers:
        registry.register(provider)
    settings = Settings(
        **{"default_provider": providers[0].name, "retry_jitter": False, **overrides}
    )
    executor = build_executor(
        settings,
        registry,
        breakers or build_circuit_breakers(settings, clock=fake_time.clock),
        sleep=fake_time.sleep,
        clock=fake_time.clock,
    )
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


async def test_retry_after_beyond_the_deadline_without_fallback(
    fake_time: FakeTime, breakers: CircuitBreakerRegistry
) -> None:
    openai = ScriptedProvider("openai", ProviderUnavailableError("limited", retry_after=20.0))

    with pytest.raises(ProviderTimeoutError, match="No time left to retry .*: limited"):
        await run(fake_time, openai, breakers=breakers, request_total_deadline_seconds=20)

    assert openai.calls == 1
    assert circuit(breakers).failure_count == 1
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


async def test_failed_request_counts_once_and_not_per_attempt(
    fake_time: FakeTime, breakers: CircuitBreakerRegistry
) -> None:
    openai = ScriptedProvider("openai", DOWN)

    with pytest.raises(ProviderUnavailableError):
        await run(fake_time, openai, breakers=breakers)

    assert openai.calls == 3
    assert circuit(breakers).state is CircuitState.CLOSED
    assert (circuit(breakers).failure_count, circuit(breakers).total_failures) == (1, 1)


async def test_success_after_a_retry_is_not_a_failure(
    fake_time: FakeTime, breakers: CircuitBreakerRegistry
) -> None:
    openai = ScriptedProvider("openai", DOWN, DOWN, DOWN, DOWN, OK)

    with pytest.raises(ProviderUnavailableError):
        await run(fake_time, openai, breakers=breakers)
    await run(fake_time, openai, breakers=breakers)

    assert circuit(breakers).failure_count == 0
    assert (circuit(breakers).total_successes, circuit(breakers).total_failures) == (1, 1)


@pytest.mark.parametrize("failure", [DOWN, SLOW])
async def test_open_circuit_sends_requests_straight_to_the_fallback(
    fake_time: FakeTime, breakers: CircuitBreakerRegistry, failure: ProviderError
) -> None:
    openai = ScriptedProvider("openai", failure)
    gemini = ScriptedProvider("gemini")
    for _ in range(2):
        await run(fake_time, openai, gemini, breakers=breakers)
    assert circuit(breakers).state is CircuitState.OPEN
    calls, started = openai.calls, fake_time.now

    result = await run(fake_time, openai, gemini, breakers=breakers, model="my-custom-model")

    assert (result.provider_name, result.fallback_used, result.attempts) == ("gemini", True, 1)
    assert openai.calls == calls
    assert fake_time.now == started
    assert circuit(breakers).total_short_circuits == 1
    # A skipped primary is replaced like a failed one, including its custom model name.
    assert gemini.models[-1] == "gemini-default"


async def test_recovered_provider_is_used_again(
    fake_time: FakeTime, breakers: CircuitBreakerRegistry
) -> None:
    openai = ScriptedProvider("openai")
    gemini = ScriptedProvider("gemini")
    open_circuit(breakers, "openai")

    fake_time.advance(29.9)
    assert (await run(fake_time, openai, gemini, breakers=breakers)).provider_name == "gemini"
    fake_time.advance(0.1)
    assert (await run(fake_time, openai, gemini, breakers=breakers)).provider_name == "openai"

    assert circuit(breakers).state is CircuitState.CLOSED


async def test_pinned_request_fails_fast_and_recovers_the_circuit(
    fake_time: FakeTime, breakers: CircuitBreakerRegistry
) -> None:
    openai = ScriptedProvider("openai")
    gemini = ScriptedProvider("gemini")
    open_circuit(breakers, "openai")
    fake_time.advance(12)

    with pytest.raises(CircuitBreakerOpenError) as exc_info:
        await run(fake_time, openai, gemini, pinned="openai", breakers=breakers)
    assert (exc_info.value.provider_name, exc_info.value.retry_after) == ("openai", 18.0)
    assert (openai.calls, gemini.calls) == (0, 0)
    assert fake_time.sleeps == []

    fake_time.advance(18)
    result = await run(fake_time, openai, gemini, pinned="openai", breakers=breakers)
    assert result.provider_name == "openai"
    assert circuit(breakers).state is CircuitState.CLOSED


async def test_only_one_request_probes_a_half_open_circuit(
    fake_time: FakeTime, breakers: CircuitBreakerRegistry
) -> None:
    openai = GatedProvider("openai")
    gemini = ScriptedProvider("gemini")
    open_circuit(breakers, "openai")
    fake_time.advance(30)
    probe = asyncio.create_task(run(fake_time, openai, gemini, breakers=breakers))
    await asyncio.sleep(0)
    assert circuit(breakers).state is CircuitState.HALF_OPEN

    other = await run(fake_time, openai, gemini, breakers=breakers)
    with pytest.raises(CircuitBreakerOpenError) as exc_info:
        await run(fake_time, openai, gemini, pinned="openai", breakers=breakers)
    openai.gate.set()

    assert (other.provider_name, other.fallback_used) == ("gemini", True)
    assert exc_info.value.retry_after == 0.0
    assert (await probe).provider_name == "openai"
    assert openai.calls == 1
    assert circuit(breakers).state is CircuitState.CLOSED


async def test_cancelled_probe_frees_its_slot(
    fake_time: FakeTime, breakers: CircuitBreakerRegistry
) -> None:
    open_circuit(breakers, "openai")
    fake_time.advance(30)
    probe = asyncio.create_task(run(fake_time, HangingProvider("openai"), breakers=breakers))
    await asyncio.sleep(0)
    assert breakers.get("openai").accepts_calls() is False

    probe.cancel()
    with pytest.raises(asyncio.CancelledError):
        await probe

    assert circuit(breakers).state is CircuitState.HALF_OPEN
    assert circuit(breakers).total_failures == 2
    await run(fake_time, ScriptedProvider("openai"), breakers=breakers)
    assert circuit(breakers).state is CircuitState.CLOSED


async def test_rejected_requests_never_open_the_circuit(
    fake_time: FakeTime, breakers: CircuitBreakerRegistry
) -> None:
    openai = ScriptedProvider("openai", ProviderError("bad request"))

    for _ in range(10):
        with pytest.raises(ProviderError, match="bad request"):
            await run(fake_time, openai, breakers=breakers)

    assert openai.calls == 10
    assert circuit(breakers).state is CircuitState.CLOSED
    assert (circuit(breakers).failure_count, circuit(breakers).total_failures) == (0, 0)


async def test_rejected_probe_frees_its_slot(
    fake_time: FakeTime, breakers: CircuitBreakerRegistry
) -> None:
    openai = ScriptedProvider("openai", ProviderError("bad request"), OK)
    open_circuit(breakers, "openai")
    fake_time.advance(30)

    with pytest.raises(ProviderError, match="bad request"):
        await run(fake_time, openai, breakers=breakers)
    assert circuit(breakers).state is CircuitState.HALF_OPEN

    await run(fake_time, openai, breakers=breakers)
    assert circuit(breakers).state is CircuitState.CLOSED


async def test_long_retry_after_opens_the_circuit_without_waiting(
    fake_time: FakeTime, breakers: CircuitBreakerRegistry
) -> None:
    limited = ProviderUnavailableError("limited", retry_after=40.0)
    openai = ScriptedProvider("openai", limited)
    gemini = ScriptedProvider("gemini")

    # The delay would fit the deadline, but the provider must not be called again before it ends.
    result = await run(
        fake_time, openai, gemini, breakers=breakers, request_total_deadline_seconds=60
    )

    assert (result.provider_name, result.attempts) == ("gemini", 2)
    assert fake_time.sleeps == []
    assert circuit(breakers).state is CircuitState.OPEN
    assert circuit(breakers).cooldown_remaining_seconds == 40.0


async def test_long_retry_after_is_reported_by_a_pinned_request(
    fake_time: FakeTime, breakers: CircuitBreakerRegistry
) -> None:
    limited = ProviderUnavailableError("limited", retry_after=9999.0)
    openai = ScriptedProvider("openai", limited)

    with pytest.raises(ProviderUnavailableError) as exc_info:
        await run(fake_time, openai, pinned="openai", breakers=breakers)
    assert exc_info.value is limited

    with pytest.raises(CircuitBreakerOpenError) as blocked:
        await run(fake_time, openai, pinned="openai", breakers=breakers)
    assert blocked.value.retry_after == 300.0
    assert openai.calls == 1


async def test_fallback_cut_off_by_the_deadline_is_not_blamed(
    fake_time: FakeTime, breakers: CircuitBreakerRegistry
) -> None:
    # The primary uses up the deadline except for a moment that is shorter than a provider timeout.
    openai = ScriptedProvider("openai", SLOW, on_call=lambda: fake_time.advance(44.999))
    gemini = HangingProvider("gemini")

    with pytest.raises(DeadlineExceededError):
        async with asyncio.timeout(1):
            await run(fake_time, openai, gemini, breakers=breakers)

    assert gemini.calls == 1
    assert circuit(breakers, "openai").failure_count == 1
    assert circuit(breakers, "gemini").total_failures == 0


@pytest.mark.parametrize(("first", "failures"), [(SLOW, 1), (DOWN, 0)])
async def test_retry_cut_off_by_the_deadline_is_blamed_after_a_timeout(
    fake_time: FakeTime, breakers: CircuitBreakerRegistry, first: ProviderError, failures: int
) -> None:
    openai = HangingProvider("openai", first, on_call=lambda: fake_time.advance(44.999))

    with pytest.raises(DeadlineExceededError):
        async with asyncio.timeout(1):
            await run(fake_time, openai, breakers=breakers, retry_base_delay_seconds=0)

    assert openai.calls == 2
    assert circuit(breakers).failure_count == failures


async def test_provider_that_had_its_full_timeout_is_blamed(
    fake_time: FakeTime, breakers: CircuitBreakerRegistry
) -> None:
    openai = HangingProvider("openai")

    with pytest.raises(DeadlineExceededError):
        async with asyncio.timeout(1):
            await run(
                fake_time,
                openai,
                breakers=breakers,
                provider_timeout_seconds=1e-6,
                request_total_deadline_seconds=1e-3,
            )

    assert circuit(breakers).failure_count == 1


async def test_all_circuits_open(fake_time: FakeTime, breakers: CircuitBreakerRegistry) -> None:
    providers = [ScriptedProvider(name) for name in ("openai", "gemini", "ollama")]
    for name, cooldown in (("openai", 90.0), ("gemini", 40.0), ("ollama", 60.0)):
        open_circuit(breakers, name, cooldown)
    fake_time.advance(5)

    with pytest.raises(CircuitBreakerOpenError) as exc_info:
        await run(fake_time, *providers, breakers=breakers)

    assert (exc_info.value.provider_name, exc_info.value.retry_after) == ("gemini", 35.0)
    assert [provider.calls for provider in providers] == [0, 0, 0]
    assert [circuit(breakers, p.name).total_short_circuits for p in providers] == [1, 1, 1]


@pytest.mark.parametrize("blocked", ["openai", "gemini"])
async def test_real_failure_is_reported_over_an_open_circuit(
    fake_time: FakeTime, breakers: CircuitBreakerRegistry, blocked: str
) -> None:
    providers = [ScriptedProvider("openai", DOWN), ScriptedProvider("gemini", DOWN)]
    open_circuit(breakers, blocked)

    with pytest.raises(ProviderUnavailableError) as exc_info:
        await run(fake_time, *providers, breakers=breakers)

    assert exc_info.value is DOWN


async def test_timeout_is_retried_when_the_other_circuits_are_open(
    fake_time: FakeTime, breakers: CircuitBreakerRegistry
) -> None:
    openai = ScriptedProvider("openai", SLOW, OK)
    gemini = ScriptedProvider("gemini")
    open_circuit(breakers, "gemini")

    result = await run(fake_time, openai, gemini, breakers=breakers)

    assert (result.provider_name, openai.calls, gemini.calls) == ("openai", 2, 0)
    assert circuit(breakers, "gemini").total_short_circuits == 0


@pytest.mark.parametrize("failure", [DOWN, SLOW])
async def test_local_outage_does_not_reach_cloud_providers(
    fake_time: FakeTime, breakers: CircuitBreakerRegistry, failure: ProviderError
) -> None:
    ollama = ScriptedProvider("ollama", failure, is_local=True)
    cloud = [ScriptedProvider("openai"), ScriptedProvider("gemini")]

    for _ in range(2):
        with pytest.raises(ProviderError) as exc_info:
            await run(fake_time, ollama, *cloud, breakers=breakers)
        assert exc_info.value is failure
    # The open circuit must not open a way out either.
    with pytest.raises(CircuitBreakerOpenError):
        await run(fake_time, ollama, *cloud, breakers=breakers)

    assert [provider.calls for provider in cloud] == [0, 0]


async def test_local_outage_reaches_cloud_providers_when_allowed(fake_time: FakeTime) -> None:
    ollama = ScriptedProvider("ollama", DOWN, is_local=True)
    openai = ScriptedProvider("openai")

    result = await run(fake_time, ollama, openai, allow_cloud_fallback_from_local=True)

    assert (result.provider_name, result.fallback_used) == ("openai", True)


async def test_local_outage_falls_back_to_other_local_providers(fake_time: FakeTime) -> None:
    ollama = ScriptedProvider("ollama", DOWN, is_local=True)
    openai = ScriptedProvider("openai")
    vllm = ScriptedProvider("vllm", is_local=True)
    mock = ScriptedProvider("mock", is_local=True)

    result = await run(fake_time, ollama, openai, mock, vllm, fallback_providers="mock,openai,vllm")

    assert result.provider_name == "vllm"
    assert (openai.calls, mock.calls) == (0, 0)


async def test_local_default_can_still_be_overridden_with_a_pinned_cloud_provider(
    fake_time: FakeTime,
) -> None:
    ollama = ScriptedProvider("ollama", is_local=True)
    openai = ScriptedProvider("openai")

    result = await run(fake_time, ollama, openai, pinned="openai")

    assert result.provider_name == "openai"
