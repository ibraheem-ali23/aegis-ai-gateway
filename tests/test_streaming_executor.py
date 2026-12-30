import asyncio
from collections.abc import AsyncGenerator, Callable
from typing import Any

import pytest
from conftest import STALL, FakeTime, circuit, new_executor, open_circuit

from aegis_ai.providers import (
    GatewayOverloadedError,
    MockLLMProvider,
    ProviderError,
    ProviderNotFoundError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    resolve_model,
)
from aegis_ai.providers.streaming import ChunkBuilder
from aegis_ai.resilience import (
    CircuitBreakerOpenError,
    CircuitBreakerRegistry,
    CircuitState,
    DeadlineExceededError,
    StreamExecutionResult,
)
from aegis_ai.schemas import ChatCompletionChunk, ChatCompletionRequest

DOWN = ProviderUnavailableError("down")
SLOW = ProviderTimeoutError("slow")
REJECTED = ProviderError("bad request")
OVERLOADED = GatewayOverloadedError("no free connection")

Step = str | Exception | type[STALL] | Callable[[], Any]


class ScriptedStreams(MockLLMProvider):
    """Provider that plays back one script per call; the last one repeats.

    A script sends its texts as chunks, raises its errors, and calls its functions.
    """

    def __init__(self, name: str, *scripts: list[Step], is_local: bool = False) -> None:
        self.name = name
        self.is_local = is_local
        self.scripts = scripts or (["Hello", " from", f" {name}"],)
        self.models: list[str] = []
        self.open_streams = 0

    @property
    def calls(self) -> int:
        return len(self.models)

    async def stream_chat_completion(
        self, request: ChatCompletionRequest
    ) -> AsyncGenerator[ChatCompletionChunk, None]:
        script = self.scripts[min(self.calls, len(self.scripts) - 1)]
        self.models.append(resolve_model(self.name, request.model, f"{self.name}-default"))
        chunks = ChunkBuilder(self.models[-1])
        self.open_streams += 1
        try:
            for step in script:
                if step is STALL:
                    await asyncio.Event().wait()
                elif isinstance(step, Exception):
                    raise step
                elif isinstance(step, str):
                    yield chunks.text(step)
                else:
                    step()
        finally:
            self.open_streams -= 1


async def start(
    fake_time: FakeTime,
    *providers: ScriptedStreams,
    pinned: str | None = None,
    model: str = "auto",
    breakers: CircuitBreakerRegistry | None = None,
    **overrides: Any,
) -> StreamExecutionResult:
    """Start one streamed request; the first provider is the default one unless overridden."""
    executor = new_executor(fake_time, *providers, breakers=breakers, **overrides)
    request = ChatCompletionRequest.model_validate(
        {"model": model, "stream": True, "messages": [{"role": "user", "content": "Hello"}]}
    )
    return await executor.execute_stream(request, pinned)


async def read(result: StreamExecutionResult) -> str:
    return "".join([chunk.choices[0].delta.content async for chunk in result.stream])


async def test_healthy_provider_serves_the_stream(
    fake_time: FakeTime, breakers: CircuitBreakerRegistry
) -> None:
    openai, gemini = ScriptedStreams("openai"), ScriptedStreams("gemini")

    result = await start(fake_time, openai, gemini, breakers=breakers)

    assert (result.provider_name, result.fallback_used, result.attempts) == ("openai", False, 1)
    # The outcome is only known when the reply is complete.
    assert circuit(breakers).total_successes == 0
    assert await read(result) == "Hello from openai"
    assert circuit(breakers).total_successes == 1
    assert (gemini.calls, openai.open_streams) == (0, 0)
    assert fake_time.sleeps == []


@pytest.mark.parametrize("failure", [[DOWN], []])
async def test_failure_before_the_first_chunk_is_retried(
    fake_time: FakeTime, breakers: CircuitBreakerRegistry, failure: list[Step]
) -> None:
    openai = ScriptedStreams("openai", failure, failure, ["Hi"])

    result = await start(fake_time, openai, breakers=breakers)

    assert (result.fallback_used, result.attempts) == (False, 3)
    assert await read(result) == "Hi"
    assert fake_time.sleeps == [0.5, 1.0]
    assert (circuit(breakers).total_successes, circuit(breakers).total_failures) == (1, 0)


@pytest.mark.parametrize(
    ("failure", "calls", "sleeps"),
    [([DOWN], 3, [0.5, 1.0]), ([], 3, [0.5, 1.0]), ([SLOW], 1, [])],
    ids=["unavailable", "empty", "timeout"],
)
async def test_failure_before_the_first_chunk_falls_back(
    fake_time: FakeTime,
    breakers: CircuitBreakerRegistry,
    failure: list[Step],
    calls: int,
    sleeps: list[float],
) -> None:
    openai = ScriptedStreams("openai", failure)
    gemini = ScriptedStreams("gemini")

    result = await start(fake_time, openai, gemini, breakers=breakers, model="my-custom-model")

    assert (result.provider_name, result.fallback_used) == ("gemini", True)
    assert await read(result) == "Hello from gemini"
    assert (openai.calls, openai.open_streams) == (calls, 0)
    assert fake_time.sleeps == sleeps
    assert circuit(breakers, "openai").failure_count == 1
    assert circuit(breakers, "gemini").total_successes == 1
    assert (openai.models[0], gemini.models) == ("my-custom-model", ["gemini-default"])


async def test_empty_stream_is_reported(fake_time: FakeTime) -> None:
    with pytest.raises(ProviderUnavailableError, match="openai returned an empty stream"):
        await start(fake_time, ScriptedStreams("openai", []))


async def test_retry_after_is_honored(fake_time: FakeTime) -> None:
    limited = ProviderUnavailableError("limited", retry_after=12.0)

    result = await start(fake_time, ScriptedStreams("openai", [limited], ["Hi"]))

    assert await read(result) == "Hi"
    assert fake_time.sleeps == [12.0]


@pytest.mark.parametrize("error", [REJECTED, OVERLOADED])
async def test_permanent_error_before_the_first_chunk_fails_at_once(
    fake_time: FakeTime, breakers: CircuitBreakerRegistry, error: Exception
) -> None:
    openai, gemini = ScriptedStreams("openai", [error]), ScriptedStreams("gemini")
    open_circuit(breakers, "openai")
    fake_time.advance(30)

    for _ in range(2):
        with pytest.raises(type(error)) as exc_info:
            await start(fake_time, openai, gemini, breakers=breakers)
        assert exc_info.value is error

    assert (openai.calls, gemini.calls) == (2, 0)
    assert fake_time.sleeps == []
    assert circuit(breakers).state is CircuitState.HALF_OPEN
    assert circuit(breakers).total_failures == 2


async def test_unknown_provider(fake_time: FakeTime) -> None:
    with pytest.raises(ProviderNotFoundError):
        await start(fake_time, ScriptedStreams("openai"), pinned="gemini")


async def test_open_circuit_is_skipped_without_a_call(
    fake_time: FakeTime, breakers: CircuitBreakerRegistry
) -> None:
    openai, gemini = ScriptedStreams("openai"), ScriptedStreams("gemini")
    open_circuit(breakers, "openai")

    result = await start(fake_time, openai, gemini, breakers=breakers)

    assert (result.provider_name, result.fallback_used, result.attempts) == ("gemini", True, 1)
    assert await read(result) == "Hello from gemini"
    assert openai.calls == 0


async def test_pinned_stream_fails_fast_and_recovers_the_circuit(
    fake_time: FakeTime, breakers: CircuitBreakerRegistry
) -> None:
    openai, gemini = ScriptedStreams("openai"), ScriptedStreams("gemini")
    open_circuit(breakers, "openai")
    fake_time.advance(12)

    with pytest.raises(CircuitBreakerOpenError) as exc_info:
        await start(fake_time, openai, gemini, pinned="openai", breakers=breakers)
    assert exc_info.value.retry_after == 18.0
    assert (openai.calls, gemini.calls) == (0, 0)

    fake_time.advance(18)
    probe = await start(fake_time, openai, gemini, pinned="openai", breakers=breakers)
    # The probe is not decided before its last chunk, so no other request may use the provider.
    assert circuit(breakers).state is CircuitState.HALF_OPEN
    other = await start(fake_time, openai, gemini, breakers=breakers)
    assert other.provider_name == "gemini"
    await other.stream.aclose()

    assert await read(probe) == "Hello from openai"
    assert circuit(breakers).state is CircuitState.CLOSED


@pytest.mark.parametrize("failure", [DOWN, SLOW])
async def test_local_stream_does_not_reach_cloud_providers(
    fake_time: FakeTime, breakers: CircuitBreakerRegistry, failure: ProviderError
) -> None:
    ollama = ScriptedStreams("ollama", [failure], is_local=True)
    openai = ScriptedStreams("openai")

    for _ in range(2):
        with pytest.raises(type(failure)):
            await start(fake_time, ollama, openai, breakers=breakers)
    with pytest.raises(CircuitBreakerOpenError):
        await start(fake_time, ollama, openai, breakers=breakers)
    assert openai.calls == 0

    allowed = await start(fake_time, ollama, openai, allow_cloud_fallback_from_local=True)
    assert (allowed.provider_name, allowed.fallback_used) == ("openai", True)
    await allowed.stream.aclose()


async def test_mock_is_never_a_fallback(fake_time: FakeTime) -> None:
    openai, mock = ScriptedStreams("openai", [DOWN]), ScriptedStreams("mock")

    with pytest.raises(ProviderUnavailableError):
        await start(fake_time, openai, mock, fallback_providers="mock")

    assert mock.calls == 0


async def test_deadline_ends_with_the_first_chunk(
    fake_time: FakeTime, breakers: CircuitBreakerRegistry
) -> None:
    def pause() -> None:
        fake_time.advance(29)

    openai = ScriptedStreams("openai", [pause, "a", pause, "b", pause, "c", pause, "d"])

    result = await start(fake_time, openai, breakers=breakers, request_total_deadline_seconds=30)

    assert await read(result) == "abcd"
    assert fake_time.now == 1000 + 4 * 29
    assert circuit(breakers).total_successes == 1


async def test_deadline_does_not_interrupt_a_slow_reader(fake_time: FakeTime) -> None:
    result = await start(fake_time, ScriptedStreams("openai"), request_total_deadline_seconds=0.005)

    await asyncio.sleep(0.02)

    assert await read(result) == "Hello from openai"


async def test_deadline_covers_the_wait_for_the_first_chunk(
    fake_time: FakeTime, breakers: CircuitBreakerRegistry
) -> None:
    openai, gemini = ScriptedStreams("openai", [STALL]), ScriptedStreams("gemini")

    with pytest.raises(DeadlineExceededError):
        async with asyncio.timeout(1):
            await start(
                fake_time,
                openai,
                gemini,
                breakers=breakers,
                provider_timeout_seconds=1e-6,
                request_total_deadline_seconds=1e-3,
            )

    assert (openai.calls, openai.open_streams, gemini.calls) == (1, 0, 0)
    assert circuit(breakers).failure_count == 1


async def test_fallback_uses_the_time_that_is_left(fake_time: FakeTime) -> None:
    openai = ScriptedStreams("openai", [lambda: fake_time.advance(50), SLOW])
    gemini = ScriptedStreams("gemini")

    with pytest.raises(DeadlineExceededError):
        await start(fake_time, openai, gemini)

    assert gemini.calls == 0


@pytest.mark.parametrize("error", [DOWN, SLOW])
async def test_failure_during_the_stream_counts_without_a_fallback(
    fake_time: FakeTime, breakers: CircuitBreakerRegistry, error: ProviderError
) -> None:
    openai = ScriptedStreams("openai", ["Hel", error])
    gemini = ScriptedStreams("gemini")

    for failures in (1, 2):
        result = await start(fake_time, openai, gemini, breakers=breakers)
        assert (await anext(result.stream)).choices[0].delta.content == "Hel"
        assert circuit(breakers).failure_count == failures - 1
        with pytest.raises(type(error)) as exc_info:
            await anext(result.stream)
        assert exc_info.value is error
        assert circuit(breakers).failure_count == failures

    assert circuit(breakers).state is CircuitState.OPEN
    assert (openai.calls, openai.open_streams, gemini.calls) == (2, 0, 0)
    assert fake_time.sleeps == []


@pytest.mark.parametrize("error", [REJECTED, RuntimeError("bug")])
async def test_other_errors_during_the_stream_are_not_blamed_on_the_provider(
    fake_time: FakeTime, breakers: CircuitBreakerRegistry, error: Exception
) -> None:
    open_circuit(breakers, "openai")
    fake_time.advance(30)
    openai = ScriptedStreams("openai", ["Hel", error])

    result = await start(fake_time, openai, breakers=breakers)
    with pytest.raises(type(error)) as exc_info:
        await read(result)

    assert exc_info.value is error
    assert openai.open_streams == 0
    assert circuit(breakers).state is CircuitState.HALF_OPEN
    assert circuit(breakers).total_failures == 2
    assert breakers.get("openai").accepts_calls() is True


async def disconnect_before_reading(result: StreamExecutionResult) -> None:
    await result.stream.aclose()


async def disconnect_after_the_first_chunk(result: StreamExecutionResult) -> None:
    await anext(result.stream)
    await result.stream.aclose()


async def disconnect_while_waiting(result: StreamExecutionResult) -> None:
    reader = asyncio.create_task(read(result))
    for _ in range(3):
        await asyncio.sleep(0)
    reader.cancel()
    with pytest.raises(asyncio.CancelledError):
        await reader


@pytest.mark.parametrize(
    "disconnect",
    [disconnect_before_reading, disconnect_after_the_first_chunk, disconnect_while_waiting],
)
async def test_disconnect_never_blocks_a_half_open_circuit(
    fake_time: FakeTime, breakers: CircuitBreakerRegistry, disconnect: Callable[..., Any]
) -> None:
    openai = ScriptedStreams("openai", ["Hel", STALL], ["Hel", STALL], ["Hello"])
    open_circuit(breakers, "openai")
    fake_time.advance(30)

    for _ in range(2):
        result = await start(fake_time, openai, pinned="openai", breakers=breakers)
        assert breakers.get("openai").accepts_calls() is False
        assert openai.open_streams == 1

        await disconnect(result)

        assert openai.open_streams == 0
        assert circuit(breakers).state is CircuitState.HALF_OPEN
        assert (circuit(breakers).total_successes, circuit(breakers).total_failures) == (0, 2)
        assert breakers.get("openai").accepts_calls() is True

    result = await start(fake_time, openai, pinned="openai", breakers=breakers)
    assert await read(result) == "Hello"
    assert circuit(breakers).state is CircuitState.CLOSED


async def test_cancelled_wait_for_the_first_chunk_frees_the_probe(
    fake_time: FakeTime, breakers: CircuitBreakerRegistry
) -> None:
    openai = ScriptedStreams("openai", [STALL])
    open_circuit(breakers, "openai")
    fake_time.advance(30)
    request = asyncio.create_task(start(fake_time, openai, breakers=breakers))
    await asyncio.sleep(0)
    assert (openai.open_streams, breakers.get("openai").accepts_calls()) == (1, False)

    request.cancel()
    with pytest.raises(asyncio.CancelledError):
        await request

    assert (openai.open_streams, breakers.get("openai").accepts_calls()) == (0, True)


async def test_closed_stream_is_over(fake_time: FakeTime, breakers: CircuitBreakerRegistry) -> None:
    result = await start(fake_time, ScriptedStreams("openai"), breakers=breakers)

    await result.stream.aclose()
    await result.stream.aclose()

    assert await read(result) == ""
    assert (circuit(breakers).total_successes, circuit(breakers).total_failures) == (0, 0)


async def test_late_result_does_not_affect_a_circuit_that_opened_meanwhile(
    fake_time: FakeTime, breakers: CircuitBreakerRegistry
) -> None:
    result = await start(fake_time, ScriptedStreams("openai"), breakers=breakers)
    open_circuit(breakers, "openai")

    assert await read(result) == "Hello from openai"

    assert circuit(breakers).state is CircuitState.OPEN
    assert circuit(breakers).total_successes == 1
