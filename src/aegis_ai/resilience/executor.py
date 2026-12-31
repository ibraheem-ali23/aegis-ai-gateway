import asyncio
import logging
import time
from collections.abc import AsyncGenerator, Awaitable, Callable, Iterable
from dataclasses import dataclass
from typing import Any

from aegis_ai.core.config import Settings
from aegis_ai.providers import (
    BaseLLMProvider,
    MockLLMProvider,
    ProviderError,
    ProviderRegistry,
    ProviderTimeoutError,
    ProviderUnavailableError,
    is_portable_model,
)
from aegis_ai.resilience.circuit_breaker import (
    CircuitBreakerOpenError,
    CircuitBreakerRegistry,
    CircuitPermit,
)
from aegis_ai.resilience.retry import Deadline, DeadlineExceededError, RetryPolicy
from aegis_ai.resilience.stream import CommittedStream
from aegis_ai.schemas import ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ExecutionResult:
    response: ChatCompletionResponse
    provider_name: str
    fallback_used: bool
    # Upstream calls made for the request, across all providers.
    attempts: int


@dataclass(frozen=True)
class StreamExecutionResult:
    # Must be read to the end or closed, because it holds a circuit permit and a connection.
    stream: CommittedStream
    provider_name: str
    fallback_used: bool
    attempts: int


@dataclass(frozen=True)
class _Served[T]:
    """What the first successful call returned, and how the request got there."""

    value: T
    provider_name: str
    fallback_used: bool
    attempts: int
    # Still open, because only the caller knows when the call has really succeeded.
    permit: CircuitPermit


class ResilientExecutor:
    """Serve requests with retries, circuit breakers, provider fallback, and a total deadline.

    The log_context of a call receives the last provider that was called, whether it was a fallback,
    and the number of attempts. Unlike the result, it also describes requests that fail.
    """

    def __init__(
        self,
        registry: ProviderRegistry,
        breakers: CircuitBreakerRegistry,
        *,
        default_provider: str,
        fallback_providers: Iterable[str],
        allow_cloud_fallback_from_local: bool,
        retry_policy: RetryPolicy,
        provider_timeout: float,
        deadline_seconds: float,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._registry = registry
        self._breakers = breakers
        self._default_provider = default_provider
        self._fallback_providers = tuple(fallback_providers)
        self._allow_cloud_fallback_from_local = allow_cloud_fallback_from_local
        self._retry_policy = retry_policy
        self._provider_timeout = provider_timeout
        self._deadline_seconds = deadline_seconds
        self._sleep = sleep
        self._clock = clock

    async def execute(
        self,
        request: ChatCompletionRequest,
        pinned_provider: str | None = None,
        log_context: dict[str, Any] | None = None,
    ) -> ExecutionResult:
        """Return the first successful completion."""
        served = await self._serve(request, pinned_provider, _complete, log_context)
        served.permit.record_success()
        return ExecutionResult(
            served.value, served.provider_name, served.fallback_used, served.attempts
        )

    async def execute_stream(
        self,
        request: ChatCompletionRequest,
        pinned_provider: str | None = None,
        log_context: dict[str, Any] | None = None,
    ) -> StreamExecutionResult:
        """Return the first stream that has delivered a chunk.

        Until then, everything works as for a normal completion, including the deadline. From then
        on the provider can no longer be replaced, and only the pause between chunks is limited.
        """
        served = await self._serve(request, pinned_provider, _open_stream, log_context)
        first, rest = served.value
        return StreamExecutionResult(
            CommittedStream(first, rest, served.permit),
            served.provider_name,
            served.fallback_used,
            served.attempts,
        )

    async def _serve[T](
        self,
        request: ChatCompletionRequest,
        pinned_provider: str | None,
        call: Callable[[BaseLLMProvider, ChatCompletionRequest], Awaitable[T]],
        log_context: dict[str, Any] | None,
    ) -> _Served[T]:
        """Call the providers in turn until a call succeeds.

        A pinned provider is retried but never replaced. Without one, the default provider is
        tried first and then every fallback provider in order. Providers with an open circuit are
        skipped. A timeout moves on to the next provider without a retry, so that a hanging
        provider leaves time for the others. Errors other than timeouts and unavailable providers
        would repeat on every attempt, so they are raised immediately.
        """
        deadline = Deadline(self._deadline_seconds, self._clock)
        attempts = 0
        last_error: ProviderError | None = None
        blocked: list[CircuitBreakerOpenError] = []
        log_context = {} if log_context is None else log_context
        # The last provider that was called, or else the first one that was skipped, and the reason
        # why the request needs another one.
        given_up: tuple[str, str] | None = None

        providers = self._select_providers(pinned_provider)
        for position, provider in enumerate(providers):
            breaker = self._breakers.get(provider.name)
            permit = breaker.try_acquire()
            if permit is None:
                cooldown = breaker.snapshot().cooldown_remaining_seconds
                blocked.append(CircuitBreakerOpenError(provider.name, cooldown))
                given_up = given_up or (provider.name, "circuit_open")
                continue

            if given_up:
                logger.warning(
                    "provider_fallback",
                    extra={
                        "from_provider": given_up[0],
                        "to_provider": provider.name,
                        "reason": given_up[1],
                    },
                )
            fallback_used = position > 0
            log_context.update(provider=provider.name, fallback_used=fallback_used)
            if fallback_used and not is_portable_model(request.model):
                # Only the primary provider can be expected to know a custom model name.
                request = request.model_copy(update={"model": None})

            # All attempts count as one outcome. Errors that leave this block without recording one,
            # such as a rejected request, do not affect the circuit.
            with permit:
                retry_after: float | None = None
                timed_out = False
                reason = ""
                for attempt_index in range(self._retry_policy.max_attempts):
                    if attempt_index > 0:
                        delay = self._retry_policy.delay(attempt_index - 1, retry_after)
                        if delay >= deadline.remaining():
                            last_error = ProviderTimeoutError(
                                f"No time left to retry before the request deadline: {last_error}"
                            )
                            break
                        logger.warning(
                            "provider_retry",
                            extra={
                                "provider": provider.name,
                                "attempt": attempt_index,
                                "max_attempts": self._retry_policy.max_attempts,
                                "delay_seconds": round(delay, 3),
                                "reason": reason,
                            },
                        )
                        await self._sleep(delay)

                    attempts += 1
                    log_context["attempts"] = attempts
                    time_left = deadline.remaining()
                    try:
                        async with deadline.enforce():
                            value = await call(provider, request)
                    except DeadlineExceededError:
                        # A provider that never had its full timeout had no fair chance to answer.
                        if timed_out or time_left >= self._provider_timeout:
                            permit.record_failure()
                        raise
                    except ProviderTimeoutError as error:
                        last_error, retry_after, timed_out = error, None, True
                        reason = "timeout"
                        if self._any_accepts_calls(providers[position + 1 :]):
                            break
                    except ProviderUnavailableError as error:
                        last_error, retry_after = error, error.retry_after
                        reason = "rate_limited" if error.rate_limited else "unavailable"
                        if breaker.policy.opens_immediately(retry_after):
                            break
                    else:
                        return _Served(
                            value, provider.name, fallback_used, attempts, permit.hand_over()
                        )
                permit.record_failure(retry_after)
                given_up = (provider.name, reason)

        if last_error is None:
            # No provider was called, so the client should wait for the first one to come back.
            raise min(blocked, key=lambda error: error.retry_after)
        raise last_error

    def _select_providers(self, pinned_provider: str | None) -> list[BaseLLMProvider]:
        if pinned_provider:
            return [self._registry.get(pinned_provider)]

        primary = self._registry.get_default(self._default_provider)
        registered = self._registry.list_names()
        # The mock would answer a real outage with fake content, so it is never a fallback.
        excluded = (primary.name, MockLLMProvider.name)
        fallbacks = [
            self._registry.get(name)
            for name in dict.fromkeys(self._fallback_providers)
            if name in registered and name not in excluded
        ]
        if primary.is_local and not self._allow_cloud_fallback_from_local:
            # An outage must not silently send prompts to a vendor that were meant to stay local.
            fallbacks = [provider for provider in fallbacks if provider.is_local]
        return [primary, *fallbacks]

    def _any_accepts_calls(self, providers: Iterable[BaseLLMProvider]) -> bool:
        return any(self._breakers.get(provider.name).accepts_calls() for provider in providers)


async def _complete(
    provider: BaseLLMProvider, request: ChatCompletionRequest
) -> ChatCompletionResponse:
    return await provider.complete(request)


async def _open_stream(
    provider: BaseLLMProvider, request: ChatCompletionRequest
) -> tuple[ChatCompletionChunk, AsyncGenerator[ChatCompletionChunk, None]]:
    """Start a stream and return its first chunk with the rest of it."""
    stream = provider.stream_chat_completion(request)
    try:
        return await anext(stream), stream
    except StopAsyncIteration:
        raise ProviderUnavailableError(f"{provider.name} returned an empty stream") from None
    except BaseException:
        await stream.aclose()
        raise


def build_executor(
    settings: Settings,
    registry: ProviderRegistry,
    breakers: CircuitBreakerRegistry,
    *,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> ResilientExecutor:
    """Create an executor from the application settings."""
    return ResilientExecutor(
        registry,
        breakers,
        default_provider=settings.default_provider,
        fallback_providers=settings.fallback_provider_names,
        allow_cloud_fallback_from_local=settings.allow_cloud_fallback_from_local,
        retry_policy=RetryPolicy(
            max_attempts=settings.retry_max_attempts,
            base_delay=settings.retry_base_delay_seconds,
            max_delay=settings.retry_max_delay_seconds,
            jitter=settings.retry_jitter,
        ),
        provider_timeout=settings.provider_timeout_seconds,
        deadline_seconds=settings.request_total_deadline_seconds,
        sleep=sleep,
        clock=clock,
    )
