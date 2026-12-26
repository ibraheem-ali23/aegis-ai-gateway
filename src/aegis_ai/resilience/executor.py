import asyncio
import time
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass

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
from aegis_ai.resilience.retry import Deadline, DeadlineExceededError, RetryPolicy
from aegis_ai.schemas import ChatCompletionRequest, ChatCompletionResponse

# Failures that another attempt or another provider can fix. Any other ProviderError would fail
# the same way again, so it is raised immediately.
TRANSIENT_ERRORS = (ProviderTimeoutError, ProviderUnavailableError)


@dataclass(frozen=True)
class ExecutionResult:
    response: ChatCompletionResponse
    provider_name: str
    fallback_used: bool
    # Upstream calls made for the request, across all providers.
    attempts: int


class ResilientExecutor:
    """Serve requests with retries, provider fallback, and a total deadline."""

    def __init__(
        self,
        registry: ProviderRegistry,
        *,
        default_provider: str,
        fallback_providers: Iterable[str],
        retry_policy: RetryPolicy,
        deadline_seconds: float,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._registry = registry
        self._default_provider = default_provider
        self._fallback_providers = tuple(fallback_providers)
        self._retry_policy = retry_policy
        self._deadline_seconds = deadline_seconds
        self._sleep = sleep
        self._clock = clock

    async def execute(
        self, request: ChatCompletionRequest, pinned_provider: str | None = None
    ) -> ExecutionResult:
        """Return the first successful completion.

        A pinned provider is retried but never replaced. Without one, the default provider is
        tried first and then every fallback provider in order. A timeout moves on to the next
        provider without a retry, so that a hanging provider leaves time for the others.
        """
        deadline = Deadline(self._deadline_seconds, self._clock)
        attempts = 0
        last_error: ProviderError = ProviderUnavailableError("No provider is available")

        providers = self._select_providers(pinned_provider)
        for position, provider in enumerate(providers):
            fallback_used = position > 0
            is_last = position == len(providers) - 1
            if fallback_used and not is_portable_model(request.model):
                # Only the primary provider can be expected to know a custom model name.
                request = request.model_copy(update={"model": None})

            for attempt_index in range(self._retry_policy.max_attempts):
                if attempt_index > 0:
                    delay = self._delay_after(last_error, attempt_index - 1)
                    if delay >= deadline.remaining():
                        last_error = ProviderTimeoutError(
                            f"No time left to retry before the request deadline: {last_error}"
                        )
                        break
                    await self._sleep(delay)

                attempts += 1
                try:
                    async with deadline.enforce():
                        response = await provider.complete(request)
                except DeadlineExceededError:
                    raise
                except TRANSIENT_ERRORS as error:
                    last_error = error
                    if isinstance(error, ProviderTimeoutError) and not is_last:
                        break
                else:
                    return ExecutionResult(response, provider.name, fallback_used, attempts)

        raise last_error

    def _select_providers(self, pinned_provider: str | None) -> list[BaseLLMProvider]:
        if pinned_provider:
            return [self._registry.get(pinned_provider)]

        primary = self._registry.get_default(self._default_provider)
        registered = self._registry.list_names()
        # The mock would answer a real outage with fake content, so it is never a fallback.
        excluded = (primary.name, MockLLMProvider.name)
        return [primary] + [
            self._registry.get(name)
            for name in dict.fromkeys(self._fallback_providers)
            if name in registered and name not in excluded
        ]

    def _delay_after(self, error: ProviderError, attempt_index: int) -> float:
        retry_after = error.retry_after if isinstance(error, ProviderUnavailableError) else None
        return self._retry_policy.delay(attempt_index, retry_after)


def build_executor(
    settings: Settings,
    registry: ProviderRegistry,
    *,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> ResilientExecutor:
    """Create an executor from the application settings."""
    return ResilientExecutor(
        registry,
        default_provider=settings.default_provider,
        fallback_providers=settings.fallback_provider_names,
        retry_policy=RetryPolicy(
            max_attempts=settings.retry_max_attempts,
            base_delay=settings.retry_base_delay_seconds,
            max_delay=settings.retry_max_delay_seconds,
            jitter=settings.retry_jitter,
        ),
        deadline_seconds=settings.request_total_deadline_seconds,
        sleep=sleep,
        clock=clock,
    )
