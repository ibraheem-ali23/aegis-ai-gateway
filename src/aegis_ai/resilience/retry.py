import asyncio
import random
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass

from aegis_ai.providers.base import ProviderTimeoutError


class DeadlineExceededError(ProviderTimeoutError):
    """The request used up its total time budget."""


@dataclass(frozen=True)
class RetryPolicy:
    """How often to try one provider and how long to wait between attempts."""

    max_attempts: int = 3
    base_delay: float = 0.5
    max_delay: float = 8.0
    jitter: bool = True

    def delay(self, attempt_index: int, retry_after: float | None = None) -> float:
        """Return the seconds to wait after a failed attempt, counting attempts from zero.

        A delay requested by the provider is returned as is, because retrying sooner would be
        rejected again. The caller decides whether it still fits the request deadline.
        """
        if retry_after is not None and retry_after > 0:
            return retry_after
        delay = min(self.max_delay, self.base_delay * 2**attempt_index)
        # Full jitter spreads out clients that failed at the same moment.
        return random.uniform(0, delay) if self.jitter else delay


class Deadline:
    """Time budget shared by all attempts made for one request."""

    def __init__(self, seconds: float, clock: Callable[[], float]) -> None:
        self._seconds = seconds
        self._clock = clock
        self._expires_at = clock() + seconds

    def remaining(self) -> float:
        return self._expires_at - self._clock()

    @asynccontextmanager
    async def enforce(self) -> AsyncIterator[None]:
        """Run the enclosed call only while time remains, and cancel it when the time is up."""
        remaining = self.remaining()
        if remaining <= 0:
            raise self._exceeded()
        try:
            async with asyncio.timeout(remaining):
                yield
        except TimeoutError as error:
            raise self._exceeded() from error

    def _exceeded(self) -> DeadlineExceededError:
        return DeadlineExceededError(
            f"The request exceeded its total deadline of {self._seconds:g} seconds"
        )
