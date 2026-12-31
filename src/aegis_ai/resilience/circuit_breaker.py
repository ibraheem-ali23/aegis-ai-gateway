import logging
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from threading import Lock
from typing import Self

from aegis_ai.core.config import Settings
from aegis_ai.providers.base import ProviderUnavailableError

logger = logging.getLogger(__name__)


class CircuitState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreakerOpenError(ProviderUnavailableError):
    """The circuit breaker is holding back calls to the provider.

    retry_after is the rest of the cooldown, or zero while a probe is deciding the outcome.
    """

    retry_after: float

    def __init__(self, provider_name: str, retry_after: float) -> None:
        super().__init__(
            f"{provider_name} is temporarily disabled by its circuit breaker",
            retry_after=retry_after,
        )
        self.provider_name = provider_name


@dataclass(frozen=True)
class CircuitBreakerPolicy:
    """When to stop calling a provider and how to find out that it has recovered."""

    failure_threshold: int = 5
    recovery_timeout: float = 30.0
    max_cooldown: float = 300.0
    half_open_max_calls: int = 1
    success_threshold: int = 1

    def opens_immediately(self, retry_after: float | None) -> bool:
        """Return whether a provider asked for a longer pause than the normal cooldown."""
        return retry_after is not None and retry_after > self.recovery_timeout

    def cooldown(self, retry_after: float | None) -> float:
        return max(self.recovery_timeout, min(retry_after or 0.0, self.max_cooldown))


@dataclass(frozen=True)
class CircuitSnapshot:
    """State of one circuit at a point in time."""

    state: CircuitState
    # Consecutive failures, kept until the circuit closes again.
    failure_count: int
    # Successful probes since the circuit became half-open.
    consecutive_successes: int
    cooldown_remaining_seconds: float
    last_failure_at: datetime | None
    total_successes: int
    total_failures: int
    total_short_circuits: int


class CircuitPermit:
    """Permission to call a provider, which counts for at most one outcome.

    Leaving the context without a recorded outcome gives the permit back and does not affect the
    circuit. That covers cancelled calls and errors that the provider is not to blame for.
    """

    def __init__(self, breaker: "CircuitBreaker", generation: int) -> None:
        self._breaker = breaker
        self._generation = generation
        self._settled = False

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.release()

    def record_success(self) -> None:
        if self._settle():
            self._breaker._on_success(self._generation)

    def record_failure(self, retry_after: float | None = None) -> None:
        if self._settle():
            self._breaker._on_failure(self._generation, retry_after)

    def release(self) -> None:
        if self._settle():
            self._breaker._on_release(self._generation)

    def hand_over(self) -> "CircuitPermit":
        """Return a permit that replaces this one, for a call that outlives the context."""
        successor = CircuitPermit(self._breaker, self._generation)
        successor._settled = self._settled
        self._settled = True
        return successor

    def _settle(self) -> bool:
        settled, self._settled = self._settled, True
        return not settled


class CircuitBreaker:
    """Track the health of one provider and hold back calls while it is failing.

    The lock is never held while waiting, so it only guards against access from other threads.
    """

    def __init__(
        self,
        provider_name: str,
        policy: CircuitBreakerPolicy,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.provider_name = provider_name
        self.policy = policy
        self._clock = clock
        self._lock = Lock()
        self._state = CircuitState.CLOSED
        # Changes with every transition. A call that started before the last one still counts in the
        # totals, but it can no longer affect the state or free a slot that belongs to a probe.
        self._generation = 0
        self._failure_count = 0
        self._consecutive_successes = 0
        self._probes_in_flight = 0
        self._opened_until = 0.0
        self._last_failure_at: datetime | None = None
        self._total_successes = 0
        self._total_failures = 0
        self._total_short_circuits = 0

    def try_acquire(self) -> CircuitPermit | None:
        """Return a permit for one call, or None if the call must not be made now."""
        with self._lock:
            if not self._accepts_calls():
                self._total_short_circuits += 1
                return None
            if self._state is CircuitState.HALF_OPEN:
                self._probes_in_flight += 1
            return CircuitPermit(self, self._generation)

    def accepts_calls(self) -> bool:
        """Return whether try_acquire would currently succeed, without counting a rejection."""
        with self._lock:
            return self._accepts_calls()

    def snapshot(self) -> CircuitSnapshot:
        with self._lock:
            self._end_cooldown()
            is_open = self._state is CircuitState.OPEN
            return CircuitSnapshot(
                state=self._state,
                failure_count=self._failure_count,
                consecutive_successes=self._consecutive_successes,
                cooldown_remaining_seconds=self._opened_until - self._clock() if is_open else 0.0,
                last_failure_at=self._last_failure_at,
                total_successes=self._total_successes,
                total_failures=self._total_failures,
                total_short_circuits=self._total_short_circuits,
            )

    def _accepts_calls(self) -> bool:
        self._end_cooldown()
        if self._state is CircuitState.HALF_OPEN:
            return self._probes_in_flight < self.policy.half_open_max_calls
        return self._state is CircuitState.CLOSED

    def _end_cooldown(self) -> None:
        if self._state is CircuitState.OPEN and self._clock() >= self._opened_until:
            self._change_state(CircuitState.HALF_OPEN)

    def _change_state(self, state: CircuitState, cooldown: float = 0.0) -> None:
        logger.log(
            logging.WARNING if state is CircuitState.OPEN else logging.INFO,
            "circuit_state_change",
            extra={
                "provider": self.provider_name,
                "from_state": self._state,
                "to_state": state,
                "failure_count": self._failure_count,
                "cooldown_seconds": round(cooldown, 3),
            },
        )
        self._state = state
        self._generation += 1
        self._probes_in_flight = 0
        self._consecutive_successes = 0

    def _on_success(self, generation: int) -> None:
        with self._lock:
            self._total_successes += 1
            if generation != self._generation:
                return
            if self._state is CircuitState.HALF_OPEN:
                self._probes_in_flight -= 1
                self._consecutive_successes += 1
                if self._consecutive_successes < self.policy.success_threshold:
                    return
            self._failure_count = 0
            if self._state is CircuitState.HALF_OPEN:
                self._change_state(CircuitState.CLOSED)

    def _on_failure(self, generation: int, retry_after: float | None) -> None:
        with self._lock:
            self._total_failures += 1
            self._last_failure_at = datetime.now(UTC)
            if generation != self._generation:
                return
            self._failure_count += 1
            if (
                self._state is CircuitState.HALF_OPEN
                or self._failure_count >= self.policy.failure_threshold
                or self.policy.opens_immediately(retry_after)
            ):
                cooldown = self.policy.cooldown(retry_after)
                self._opened_until = self._clock() + cooldown
                self._change_state(CircuitState.OPEN, cooldown)

    def _on_release(self, generation: int) -> None:
        with self._lock:
            if generation == self._generation and self._state is CircuitState.HALF_OPEN:
                self._probes_in_flight -= 1


class CircuitBreakerRegistry:
    """Circuit breakers of all providers, created on first use.

    The state has to outlive a request, so one instance serves the whole application.
    """

    def __init__(
        self, policy: CircuitBreakerPolicy, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self._policy = policy
        self._clock = clock
        self._lock = Lock()
        self._breakers: dict[str, CircuitBreaker] = {}

    def get(self, provider_name: str) -> CircuitBreaker:
        with self._lock:
            breaker = self._breakers.get(provider_name)
            if breaker is None:
                breaker = CircuitBreaker(provider_name, self._policy, self._clock)
                self._breakers[provider_name] = breaker
            return breaker

    def all_snapshots(self, provider_names: Iterable[str]) -> dict[str, CircuitSnapshot]:
        """Return the current state of the given providers, in the same order."""
        return {name: self.get(name).snapshot() for name in provider_names}


def build_circuit_breakers(
    settings: Settings, *, clock: Callable[[], float] = time.monotonic
) -> CircuitBreakerRegistry:
    """Create the circuit breaker registry from the application settings."""
    policy = CircuitBreakerPolicy(
        failure_threshold=settings.circuit_breaker_failure_threshold,
        recovery_timeout=settings.circuit_breaker_recovery_timeout_seconds,
        max_cooldown=settings.circuit_breaker_max_cooldown_seconds,
        half_open_max_calls=settings.circuit_breaker_half_open_max_calls,
        success_threshold=settings.circuit_breaker_success_threshold,
    )
    return CircuitBreakerRegistry(policy, clock)
