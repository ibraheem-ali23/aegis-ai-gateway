from datetime import UTC, datetime
from threading import Event, Thread
from typing import Any

import pytest
from conftest import FakeTime

from aegis_ai.core.config import Settings
from aegis_ai.providers import ProviderUnavailableError
from aegis_ai.resilience import (
    CircuitBreaker,
    CircuitBreakerOpenError,
    CircuitBreakerPolicy,
    CircuitPermit,
    CircuitState,
    build_circuit_breakers,
)


def make_breaker(fake_time: FakeTime, **policy: Any) -> CircuitBreaker:
    return CircuitBreaker("openai", CircuitBreakerPolicy(**policy), fake_time.clock)


def acquire(breaker: CircuitBreaker) -> CircuitPermit:
    permit = breaker.try_acquire()
    assert permit is not None
    return permit


def fail(breaker: CircuitBreaker, times: int = 1, retry_after: float | None = None) -> None:
    for _ in range(times):
        acquire(breaker).record_failure(retry_after)


def half_open(fake_time: FakeTime, **policy: Any) -> CircuitBreaker:
    """Return a breaker whose first cooldown has just ended."""
    breaker = make_breaker(fake_time, failure_threshold=1, **policy)
    fail(breaker)
    fake_time.advance(breaker.policy.recovery_timeout)
    assert breaker.snapshot().state is CircuitState.HALF_OPEN
    return breaker


def test_new_circuit_is_closed(fake_time: FakeTime) -> None:
    snapshot = make_breaker(fake_time).snapshot()

    assert snapshot.state is CircuitState.CLOSED
    assert snapshot.failure_count == 0
    assert snapshot.consecutive_successes == 0
    assert snapshot.cooldown_remaining_seconds == 0.0
    assert snapshot.last_failure_at is None
    assert (snapshot.total_successes, snapshot.total_failures) == (0, 0)
    assert snapshot.total_short_circuits == 0


def test_opens_at_the_failure_threshold(fake_time: FakeTime) -> None:
    breaker = make_breaker(fake_time)

    fail(breaker, times=4)
    assert breaker.snapshot().state is CircuitState.CLOSED
    assert breaker.snapshot().failure_count == 4

    fail(breaker)
    assert breaker.snapshot().state is CircuitState.OPEN
    assert breaker.snapshot().failure_count == 5
    assert breaker.snapshot().cooldown_remaining_seconds == 30.0


def test_success_resets_the_failure_count(fake_time: FakeTime) -> None:
    breaker = make_breaker(fake_time, failure_threshold=2)

    fail(breaker)
    acquire(breaker).record_success()
    assert breaker.snapshot().failure_count == 0

    fail(breaker)
    snapshot = breaker.snapshot()
    assert snapshot.state is CircuitState.CLOSED
    assert (snapshot.total_successes, snapshot.total_failures) == (1, 2)


def test_open_circuit_blocks_calls_until_the_cooldown_ends(fake_time: FakeTime) -> None:
    breaker = make_breaker(fake_time, failure_threshold=1)
    fail(breaker)

    fake_time.advance(10)
    assert breaker.accepts_calls() is False
    assert breaker.try_acquire() is None
    assert breaker.snapshot().cooldown_remaining_seconds == 20.0

    fake_time.advance(19.5)
    assert breaker.try_acquire() is None
    assert breaker.snapshot().state is CircuitState.OPEN
    assert breaker.snapshot().cooldown_remaining_seconds == 0.5
    # Asking whether calls are accepted does not count as a rejected call.
    assert breaker.snapshot().total_short_circuits == 2

    fake_time.advance(0.5)
    assert breaker.snapshot().state is CircuitState.HALF_OPEN
    assert breaker.snapshot().cooldown_remaining_seconds == 0.0
    assert breaker.accepts_calls() is True


def test_successful_probe_closes_the_circuit(fake_time: FakeTime) -> None:
    breaker = half_open(fake_time)

    acquire(breaker).record_success()

    snapshot = breaker.snapshot()
    assert snapshot.state is CircuitState.CLOSED
    assert snapshot.failure_count == 0
    # The closed circuit no longer limits concurrent calls.
    assert all(breaker.try_acquire() for _ in range(3))


def test_failed_probe_opens_the_circuit_again(fake_time: FakeTime) -> None:
    breaker = make_breaker(fake_time, failure_threshold=5)
    fail(breaker, times=5)
    fake_time.advance(30)

    fail(breaker)

    # One failure is enough here, and the cooldown starts over.
    assert breaker.snapshot().state is CircuitState.OPEN
    assert breaker.snapshot().failure_count == 6
    assert breaker.snapshot().cooldown_remaining_seconds == 30.0
    assert breaker.try_acquire() is None


def test_failed_probe_opens_the_circuit_below_the_failure_threshold(fake_time: FakeTime) -> None:
    breaker = make_breaker(fake_time, failure_threshold=5)
    fail(breaker, retry_after=60.0)
    fake_time.advance(60)

    fail(breaker)

    assert breaker.snapshot().failure_count == 2
    assert breaker.snapshot().state is CircuitState.OPEN


@pytest.mark.parametrize("max_calls", [1, 3])
def test_half_open_limits_concurrent_probes(fake_time: FakeTime, max_calls: int) -> None:
    breaker = half_open(fake_time, half_open_max_calls=max_calls, success_threshold=5)

    probes = [acquire(breaker) for _ in range(max_calls)]
    assert breaker.accepts_calls() is False
    assert breaker.try_acquire() is None
    assert breaker.snapshot().total_short_circuits == 1

    probes[0].record_success()
    assert breaker.snapshot().state is CircuitState.HALF_OPEN
    assert breaker.try_acquire() is not None
    assert breaker.try_acquire() is None


def test_success_threshold_requires_consecutive_probes(fake_time: FakeTime) -> None:
    breaker = half_open(fake_time, success_threshold=2)

    acquire(breaker).record_success()
    assert breaker.snapshot().state is CircuitState.HALF_OPEN
    assert breaker.snapshot().consecutive_successes == 1
    assert breaker.snapshot().failure_count == 1

    fail(breaker)
    fake_time.advance(30)
    assert breaker.snapshot().consecutive_successes == 0

    acquire(breaker).record_success()
    assert breaker.snapshot().state is CircuitState.HALF_OPEN
    acquire(breaker).record_success()
    assert breaker.snapshot().state is CircuitState.CLOSED


def test_released_probe_frees_its_slot_without_an_outcome(fake_time: FakeTime) -> None:
    breaker = half_open(fake_time)
    before = breaker.snapshot()

    with pytest.raises(KeyboardInterrupt), acquire(breaker):
        assert breaker.try_acquire() is None
        raise KeyboardInterrupt

    after = breaker.snapshot()
    assert after.state is CircuitState.HALF_OPEN
    assert after.failure_count == before.failure_count
    assert after.total_failures == before.total_failures
    assert after.total_successes == before.total_successes
    acquire(breaker).record_success()
    assert breaker.snapshot().state is CircuitState.CLOSED


def test_permit_counts_for_one_outcome_only(fake_time: FakeTime) -> None:
    breaker = half_open(fake_time, half_open_max_calls=2, success_threshold=2)

    with acquire(breaker) as permit:
        permit.record_success()
        permit.record_failure()
    permit.release()

    assert breaker.snapshot().state is CircuitState.HALF_OPEN
    assert breaker.snapshot().consecutive_successes == 1
    # Releasing the slot twice would allow a third concurrent probe.
    assert [breaker.try_acquire() is not None for _ in range(3)] == [True, True, False]


@pytest.mark.parametrize(
    ("retry_after", "state", "cooldown"),
    [
        (None, CircuitState.CLOSED, 0.0),
        (30.0, CircuitState.CLOSED, 0.0),
        (30.5, CircuitState.OPEN, 30.5),
        (120.0, CircuitState.OPEN, 120.0),
        (9999.0, CircuitState.OPEN, 300.0),
    ],
)
def test_long_retry_after_opens_the_circuit_immediately(
    fake_time: FakeTime, retry_after: float | None, state: CircuitState, cooldown: float
) -> None:
    breaker = make_breaker(fake_time)

    fail(breaker, retry_after=retry_after)

    assert breaker.snapshot().state is state
    assert breaker.snapshot().cooldown_remaining_seconds == cooldown


@pytest.mark.parametrize(("retry_after", "cooldown"), [(5.0, 30.0), (90.0, 90.0), (900.0, 300.0)])
def test_failed_probe_honors_retry_after(
    fake_time: FakeTime, retry_after: float, cooldown: float
) -> None:
    breaker = half_open(fake_time)

    fail(breaker, retry_after=retry_after)

    assert breaker.snapshot().state is CircuitState.OPEN
    assert breaker.snapshot().cooldown_remaining_seconds == cooldown


@pytest.mark.parametrize("outcome", ["record_success", "record_failure", "release"])
def test_call_from_before_a_transition_does_not_affect_the_state(
    fake_time: FakeTime, outcome: str
) -> None:
    breaker = make_breaker(fake_time, failure_threshold=1)
    stale = acquire(breaker)
    fail(breaker)
    fake_time.advance(30)
    probe = acquire(breaker)

    getattr(stale, outcome)()

    # The probe still holds the only slot and still decides what happens next.
    assert breaker.snapshot().state is CircuitState.HALF_OPEN
    assert breaker.try_acquire() is None
    assert breaker.snapshot().total_successes == (outcome == "record_success")
    assert breaker.snapshot().total_failures == 1 + (outcome == "record_failure")
    probe.record_success()
    assert breaker.snapshot().state is CircuitState.CLOSED


def test_late_failures_do_not_extend_the_cooldown(fake_time: FakeTime) -> None:
    breaker = make_breaker(fake_time, failure_threshold=1)
    late = acquire(breaker)
    fail(breaker)

    fake_time.advance(20)
    late.record_failure()

    assert breaker.snapshot().cooldown_remaining_seconds == 10.0
    assert breaker.snapshot().total_failures == 2


def test_last_failure_time_is_in_utc(fake_time: FakeTime) -> None:
    breaker = make_breaker(fake_time)

    before = datetime.now(UTC)
    fail(breaker)

    last_failure_at = breaker.snapshot().last_failure_at
    assert last_failure_at is not None
    assert last_failure_at.tzinfo is UTC
    assert before <= last_failure_at <= datetime.now(UTC)


def test_only_one_thread_gets_the_probe(fake_time: FakeTime) -> None:
    permits: list[CircuitPermit | None] = []
    rival_done = Event()

    def compete() -> None:
        permits.append(breaker.try_acquire())
        rival_done.set()

    rival = Thread(target=compete)

    def clock() -> float:
        # The cooldown check is in the middle of the transition to half-open. The rival must not get
        # through before that is finished, so with a working lock this wait always times out.
        if fake_time.now >= 1030 and rival.ident is None:
            rival.start()
            rival_done.wait(0.02)
        return fake_time.now

    breaker = CircuitBreaker("openai", CircuitBreakerPolicy(failure_threshold=1), clock)
    fail(breaker)
    fake_time.advance(30)

    permits.append(breaker.try_acquire())
    rival.join()

    assert sum(permit is not None for permit in permits) == 1
    assert breaker.snapshot().total_short_circuits == 1


def test_open_error_carries_the_provider_and_the_remaining_cooldown() -> None:
    error = CircuitBreakerOpenError("openai", 12.5)

    assert isinstance(error, ProviderUnavailableError)
    assert (error.provider_name, error.retry_after) == ("openai", 12.5)
    assert str(error) == "openai is temporarily disabled by its circuit breaker"


def test_registry_keeps_one_breaker_per_provider(fake_time: FakeTime) -> None:
    breakers = build_circuit_breakers(
        Settings(circuit_breaker_failure_threshold=1), clock=fake_time.clock
    )

    fail(breakers.get("openai"))

    assert breakers.get("openai") is breakers.get("openai")
    snapshots = breakers.all_snapshots(["gemini", "openai"])
    assert [(name, snapshot.state) for name, snapshot in snapshots.items()] == [
        ("gemini", CircuitState.CLOSED),
        ("openai", CircuitState.OPEN),
    ]


def test_registry_applies_the_settings() -> None:
    settings = Settings(
        circuit_breaker_failure_threshold=2,
        circuit_breaker_recovery_timeout_seconds=3,
        circuit_breaker_max_cooldown_seconds=4,
        circuit_breaker_half_open_max_calls=5,
        circuit_breaker_success_threshold=6,
    )

    assert build_circuit_breakers(settings).get("openai").policy == CircuitBreakerPolicy(
        failure_threshold=2,
        recovery_timeout=3,
        max_cooldown=4,
        half_open_max_calls=5,
        success_threshold=6,
    )
    assert build_circuit_breakers(Settings()).get("openai").policy == CircuitBreakerPolicy()


def test_handed_over_permit_outlives_its_context(fake_time: FakeTime) -> None:
    breaker = CircuitBreaker("openai", CircuitBreakerPolicy(failure_threshold=1), fake_time.clock)
    breaker.try_acquire().record_failure()
    fake_time.advance(30)

    with breaker.try_acquire() as permit:
        successor = permit.hand_over()
    permit.record_failure()

    assert breaker.snapshot().state is CircuitState.HALF_OPEN
    assert breaker.accepts_calls() is False
    successor.record_success()
    assert breaker.snapshot().state is CircuitState.CLOSED


def test_settled_permit_has_nothing_to_hand_over(fake_time: FakeTime) -> None:
    breaker = CircuitBreaker("openai", CircuitBreakerPolicy(), fake_time.clock)
    permit = breaker.try_acquire()
    permit.record_success()

    permit.hand_over().record_failure()

    assert (breaker.snapshot().total_successes, breaker.snapshot().total_failures) == (1, 0)
