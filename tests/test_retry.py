import asyncio

import pytest
from conftest import FakeTime

from aegis_ai.providers import ProviderTimeoutError
from aegis_ai.resilience import Deadline, DeadlineExceededError, RetryPolicy


def test_backoff_doubles_up_to_the_maximum() -> None:
    policy = RetryPolicy(base_delay=0.5, max_delay=3.0, jitter=False)

    assert [policy.delay(index) for index in range(5)] == [0.5, 1.0, 2.0, 3.0, 3.0]


def test_jitter_stays_within_the_computed_delay() -> None:
    policy = RetryPolicy(base_delay=0.5, max_delay=3.0, jitter=True)

    for index, limit in enumerate([0.5, 1.0, 2.0, 3.0, 3.0]):
        delays = [policy.delay(index) for _ in range(200)]
        assert all(0 <= delay <= limit for delay in delays)
        assert len(set(delays)) > 1


def test_retry_after_replaces_the_backoff() -> None:
    policy = RetryPolicy(base_delay=0.5, max_delay=3.0, jitter=True)

    assert policy.delay(0, retry_after=2.0) == 2.0
    assert policy.delay(0, retry_after=20.0) == 20.0


@pytest.mark.parametrize("retry_after", [None, 0.0, -1.0])
def test_unusable_retry_after_is_ignored(retry_after: float | None) -> None:
    policy = RetryPolicy(base_delay=0.5, jitter=False)

    assert policy.delay(1, retry_after=retry_after) == 1.0


def test_deadline_tracks_remaining_time(fake_time: FakeTime) -> None:
    deadline = Deadline(10, fake_time.clock)
    assert deadline.remaining() == 10

    fake_time.advance(12)
    assert deadline.remaining() == -2


async def test_deadline_cancels_a_running_call(fake_time: FakeTime) -> None:
    cancelled = False

    # The outer timeout fails the test if the deadline does not end the call by itself.
    with pytest.raises(DeadlineExceededError, match="total deadline of 1e-06 seconds"):
        async with asyncio.timeout(1), Deadline(1e-6, fake_time.clock).enforce():
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled = True
                raise

    assert cancelled


async def test_expired_deadline_blocks_new_calls(fake_time: FakeTime) -> None:
    deadline = Deadline(10, fake_time.clock)
    fake_time.advance(10)

    with pytest.raises(ProviderTimeoutError, match="total deadline of 10 seconds"):
        async with deadline.enforce():
            pytest.fail("the call must not start")
