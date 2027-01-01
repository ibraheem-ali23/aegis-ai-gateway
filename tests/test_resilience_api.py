import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from conftest import (
    GEMINI_OK,
    OPENAI_OK,
    UNAVAILABLE,
    FakeTime,
    GatewayFactory,
    Outcome,
    Upstreams,
    error_of,
)
from fastapi.testclient import TestClient

Post = Callable[..., httpx.Response]


def ask(
    client: TestClient, provider: str | None = None, body: dict[str, Any] | None = None
) -> httpx.Response:
    return client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Hello"}], **(body or {})},
        headers={"X-Aegis-Provider": provider} if provider else {},
    )


@pytest.fixture
def post(start_gateway: GatewayFactory) -> Post:
    """Send one chat request to a new gateway."""

    def send(
        body: dict[str, Any] | None = None, provider: str | None = None, **overrides: Any
    ) -> httpx.Response:
        return ask(start_gateway(**overrides), provider, body)

    return send


def assert_served_by(response: httpx.Response, provider: str, *, fallback: bool) -> None:
    assert response.status_code == 200
    assert response.headers["X-Aegis-Provider"] == provider
    assert response.headers["X-Aegis-Fallback-Used"] == ("true" if fallback else "false")
    body = response.json()
    assert body["provider"] == provider
    assert body["choices"][0]["message"]["content"] == f"From {provider}"


def test_healthy_primary(post: Post, upstreams: Upstreams, fake_time: FakeTime) -> None:
    assert_served_by(post(), "openai", fallback=False)
    assert upstreams.calls == ["openai"]
    assert fake_time.sleeps == []


@pytest.mark.parametrize(
    "failure",
    [
        httpx.Response(429, headers={"Retry-After": "2"}, json={"error": "limited"}),
        UNAVAILABLE,
        httpx.ConnectError("unreachable"),
    ],
    ids=["rate-limited", "unavailable", "unreachable"],
)
def test_outage_falls_back_to_the_next_provider(
    post: Post, upstreams: Upstreams, fake_time: FakeTime, failure: Outcome
) -> None:
    upstreams.outcomes["openai"] = [failure]

    response = post({"model": "gpt-4o"})

    assert_served_by(response, "gemini", fallback=True)
    assert upstreams.calls == ["openai", "openai", "openai", "gemini"]
    limited = isinstance(failure, httpx.Response) and failure.status_code == 429
    assert fake_time.sleeps == ([2.0, 2.0] if limited else [0.5, 1.0])

    openai_request, gemini_request = upstreams.requests[0][1], upstreams.requests[-1][1]
    assert json.loads(openai_request.content)["model"] == "gpt-6.2-sol"
    assert gemini_request.url.path == "/models/gemini-4-carbon:generateContent"
    assert "Authorization" not in gemini_request.headers


def test_timeout_falls_back_without_a_retry(
    post: Post, upstreams: Upstreams, fake_time: FakeTime
) -> None:
    upstreams.outcomes["openai"] = [httpx.ReadTimeout("slow")]

    assert_served_by(post(), "gemini", fallback=True)
    assert upstreams.calls == ["openai", "gemini"]
    assert fake_time.sleeps == []


def test_pinned_provider_is_retried_after_a_timeout(post: Post, upstreams: Upstreams) -> None:
    upstreams.outcomes["openai"] = [httpx.ReadTimeout("slow")]

    response = post(provider="openai")

    assert response.status_code == 504
    assert error_of(response)["message"] == "openai did not respond within 30 seconds"
    assert upstreams.calls == ["openai"] * 3


def test_rate_limited_primary_recovers(
    post: Post, upstreams: Upstreams, fake_time: FakeTime
) -> None:
    limited = httpx.Response(429, headers={"Retry-After": "3.5"})
    upstreams.outcomes["openai"] = [limited, OPENAI_OK]

    assert_served_by(post(), "openai", fallback=False)
    assert upstreams.calls == ["openai", "openai"]
    assert fake_time.sleeps == [3.5]


def test_pinned_provider_recovers_on_retry(post: Post, upstreams: Upstreams) -> None:
    upstreams.outcomes["gemini"] = [UNAVAILABLE, GEMINI_OK]

    assert_served_by(post(provider="gemini"), "gemini", fallback=False)
    assert upstreams.calls == ["gemini", "gemini"]


def test_pinned_provider_never_falls_back(post: Post, upstreams: Upstreams) -> None:
    upstreams.outcomes["openai"] = [UNAVAILABLE]

    response = post(provider="openai")

    assert response.status_code == 502
    assert error_of(response)["message"] == "openai returned HTTP 503"
    assert upstreams.calls == ["openai"] * 3


def test_pinned_provider_must_be_registered(post: Post, upstreams: Upstreams) -> None:
    response = post(provider="unknown")

    assert response.status_code == 404
    assert upstreams.calls == []


@pytest.mark.parametrize("status_code", [400, 401, 404])
def test_rejected_request_is_not_repeated(
    post: Post, upstreams: Upstreams, status_code: int
) -> None:
    upstreams.outcomes["openai"] = [httpx.Response(status_code)]

    response = post()

    assert response.status_code == 502
    assert error_of(response)["message"] == f"openai returned HTTP {status_code}"
    assert upstreams.calls == ["openai"]


def test_total_outage_returns_a_clean_error(post: Post, upstreams: Upstreams) -> None:
    upstreams.outcomes = {vendor: [UNAVAILABLE] for vendor in upstreams.outcomes}

    # The mock is registered and listed, but it must not hide the outage.
    response = post(fallback_providers="mock,gemini,ollama")

    assert response.status_code == 502
    assert error_of(response)["message"] == "ollama returned HTTP 503"
    assert "X-Aegis-Provider" not in response.headers
    assert "X-Aegis-Fallback-Used" not in response.headers
    assert upstreams.calls == ["openai"] * 3 + ["gemini"] * 3 + ["ollama"] * 3


def test_deadline_returns_gateway_timeout(
    post: Post, upstreams: Upstreams, fake_time: FakeTime
) -> None:
    limited = httpx.Response(429, headers={"Retry-After": "20"})
    upstreams.outcomes = {vendor: [limited] for vendor in upstreams.outcomes}

    response = post(request_total_deadline_seconds=30)

    assert response.status_code == 504
    assert error_of(response)["message"] == (
        "No time left to retry before the request deadline: ollama returned HTTP 429"
    )
    assert upstreams.calls == ["openai", "openai", "gemini", "ollama"]
    assert fake_time.sleeps == [20.0]


def test_circuit_state_is_shared_by_the_requests_of_one_application(
    start_gateway: GatewayFactory, upstreams: Upstreams
) -> None:
    upstreams.outcomes["openai"] = [UNAVAILABLE]
    client = start_gateway(circuit_breaker_failure_threshold=2, retry_max_attempts=1)

    for _ in range(4):
        assert_served_by(ask(client), "gemini", fallback=True)
    assert upstreams.calls.count("openai") == 2

    # Another application starts with closed circuits.
    assert_served_by(ask(start_gateway(retry_max_attempts=1)), "gemini", fallback=True)
    assert upstreams.calls.count("openai") == 3


def test_circuit_recovers_after_the_cooldown(
    start_gateway: GatewayFactory, upstreams: Upstreams, fake_time: FakeTime
) -> None:
    upstreams.outcomes["openai"] = [UNAVAILABLE, OPENAI_OK]
    client = start_gateway(circuit_breaker_failure_threshold=1, retry_max_attempts=1)

    assert_served_by(ask(client), "gemini", fallback=True)
    fake_time.advance(29)
    assert_served_by(ask(client), "gemini", fallback=True)
    fake_time.advance(1)
    assert_served_by(ask(client), "openai", fallback=False)


def test_local_outage_stays_local_unless_cloud_fallback_is_allowed(
    start_gateway: GatewayFactory, upstreams: Upstreams
) -> None:
    upstreams.outcomes["ollama"] = [UNAVAILABLE]

    blocked = ask(start_gateway(default_provider="ollama"))
    assert blocked.status_code == 502
    assert error_of(blocked)["message"] == "ollama returned HTTP 503"
    assert set(upstreams.calls) == {"ollama"}

    allowed = ask(start_gateway(default_provider="ollama", allow_cloud_fallback_from_local=True))
    assert_served_by(allowed, "openai", fallback=True)


def test_open_circuit_returns_service_unavailable(
    start_gateway: GatewayFactory, upstreams: Upstreams, fake_time: FakeTime
) -> None:
    upstreams.outcomes["openai"] = [UNAVAILABLE]
    client = start_gateway(circuit_breaker_failure_threshold=1, retry_max_attempts=1)
    assert ask(client, "openai").status_code == 502

    fake_time.advance(9.5)
    response = ask(client, "openai")

    assert response.status_code == 503
    # 20.5 seconds are left, and rounding down would send the client back too early.
    assert response.headers["Retry-After"] == "21"
    assert error_of(response)["message"] == "openai is temporarily disabled by its circuit breaker"
    assert "X-Aegis-Provider" not in response.headers
    assert upstreams.calls == ["openai"]


def test_retry_after_of_an_open_circuit_is_at_least_one_second(
    start_gateway: GatewayFactory, fake_time: FakeTime
) -> None:
    client = start_gateway(circuit_breaker_failure_threshold=1)
    breaker = client.app.state.circuit_breakers.get("openai")
    breaker.try_acquire().record_failure()
    fake_time.advance(30)
    # The only probe slot is taken, so there is no cooldown left to report.
    assert breaker.try_acquire() is not None

    response = ask(client, "openai")

    assert (response.status_code, response.headers["Retry-After"]) == (503, "1")


def test_total_outage_reports_the_shortest_cooldown(
    start_gateway: GatewayFactory, upstreams: Upstreams
) -> None:
    for vendor, seconds in (("openai", "90"), ("gemini", "45"), ("ollama", "60")):
        upstreams.outcomes[vendor] = [httpx.Response(429, headers={"Retry-After": seconds})]
    client = start_gateway()

    first, second = ask(client), ask(client)

    assert first.status_code == 502
    # The last provider that failed asked for this pause.
    assert first.headers["Retry-After"] == "60"
    assert (second.status_code, second.headers["Retry-After"]) == (503, "45")
    assert upstreams.calls == ["openai", "gemini", "ollama"]
