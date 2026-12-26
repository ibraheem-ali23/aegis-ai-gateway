import json
from collections.abc import Callable, Iterator
from typing import Any

import httpx
import pytest
from conftest import FakeTime
from fastapi.testclient import TestClient

from aegis_ai.api.routes import get_executor
from aegis_ai.core.config import Settings, get_settings
from aegis_ai.main import app
from aegis_ai.providers import build_provider_registry
from aegis_ai.resilience import build_executor

OPENAI_OK = httpx.Response(
    200, json={"choices": [{"message": {"content": "From openai"}, "finish_reason": "stop"}]}
)
GEMINI_OK = httpx.Response(
    200, json={"candidates": [{"content": {"parts": [{"text": "From gemini"}]}}]}
)
OLLAMA_OK = httpx.Response(200, json={"message": {"content": "From ollama"}})
UNAVAILABLE = httpx.Response(503, json={"error": "private upstream detail"})

Outcome = httpx.Response | Exception


class Upstreams:
    """Fake vendor APIs, addressed by host, that play back outcomes; the last one repeats."""

    def __init__(self) -> None:
        self.outcomes: dict[str, list[Outcome]] = {
            "openai": [OPENAI_OK],
            "gemini": [GEMINI_OK],
            "ollama": [OLLAMA_OK],
        }
        self.requests: list[tuple[str, httpx.Request]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        vendor = request.url.host.removesuffix(".test")
        outcomes = self.outcomes[vendor]
        outcome = outcomes[min(self.calls.count(vendor), len(outcomes) - 1)]
        self.requests.append((vendor, request))
        if isinstance(outcome, Exception):
            raise outcome
        return httpx.Response(outcome.status_code, headers=outcome.headers, content=outcome.content)

    @property
    def calls(self) -> list[str]:
        return [vendor for vendor, _ in self.requests]


Gateway = Callable[..., httpx.Response]


@pytest.fixture
def upstreams(monkeypatch: pytest.MonkeyPatch) -> Upstreams:
    upstreams = Upstreams()
    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **_: real_client(transport=httpx.MockTransport(upstreams))
    )
    return upstreams


@pytest.fixture
def post(upstreams: Upstreams, fake_time: FakeTime) -> Iterator[Gateway]:
    """Send a chat request to a gateway with every provider enabled and openai as the default."""

    def send(
        body: dict[str, Any] | None = None, provider: str | None = None, **overrides: Any
    ) -> httpx.Response:
        settings = Settings(
            **{
                "default_provider": "openai",
                "openai_api_key": "openai-test-key",
                "openai_base_url": "https://openai.test/v1",
                "gemini_api_key": "gemini-test-key",
                "gemini_base_url": "https://gemini.test",
                "ollama_base_url": "http://ollama.test",
                "retry_jitter": False,
                **overrides,
            }
        )
        executor = build_executor(
            settings,
            build_provider_registry(settings),
            sleep=fake_time.sleep,
            clock=fake_time.clock,
        )
        app.dependency_overrides[get_settings] = lambda: settings
        app.dependency_overrides[get_executor] = lambda: executor
        return client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "Hello"}], **(body or {})},
            headers={"X-Aegis-Provider": provider} if provider else {},
        )

    with TestClient(app) as client:
        yield send
    app.dependency_overrides.clear()


def assert_served_by(response: httpx.Response, provider: str, *, fallback: bool) -> None:
    assert response.status_code == 200
    assert response.headers["X-Aegis-Provider"] == provider
    assert response.headers["X-Aegis-Fallback-Used"] == ("true" if fallback else "false")
    body = response.json()
    assert body["provider"] == provider
    assert body["choices"][0]["message"]["content"] == f"From {provider}"


def test_healthy_primary(post: Gateway, upstreams: Upstreams, fake_time: FakeTime) -> None:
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
    post: Gateway, upstreams: Upstreams, fake_time: FakeTime, failure: Outcome
) -> None:
    upstreams.outcomes["openai"] = [failure]

    response = post({"model": "gpt-4o"})

    assert_served_by(response, "gemini", fallback=True)
    assert upstreams.calls == ["openai", "openai", "openai", "gemini"]
    limited = isinstance(failure, httpx.Response) and failure.status_code == 429
    assert fake_time.sleeps == ([2.0, 2.0] if limited else [0.5, 1.0])

    openai_request, gemini_request = upstreams.requests[0][1], upstreams.requests[-1][1]
    assert json.loads(openai_request.content)["model"] == "gpt-4o"
    assert gemini_request.url.path == "/models/gemini-4-carbon:generateContent"
    assert "Authorization" not in gemini_request.headers


def test_timeout_falls_back_without_a_retry(
    post: Gateway, upstreams: Upstreams, fake_time: FakeTime
) -> None:
    upstreams.outcomes["openai"] = [httpx.ReadTimeout("slow")]

    assert_served_by(post(), "gemini", fallback=True)
    assert upstreams.calls == ["openai", "gemini"]
    assert fake_time.sleeps == []


def test_pinned_provider_is_retried_after_a_timeout(post: Gateway, upstreams: Upstreams) -> None:
    upstreams.outcomes["openai"] = [httpx.ReadTimeout("slow")]

    response = post(provider="openai")

    assert response.status_code == 504
    assert response.json() == {"detail": "openai did not respond within 30 seconds"}
    assert upstreams.calls == ["openai"] * 3


def test_rate_limited_primary_recovers(
    post: Gateway, upstreams: Upstreams, fake_time: FakeTime
) -> None:
    limited = httpx.Response(429, headers={"Retry-After": "3.5"})
    upstreams.outcomes["openai"] = [limited, OPENAI_OK]

    assert_served_by(post(), "openai", fallback=False)
    assert upstreams.calls == ["openai", "openai"]
    assert fake_time.sleeps == [3.5]


def test_pinned_provider_recovers_on_retry(post: Gateway, upstreams: Upstreams) -> None:
    upstreams.outcomes["gemini"] = [UNAVAILABLE, GEMINI_OK]

    assert_served_by(post(provider="gemini"), "gemini", fallback=False)
    assert upstreams.calls == ["gemini", "gemini"]


def test_pinned_provider_never_falls_back(post: Gateway, upstreams: Upstreams) -> None:
    upstreams.outcomes["openai"] = [UNAVAILABLE]

    response = post(provider="openai")

    assert response.status_code == 502
    assert response.json() == {"detail": "openai returned HTTP 503"}
    assert upstreams.calls == ["openai"] * 3


def test_pinned_provider_must_be_registered(post: Gateway, upstreams: Upstreams) -> None:
    response = post(provider="unknown")

    assert response.status_code == 404
    assert upstreams.calls == []


@pytest.mark.parametrize("status_code", [400, 401, 404])
def test_rejected_request_is_not_repeated(
    post: Gateway, upstreams: Upstreams, status_code: int
) -> None:
    upstreams.outcomes["openai"] = [httpx.Response(status_code)]

    response = post()

    assert response.status_code == 502
    assert response.json() == {"detail": f"openai returned HTTP {status_code}"}
    assert upstreams.calls == ["openai"]


def test_total_outage_returns_a_clean_error(post: Gateway, upstreams: Upstreams) -> None:
    upstreams.outcomes = {vendor: [UNAVAILABLE] for vendor in upstreams.outcomes}

    # The mock is registered and listed, but it must not hide the outage.
    response = post(fallback_providers="mock,gemini,ollama")

    assert response.status_code == 502
    assert response.json() == {"detail": "ollama returned HTTP 503"}
    assert "X-Aegis-Provider" not in response.headers
    assert "X-Aegis-Fallback-Used" not in response.headers
    assert upstreams.calls == ["openai"] * 3 + ["gemini"] * 3 + ["ollama"] * 3


def test_deadline_returns_gateway_timeout(
    post: Gateway, upstreams: Upstreams, fake_time: FakeTime
) -> None:
    limited = httpx.Response(429, headers={"Retry-After": "20"})
    upstreams.outcomes = {vendor: [limited] for vendor in upstreams.outcomes}

    response = post(request_total_deadline_seconds=30)

    assert response.status_code == 504
    assert response.json() == {
        "detail": "No time left to retry before the request deadline: ollama returned HTTP 429"
    }
    assert upstreams.calls == ["openai", "openai", "gemini", "ollama"]
    assert fake_time.sleeps == [20.0]
