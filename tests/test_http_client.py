from typing import Any

import httpx
import pytest
from conftest import (
    OLLAMA_OK,
    OPENAI_OK,
    UNAVAILABLE,
    FakeTime,
    GatewayFactory,
    Upstreams,
    error_of,
)
from fastapi.testclient import TestClient

from aegis_ai.core.config import Settings
from aegis_ai.main import create_app
from aegis_ai.providers import (
    GatewayOverloadedError,
    ProviderError,
    build_provider_registry,
    create_http_client,
)
from aegis_ai.providers.http import get_ssl_context
from aegis_ai.schemas import ChatCompletionRequest

REMOTE_PROVIDERS = ("openai", "gemini", "ollama")
POOL_EXHAUSTED = httpx.PoolTimeout("no connection available")


def ask(client: TestClient, provider: str | None = None) -> httpx.Response:
    return client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Hello"}]},
        headers={"X-Aegis-Provider": provider} if provider else {},
    )


def circuits(client: TestClient) -> dict[str, dict[str, Any]]:
    report = client.get("/v1/providers/health").json()
    return {provider["name"]: provider for provider in report["providers"]}


def test_application_owns_one_client(monkeypatch: pytest.MonkeyPatch, upstreams: Upstreams) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "openai-test-key")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test-key")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://ollama.test")

    app = create_app()
    assert upstreams.clients == []

    with TestClient(app):
        client = app.state.http_client
        assert upstreams.clients == [client]
        providers = [app.state.provider_registry.get(name) for name in REMOTE_PROVIDERS]
        assert all(provider._client is client for provider in providers)
        assert not client.is_closed
    assert client.is_closed


def test_requests_and_probes_share_the_client(
    start_gateway: GatewayFactory, upstreams: Upstreams
) -> None:
    client = start_gateway()

    for provider in REMOTE_PROVIDERS:
        assert ask(client, provider).status_code == 200
        assert ask(client, provider).status_code == 200
    client.get("/v1/providers/health", params={"probe": "true"})

    assert upstreams.clients == [client.app.state.http_client]
    assert not client.app.state.http_client.is_closed


def test_client_is_closed_when_startup_fails(
    monkeypatch: pytest.MonkeyPatch, upstreams: Upstreams
) -> None:
    def fail(*_: Any, **__: Any) -> None:
        raise RuntimeError("broken provider")

    monkeypatch.setattr("aegis_ai.main.build_provider_registry", fail)

    with pytest.raises(RuntimeError, match="broken provider"), TestClient(create_app()):
        pass

    assert [client.is_closed for client in upstreams.clients] == [True]


async def test_client_uses_the_configured_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    options: dict[str, Any] = {}
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: options.update(kwargs))

    create_http_client(
        Settings(
            http_max_connections=7,
            http_max_keepalive_connections=3,
            http_pool_timeout_seconds=1.5,
            provider_timeout_seconds=12,
        )
    )

    assert options["limits"] == httpx.Limits(max_connections=7, max_keepalive_connections=3)
    assert options["timeout"] == httpx.Timeout(12, pool=1.5)
    assert options["verify"] is get_ssl_context()


async def test_calls_use_the_pool_timeout_of_the_shared_client(upstreams: Upstreams) -> None:
    settings = Settings(
        ollama_base_url="http://ollama.test",
        provider_timeout_seconds=12,
        http_pool_timeout_seconds=1.5,
    )
    async with create_http_client(settings) as client:
        provider = build_provider_registry(settings, client=client).get("ollama")
        await provider.health_check()

    timeouts = upstreams.requests[0][1].extensions["timeout"]
    assert timeouts == {"connect": 12, "read": 12, "write": 12, "pool": 1.5}


async def test_cookies_are_not_carried_over_to_the_next_request(upstreams: Upstreams) -> None:
    headers = {"Set-Cookie": "session=first-user; Path=/"}
    upstreams.outcomes["ollama"] = [httpx.Response(200, headers=headers)]

    async with create_http_client(Settings()) as client:
        for _ in range(2):
            await client.get("http://ollama.test/")

    assert [request.headers.get("Cookie") for _, request in upstreams.requests] == [None, None]


def test_overload_is_not_a_provider_failure() -> None:
    assert not issubclass(GatewayOverloadedError, ProviderError)


@pytest.mark.parametrize("name", REMOTE_PROVIDERS)
async def test_exhausted_pool_is_not_blamed_on_the_provider(
    upstreams: Upstreams, name: str
) -> None:
    upstreams.outcomes[name] = [POOL_EXHAUSTED]
    settings = Settings(
        openai_api_key="openai-test-key",
        openai_base_url="https://openai.test/v1",
        gemini_api_key="gemini-test-key",
        gemini_base_url="https://gemini.test",
        ollama_base_url="http://ollama.test",
    )
    provider = build_provider_registry(settings).get(name)
    request = ChatCompletionRequest(messages=[{"role": "user", "content": "Hello"}])

    with pytest.raises(GatewayOverloadedError, match="no free connection") as exc_info:
        await provider.complete(request)

    assert exc_info.value.retry_after == 1.0
    assert await provider.health_check() is False


@pytest.mark.parametrize("pinned", [None, "openai"])
def test_exhausted_pool_fails_without_retry_or_fallback(
    start_gateway: GatewayFactory, upstreams: Upstreams, fake_time: FakeTime, pinned: str | None
) -> None:
    upstreams.outcomes["openai"] = [POOL_EXHAUSTED]
    client = start_gateway(circuit_breaker_failure_threshold=1)

    for _ in range(3):
        response = ask(client, pinned)
        assert response.status_code == 503
        assert response.headers["Retry-After"] == "1"
        assert error_of(response) == {
            "message": "The gateway has no free connection to a provider",
            "type": "service_unavailable_error",
            "param": None,
            "code": "gateway_overloaded",
        }
        assert "X-Aegis-Provider" not in response.headers

    assert upstreams.calls == ["openai"] * 3
    assert fake_time.sleeps == []
    openai = circuits(client)["openai"]
    assert openai["circuit_state"] == "closed"
    assert (openai["failure_count"], openai["total_failures"]) == (0, 0)


def test_exhausted_pool_during_fallback_stops_the_chain(
    start_gateway: GatewayFactory, upstreams: Upstreams
) -> None:
    upstreams.outcomes["openai"] = [UNAVAILABLE]
    upstreams.outcomes["gemini"] = [POOL_EXHAUSTED]
    client = start_gateway(circuit_breaker_failure_threshold=1, retry_max_attempts=1)

    assert ask(client).status_code == 503

    # The provider that did fail is still counted, and the chain stops at the overload.
    assert circuits(client)["openai"]["circuit_state"] == "open"
    assert circuits(client)["gemini"]["circuit_state"] == "closed"
    assert upstreams.calls == ["openai", "gemini"]


def test_exhausted_pool_does_not_block_a_half_open_circuit(
    start_gateway: GatewayFactory, upstreams: Upstreams, fake_time: FakeTime
) -> None:
    upstreams.outcomes["openai"] = [UNAVAILABLE, POOL_EXHAUSTED, OPENAI_OK]
    client = start_gateway(circuit_breaker_failure_threshold=1, retry_max_attempts=1)
    assert ask(client, "openai").status_code == 502
    fake_time.advance(30)

    assert ask(client, "openai").status_code == 503
    assert circuits(client)["openai"]["circuit_state"] == "half_open"
    assert ask(client, "openai").status_code == 200
    assert circuits(client)["openai"]["circuit_state"] == "closed"


def test_overload_is_temporary(start_gateway: GatewayFactory, upstreams: Upstreams) -> None:
    upstreams.outcomes["ollama"] = [POOL_EXHAUSTED, OLLAMA_OK]
    client = start_gateway(default_provider="ollama")

    assert [ask(client).status_code for _ in range(2)] == [503, 200]
