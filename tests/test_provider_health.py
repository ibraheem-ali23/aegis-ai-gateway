import asyncio
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest
from conftest import OPENAI_OK, UNAVAILABLE, FakeTime, GatewayFactory, Upstreams
from fastapi.testclient import TestClient

from aegis_ai.api import provider_health
from aegis_ai.main import create_app
from aegis_ai.providers import MockLLMProvider

HEALTH_URL = "/v1/providers/health"
PROBE_FIELDS = {"probe_ok", "probe_latency_ms"}


class StuckProvider(MockLLMProvider):
    name = "stuck"

    async def health_check(self) -> bool:
        await asyncio.Event().wait()
        raise AssertionError("unreachable")


class BrokenProvider(MockLLMProvider):
    name = "broken"

    async def health_check(self) -> bool:
        raise RuntimeError("bug in the health check")


def health(client: TestClient, *, probe: bool = False) -> dict[str, Any]:
    response = client.get(HEALTH_URL, params={"probe": "true"} if probe else {})
    assert response.status_code == 200
    return response.json()


def by_name(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {provider["name"]: provider for provider in report["providers"]}


def chat(client: TestClient, provider: str) -> int:
    return client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Hello"}]},
        headers={"X-Aegis-Provider": provider},
    ).status_code


def open_circuit(client: TestClient, *providers: str) -> None:
    for provider in providers:
        permit = client.app.state.circuit_breakers.get(provider).try_acquire()
        permit.record_failure(retry_after=60.0)


def test_unused_gateway_is_healthy(start_gateway: GatewayFactory, upstreams: Upstreams) -> None:
    report = health(start_gateway())

    assert set(report) == {"status", "default_provider", "providers"}
    assert (report["status"], report["default_provider"]) == ("healthy", "openai")
    assert [
        (provider["name"], provider["is_local"], provider["is_default"])
        for provider in report["providers"]
    ] == [
        ("mock", True, False),
        ("openai", False, True),
        ("gemini", False, False),
        ("ollama", True, False),
    ]
    assert by_name(report)["openai"] == {
        "name": "openai",
        "is_local": False,
        "is_default": True,
        "healthy": True,
        "circuit_state": "closed",
        "failure_count": 0,
        "cooldown_remaining_seconds": 0.0,
        "last_failure_at": None,
        "total_successes": 0,
        "total_failures": 0,
        "total_short_circuits": 0,
    }
    assert upstreams.calls == []


def test_report_follows_the_circuit(
    start_gateway: GatewayFactory, upstreams: Upstreams, fake_time: FakeTime
) -> None:
    upstreams.outcomes["openai"] = [UNAVAILABLE, UNAVAILABLE, OPENAI_OK]
    client = start_gateway(circuit_breaker_failure_threshold=2, retry_max_attempts=1)

    assert chat(client, "openai") == 502
    report = health(client)
    assert report["status"] == "healthy"
    assert by_name(report)["openai"]["failure_count"] == 1

    assert chat(client, "openai") == 502
    assert chat(client, "openai") == 503
    fake_time.advance(10.25)
    report = health(client)
    openai = by_name(report)["openai"]
    assert report["status"] == "degraded"
    assert (openai["circuit_state"], openai["healthy"]) == ("open", False)
    assert openai["cooldown_remaining_seconds"] == 19.75
    assert (openai["total_failures"], openai["total_short_circuits"]) == (2, 1)
    last_failure_at = datetime.fromisoformat(openai["last_failure_at"])
    assert 0 <= (datetime.now(UTC) - last_failure_at).total_seconds() < 60

    fake_time.advance(19.75)
    report = health(client)
    openai = by_name(report)["openai"]
    assert report["status"] == "degraded"
    assert (openai["circuit_state"], openai["healthy"]) == ("half_open", False)
    assert openai["cooldown_remaining_seconds"] == 0.0

    assert chat(client, "openai") == 200
    report = health(client)
    openai = by_name(report)["openai"]
    assert report["status"] == "healthy"
    assert (openai["circuit_state"], openai["healthy"]) == ("closed", True)
    assert (openai["failure_count"], openai["total_successes"]) == (0, 1)


def test_unhealthy_when_every_real_provider_is_open(
    start_gateway: GatewayFactory, fake_time: FakeTime
) -> None:
    client = start_gateway()

    open_circuit(client, "openai", "gemini")
    assert health(client)["status"] == "degraded"

    # The mock still has a closed circuit, but it cannot stand in for the real providers.
    open_circuit(client, "ollama")
    assert health(client)["status"] == "unhealthy"

    fake_time.advance(60)
    assert health(client)["status"] == "degraded"


def test_mock_counts_when_it_is_the_only_provider() -> None:
    with TestClient(create_app()) as client:
        assert health(client)["status"] == "healthy"

        open_circuit(client, "mock")
        assert health(client)["status"] == "unhealthy"


def test_mock_is_ignored_next_to_real_providers(start_gateway: GatewayFactory) -> None:
    client = start_gateway()

    open_circuit(client, "mock")

    assert health(client)["status"] == "healthy"


def test_probe_reports_each_provider(start_gateway: GatewayFactory, upstreams: Upstreams) -> None:
    upstreams.outcomes["gemini"] = [UNAVAILABLE]
    upstreams.outcomes["ollama"] = [httpx.ConnectError("unreachable")]

    report = health(start_gateway(), probe=True)

    providers = by_name(report)
    assert {name: provider["probe_ok"] for name, provider in providers.items()} == {
        "mock": True,
        "openai": True,
        "gemini": False,
        "ollama": False,
    }
    assert all(provider["probe_latency_ms"] >= 0 for provider in providers.values())
    assert sorted(upstreams.calls) == ["gemini", "ollama", "openai"]
    assert {request.method for _, request in upstreams.requests} == {"GET"}
    # The status describes the circuits, which the probes do not touch.
    assert report["status"] == "healthy"


def test_probe_does_not_change_the_circuits(
    start_gateway: GatewayFactory, upstreams: Upstreams, fake_time: FakeTime
) -> None:
    upstreams.outcomes["gemini"] = [UNAVAILABLE]
    client = start_gateway(circuit_breaker_failure_threshold=1)
    open_circuit(client, "openai")

    def without_probe_fields(report: dict[str, Any]) -> list[dict[str, Any]]:
        return [
            {key: value for key, value in provider.items() if key not in PROBE_FIELDS}
            for provider in report["providers"]
        ]

    before = health(client)
    probed = health(client, probe=True)
    assert by_name(probed)["openai"]["probe_ok"] is True
    assert by_name(probed)["gemini"]["probe_ok"] is False
    assert without_probe_fields(probed) == health(client)["providers"] == before["providers"]

    # A successful probe of a half-open circuit does not close it or take its slot.
    fake_time.advance(60)
    assert by_name(health(client, probe=True))["openai"]["circuit_state"] == "half_open"
    assert client.app.state.circuit_breakers.get("openai").accepts_calls() is True


@pytest.mark.parametrize("limit", ["probe", "provider"])
def test_probe_survives_stuck_and_broken_providers(
    start_gateway: GatewayFactory, monkeypatch: pytest.MonkeyPatch, limit: str
) -> None:
    # Whichever limit is shorter ends the probe.
    monkeypatch.setattr(provider_health, "MAX_PROBE_SECONDS", 0.01 if limit == "probe" else 60)
    client = start_gateway(provider_timeout_seconds=0.01 if limit == "provider" else 60)
    client.app.state.provider_registry.register(StuckProvider())
    client.app.state.provider_registry.register(BrokenProvider())

    providers = by_name(health(client, probe=True))

    assert providers["openai"]["probe_ok"] is True
    assert providers["stuck"]["probe_ok"] is False
    assert providers["broken"]["probe_ok"] is False


def test_probes_run_concurrently(start_gateway: GatewayFactory) -> None:
    arrived = asyncio.Event()

    class FirstProvider(MockLLMProvider):
        name = "first"

        async def health_check(self) -> bool:
            await arrived.wait()
            return True

    class SecondProvider(MockLLMProvider):
        name = "second"

        async def health_check(self) -> bool:
            arrived.set()
            return True

    client = start_gateway(provider_timeout_seconds=1)
    client.app.state.provider_registry.register(FirstProvider())
    client.app.state.provider_registry.register(SecondProvider())

    # One after the other, the first probe would wait for the second one until it times out.
    assert by_name(health(client, probe=True))["first"]["probe_ok"] is True


def test_invalid_probe_value_is_rejected(start_gateway: GatewayFactory) -> None:
    assert start_gateway().get(HEALTH_URL, params={"probe": "maybe"}).status_code == 422


def test_provider_list_is_unchanged(start_gateway: GatewayFactory) -> None:
    assert start_gateway().get("/v1/providers").json() == {
        "default_provider": "openai",
        "providers": ["mock", "openai", "gemini", "ollama"],
    }
