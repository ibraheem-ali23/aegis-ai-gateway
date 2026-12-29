import asyncio
import time
from collections.abc import Mapping
from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel

from aegis_ai.core.config import Settings
from aegis_ai.providers import BaseLLMProvider, MockLLMProvider, ProviderRegistry
from aegis_ai.resilience import CircuitBreakerRegistry, CircuitSnapshot, CircuitState

MAX_PROBE_SECONDS = 5.0


class OverallStatus(StrEnum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"


class ProviderHealth(BaseModel):
    name: str
    is_local: bool
    is_default: bool
    healthy: bool
    circuit_state: CircuitState
    failure_count: int
    cooldown_remaining_seconds: float
    last_failure_at: datetime | None
    total_successes: int
    total_failures: int
    total_short_circuits: int
    # Only part of the response when probes were requested.
    probe_ok: bool | None = None
    probe_latency_ms: float | None = None


class ProvidersHealthResponse(BaseModel):
    status: OverallStatus
    default_provider: str
    providers: list[ProviderHealth]


async def report_provider_health(
    settings: Settings,
    registry: ProviderRegistry,
    breakers: CircuitBreakerRegistry,
    *,
    probe: bool = False,
) -> ProvidersHealthResponse:
    """Describe every registered provider from its circuit state.

    With probe, each provider is also called once. The result is only reported: it does not count
    for the circuit, so that monitoring cannot disable a provider or hide a real outage.
    """
    providers = [registry.get(name) for name in registry.list_names()]
    probes: dict[str, dict[str, Any]] = {}
    if probe:
        timeout = min(MAX_PROBE_SECONDS, settings.provider_timeout_seconds)
        results = await asyncio.gather(*(_probe(provider, timeout) for provider in providers))
        probes = {
            provider.name: result for provider, result in zip(providers, results, strict=True)
        }

    snapshots = breakers.all_snapshots(provider.name for provider in providers)
    return ProvidersHealthResponse(
        status=_overall_status(snapshots),
        default_provider=settings.default_provider,
        providers=[
            ProviderHealth(
                name=provider.name,
                is_local=provider.is_local,
                is_default=provider.name == settings.default_provider,
                healthy=snapshot.state is CircuitState.CLOSED,
                circuit_state=snapshot.state,
                failure_count=snapshot.failure_count,
                cooldown_remaining_seconds=round(snapshot.cooldown_remaining_seconds, 3),
                last_failure_at=snapshot.last_failure_at,
                total_successes=snapshot.total_successes,
                total_failures=snapshot.total_failures,
                total_short_circuits=snapshot.total_short_circuits,
                **probes.get(provider.name, {}),
            )
            for provider, snapshot in zip(providers, snapshots.values(), strict=True)
        ],
    )


def _overall_status(snapshots: Mapping[str, CircuitSnapshot]) -> OverallStatus:
    # The mock is always registered, so it only counts when nothing else could serve requests.
    real = [s.state for name, s in snapshots.items() if name != MockLLMProvider.name]
    states = set(real or [s.state for s in snapshots.values()])
    if states <= {CircuitState.CLOSED}:
        return OverallStatus.HEALTHY
    if states == {CircuitState.OPEN}:
        return OverallStatus.UNHEALTHY
    return OverallStatus.DEGRADED


async def _probe(provider: BaseLLMProvider, timeout: float) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        async with asyncio.timeout(timeout):
            ok = await provider.health_check()
    except Exception:
        # Whatever goes wrong here is the answer to the question, not an error of the report.
        ok = False
    latency = (time.perf_counter() - started) * 1000
    return {"probe_ok": ok, "probe_latency_ms": round(latency, 2)}
