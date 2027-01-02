import asyncio
import json
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import ExitStack
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from aegis_ai import main
from aegis_ai.api.routes import get_executor
from aegis_ai.core.config import Settings, get_settings
from aegis_ai.providers import BaseLLMProvider, ProviderRegistry
from aegis_ai.resilience import (
    CircuitBreakerRegistry,
    CircuitSnapshot,
    ResilientExecutor,
    build_circuit_breakers,
    build_executor,
)

OPENAI_OK = httpx.Response(
    200, json={"choices": [{"message": {"content": "From openai"}, "finish_reason": "stop"}]}
)
GEMINI_OK = httpx.Response(
    200, json={"candidates": [{"content": {"parts": [{"text": "From gemini"}]}}]}
)
OLLAMA_OK = httpx.Response(200, json={"message": {"content": "From ollama"}})
UNAVAILABLE = httpx.Response(503, json={"error": "private upstream detail"})


class STALL:
    """Marks the point where a fake body stops sending but keeps the connection open."""


class FakeBody(httpx.AsyncByteStream):
    """Response body that plays back its parts; an exception breaks the connection."""

    def __init__(self, *parts: bytes | Exception | type[STALL]) -> None:
        self.parts = parts
        self.closed = False
        self.read_to_end = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for part in self.parts:
            if part is STALL:
                await asyncio.Event().wait()
            if isinstance(part, Exception):
                raise part
            yield part
        self.read_to_end = True

    async def aclose(self) -> None:
        self.closed = True


def error_of(response: httpx.Response) -> dict[str, Any]:
    """Return the error of a failed request without its ID, after checking the OpenAI format."""
    assert response.headers["Content-Type"] == "application/json"
    body = response.json()
    assert set(body) == {"error"}
    error = body["error"]
    assert set(error) == {"message", "type", "param", "code", "request_id"}
    assert error.pop("request_id") == response.headers["X-Request-ID"]
    return error


def sse(*events: Any) -> bytes:
    """Encode server-sent events as OpenAI and Gemini do."""
    return b"".join(
        b"data: " + (event if isinstance(event, bytes) else json.dumps(event).encode()) + b"\n\n"
        for event in events
    )


def ndjson(*events: Any) -> bytes:
    """Encode one JSON object per line as Ollama does."""
    return b"".join(json.dumps(event).encode() + b"\n" for event in events)


def openai_event(delta: dict[str, Any], finish_reason: str | None = None) -> dict[str, Any]:
    choice = {"index": 0, "delta": delta, "finish_reason": finish_reason}
    return {"id": "chatcmpl-1", "created": 1700000000, "model": "gpt-6-luna", "choices": [choice]}


STREAMS: dict[str, list[bytes]] = {
    "openai": [
        sse(openai_event({"role": "assistant", "content": ""})),
        sse(openai_event({"content": "From"})),
        sse(openai_event({"content": " openai"})),
        sse(openai_event({}, "stop"), b"[DONE]"),
    ],
    "gemini": [
        sse({"candidates": [{"content": {"parts": [{"text": "From"}]}}]}),
        sse(
            {"candidates": [{"content": {"parts": [{"text": " gemini"}]}, "finishReason": "STOP"}]}
        ),
    ],
    "ollama": [
        ndjson({"message": {"content": "From"}, "done": False}),
        ndjson({"message": {"content": " ollama"}, "done": False}),
        ndjson({"message": {"content": ""}, "done": True, "done_reason": "stop"}),
    ],
}
# Starts an answer and then keeps the connection open without sending anything.
HANGING = FakeBody(*STREAMS["openai"][:2], STALL)


class Connection:
    """Client connection as an ASGI server presents it, which can break off at any point."""

    def __init__(self, app: Any, *, breaks: str, spec_version: str = "2.3") -> None:
        self.app = app
        self.breaks = breaks
        self.scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": spec_version},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/v1/chat/completions",
            "raw_path": b"/v1/chat/completions",
            "query_string": b"",
            "headers": [(b"content-type", b"application/json"), (b"x-aegis-provider", b"openai")],
        }
        self.sent: list[dict[str, Any]] = []
        self.request_was_read = False
        self.disconnected = asyncio.Event()

    @property
    def body(self) -> str:
        return b"".join(message.get("body", b"") for message in self.sent).decode()

    async def run(self) -> None:
        # A stream that is not cleaned up would hang here instead of failing the test.
        async with asyncio.timeout(2):
            await self.app(self.scope, self._receive, self._send)

    async def _receive(self) -> dict[str, Any]:
        if not self.request_was_read:
            self.request_was_read = True
            body = {"stream": True, "messages": [{"role": "user", "content": "Hello"}]}
            return {"type": "http.request", "body": json.dumps(body).encode()}
        await self.disconnected.wait()
        return {"type": "http.disconnect"}

    async def _send(self, message: dict[str, Any]) -> None:
        self.sent.append(message)
        if self.breaks == "while sending the headers" or "From" in self.body:
            if self.breaks == "with an error":
                raise OSError("connection lost")
            self.disconnected.set()
            if self.breaks != "while waiting for the provider":
                await asyncio.Event().wait()


Outcome = httpx.Response | FakeBody | Exception


class Upstreams:
    """Fake vendor APIs, addressed by host, that play back outcomes; the last one repeats."""

    def __init__(self) -> None:
        self.outcomes: dict[str, list[Outcome]] = {
            "openai": [OPENAI_OK],
            "gemini": [GEMINI_OK],
            "ollama": [OLLAMA_OK],
        }
        self.requests: list[tuple[str, httpx.Request]] = []
        self.clients: list[httpx.AsyncClient] = []
        self.bodies: list[FakeBody] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        vendor = request.url.host.removesuffix(".test")
        outcomes = self.outcomes[vendor]
        outcome = outcomes[min(self.calls.count(vendor), len(outcomes) - 1)]
        self.requests.append((vendor, request))
        if isinstance(outcome, Exception):
            raise outcome
        if isinstance(outcome, FakeBody):
            self.bodies.append(FakeBody(*outcome.parts))
            return httpx.Response(200, stream=self.bodies[-1])
        return httpx.Response(outcome.status_code, headers=outcome.headers, content=outcome.content)

    @property
    def calls(self) -> list[str]:
        return [vendor for vendor, _ in self.requests]


GatewayFactory = Callable[..., TestClient]


class FakeTime:
    """Clock that only moves when a test sleeps on it or advances it."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.advance(seconds)


@pytest.fixture
def fake_time() -> FakeTime:
    return FakeTime()


def new_executor(
    fake_time: FakeTime,
    *providers: BaseLLMProvider,
    breakers: CircuitBreakerRegistry | None = None,
    **overrides: Any,
) -> ResilientExecutor:
    """Create an executor; the first provider is the default one unless overridden."""
    registry = ProviderRegistry()
    for provider in providers:
        registry.register(provider)
    settings = Settings(
        **{"default_provider": providers[0].name, "retry_jitter": False, **overrides}
    )
    return build_executor(
        settings,
        registry,
        breakers or build_circuit_breakers(settings, clock=fake_time.clock),
        sleep=fake_time.sleep,
        clock=fake_time.clock,
    )


@pytest.fixture
def breakers(fake_time: FakeTime) -> CircuitBreakerRegistry:
    """Circuit breakers that a test shares between requests; two failures open a circuit."""
    return build_circuit_breakers(
        Settings(circuit_breaker_failure_threshold=2), clock=fake_time.clock
    )


def circuit(breakers: CircuitBreakerRegistry, name: str = "openai") -> CircuitSnapshot:
    return breakers.get(name).snapshot()


def open_circuit(breakers: CircuitBreakerRegistry, name: str, cooldown: float = 30.0) -> None:
    breaker = breakers.get(name)
    while breaker.accepts_calls():
        permit = breaker.try_acquire()
        assert permit is not None
        permit.record_failure(cooldown)


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep real API keys and local overrides out of the tests."""
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    for field in Settings.model_fields:
        monkeypatch.delenv(field.upper(), raising=False)
    get_settings.cache_clear()


LogReader = Callable[[], list[dict[str, Any]]]


@pytest.fixture
def read_logs(capsys: pytest.CaptureFixture[str]) -> LogReader:
    """Return what the gateway has logged since the last call. Every line has to be JSON."""

    def read() -> list[dict[str, Any]]:
        entries = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
        return [entry for entry in entries if entry["logger"].startswith("aegis_ai")]

    return read


@pytest.fixture
def upstreams(monkeypatch: pytest.MonkeyPatch) -> Upstreams:
    upstreams = Upstreams()
    real_client = httpx.AsyncClient

    def create_client(**options: Any) -> httpx.AsyncClient:
        client = real_client(**options, transport=httpx.MockTransport(upstreams))
        upstreams.clients.append(client)
        return client

    monkeypatch.setattr(httpx, "AsyncClient", create_client)
    return upstreams


@pytest.fixture
def start_gateway(
    upstreams: Upstreams, fake_time: FakeTime, monkeypatch: pytest.MonkeyPatch
) -> Iterator[GatewayFactory]:
    """Start gateways with every provider enabled and openai as the default.

    They run their lifespan like on a server and are shut down after the test.
    """
    running = ExitStack()

    def start(**overrides: Any) -> TestClient:
        settings = Settings(
            **{
                "default_provider": "openai",
                "openai_api_key": "openai-test-key",
                "openai_base_url": "https://openai.test/v1",
                "gemini_api_key": "gemini-test-key",
                "gemini_base_url": "https://gemini.test",
                "ollama_base_url": "http://ollama:11434",
                "retry_jitter": False,
                **overrides,
            }
        )
        monkeypatch.setattr(main, "get_settings", lambda: settings)
        app = main.create_app()
        app.state.circuit_breakers = build_circuit_breakers(settings, clock=fake_time.clock)
        app.dependency_overrides[get_settings] = lambda: settings
        app.dependency_overrides[get_executor] = lambda: build_executor(
            settings,
            app.state.provider_registry,
            app.state.circuit_breakers,
            sleep=fake_time.sleep,
            clock=fake_time.clock,
        )
        return running.enter_context(TestClient(app))

    with running:
        yield start
