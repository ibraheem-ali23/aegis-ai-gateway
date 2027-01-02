import asyncio
import logging
import re
from collections.abc import AsyncGenerator
from typing import Any

import httpx
import pytest
from conftest import (
    OPENAI_OK,
    STALL,
    STREAMS,
    UNAVAILABLE,
    Connection,
    FakeBody,
    FakeTime,
    GatewayFactory,
    LogReader,
    Outcome,
    Upstreams,
    openai_event,
    sse,
)
from fastapi.testclient import TestClient

from aegis_ai.api.middleware import RequestContextMiddleware
from aegis_ai.core.logging import get_request_id
from aegis_ai.providers import MockLLMProvider
from aegis_ai.schemas import ChatCompletionChunk, ChatCompletionRequest

CHAT_URL = "/v1/chat/completions"
PROMPT = "private prompt text"
GENERATED_ID = re.compile(r"req_[0-9a-f]{24}")
COMPLETED = "http_request_completed"
USAGE = {"prompt_tokens": 9, "completion_tokens": 3, "total_tokens": 12}
# What the classifier reports about the prompt above.
COMPLEXITY = {
    "complexity": "simple",
    "complexity_score": 0.0,
    "complexity_language": "en",
    "complexity_signals": [],
    "estimated_input_tokens": 12,
}


def ask(
    client: TestClient, provider: str | None = None, request_id: str = "trace-1", **body: Any
) -> httpx.Response:
    headers = {"X-Request-ID": request_id}
    if provider:
        headers["X-Aegis-Provider"] = provider
    return client.post(
        CHAT_URL, json={"messages": [{"role": "user", "content": PROMPT}], **body}, headers=headers
    )


def without_times(entry: dict[str, Any]) -> dict[str, Any]:
    """Return a log entry without the values that differ between runs, after checking them."""
    entry = dict(entry)
    assert entry.pop("timestamp")
    for name in ("duration_ms", "ttft_ms"):
        assert entry.pop(name, 0) >= 0
    return entry


def events(entries: list[dict[str, Any]], *ignored: str) -> list[dict[str, Any]]:
    """Return the entries without the fields that all entries have, except for the event."""
    common = ("timestamp", "logger", "request_id", *ignored)
    return [{k: v for k, v in entry.items() if k not in common} for entry in entries]


@pytest.mark.parametrize("sent", [None, "bad id", "a" * 65, "id\tx", "<script>"])
def test_missing_or_unsafe_request_id_is_generated(
    start_gateway: GatewayFactory, read_logs: LogReader, sent: str | None
) -> None:
    client = start_gateway()

    responses = [
        client.get("/health", headers={"X-Request-ID": sent} if sent else {}) for _ in range(2)
    ]

    ids = [response.headers["X-Request-ID"] for response in responses]
    assert all(GENERATED_ID.fullmatch(request_id) for request_id in ids)
    assert ids[0] != ids[1]
    assert [entry["request_id"] for entry in read_logs()] == ids


def test_valid_request_id_is_kept(start_gateway: GatewayFactory, read_logs: LogReader) -> None:
    response = start_gateway().get("/health", headers={"X-Request-ID": "my-trace_1.2"})

    assert response.headers.get_list("X-Request-ID") == ["my-trace_1.2"]
    (entry,) = read_logs()
    assert without_times(entry) == {
        "level": "INFO",
        "logger": "aegis_ai.api.middleware",
        "event": COMPLETED,
        "request_id": "my-trace_1.2",
        "method": "GET",
        "path": "/health",
        "status_code": 200,
    }


class Broken(MockLLMProvider):
    name = "broken"

    async def complete(self, request: ChatCompletionRequest) -> Any:
        raise RuntimeError(PROMPT)

    async def stream_chat_completion(
        self, request: ChatCompletionRequest
    ) -> AsyncGenerator[ChatCompletionChunk, None]:
        raise RuntimeError(PROMPT)
        yield


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("provider", "outcome", "status", "code"),
    [
        ("openai", None, 200, None),
        ("unknown", None, 404, "provider_not_found"),
        ("openai", httpx.Response(401), 502, "provider_error"),
        ("openai", UNAVAILABLE, 502, "provider_unavailable"),
        ("openai", httpx.PoolTimeout("full"), 503, "gateway_overloaded"),
        ("openai", httpx.ReadTimeout("slow"), 504, "provider_timeout"),
        ("broken", None, 500, "internal_server_error"),
    ],
)
def test_every_completion_has_an_id_and_one_log_entry(
    start_gateway: GatewayFactory,
    upstreams: Upstreams,
    read_logs: LogReader,
    provider: str,
    outcome: Outcome | None,
    status: int,
    code: str | None,
    stream: bool,
) -> None:
    upstreams.outcomes["openai"] = [
        outcome or (FakeBody(*STREAMS["openai"]) if stream else OPENAI_OK)
    ]
    client = start_gateway(retry_max_attempts=1)
    client.app.state.provider_registry.register(Broken())

    response = ask(client, provider, stream=stream)

    assert response.status_code == status
    assert response.headers.get_list("X-Request-ID") == ["trace-1"]
    logs = read_logs()
    assert {entry["request_id"] for entry in logs} == {"trace-1"}
    (completed,) = [entry for entry in logs if entry["event"] == COMPLETED]
    assert completed is logs[-1]
    assert (completed["status_code"], completed.get("error_code")) == (status, code)
    assert completed["stream"] is stream
    # Nothing was served, so there is no cost that could be known.
    assert ("cost_known" in completed) is (code is None)
    if code:
        assert completed["error_message"] == response.json()["error"]["message"]
        assert "stream_outcome" not in completed
    if provider == "openai":
        assert (completed["provider"], completed["attempts"]) == ("openai", 1)


@pytest.mark.parametrize(
    ("method", "path", "status", "code"),
    [
        ("GET", "/v1/unknown", 404, "not_found"),
        ("GET", CHAT_URL, 405, "method_not_allowed"),
        ("POST", CHAT_URL, 422, "validation_error"),
    ],
)
def test_rejected_requests_have_an_id_and_a_log_entry(
    start_gateway: GatewayFactory,
    read_logs: LogReader,
    method: str,
    path: str,
    status: int,
    code: str,
) -> None:
    # The query string can contain anything, so it is not logged.
    response = start_gateway().request(method, f"{path}?key=private")

    assert response.status_code == status
    (entry,) = read_logs()
    assert entry["request_id"] == response.headers["X-Request-ID"]
    assert (entry["method"], entry["path"]) == (method, path)
    assert (entry["status_code"], entry["error_code"]) == (status, code)
    assert "private" not in str(entry)


def test_log_entry_of_a_completion(
    start_gateway: GatewayFactory, upstreams: Upstreams, read_logs: LogReader
) -> None:
    upstreams.outcomes["openai"] = [
        httpx.Response(
            200,
            json={
                "model": "gpt-6-luna-2026-10-01",
                "choices": [{"message": {"content": "Hi"}}],
                "usage": USAGE,
            },
        )
    ]

    ask(start_gateway(), model="gpt-6-luna")

    (entry,) = read_logs()
    assert isinstance(entry["duration_ms"], float)
    assert without_times(entry) == {
        "level": "INFO",
        "logger": "aegis_ai.api.middleware",
        "event": COMPLETED,
        "request_id": "trace-1",
        "method": "POST",
        "path": CHAT_URL,
        "status_code": 200,
        "model": "gpt-6-luna-2026-10-01",
        "stream": False,
        "provider": "openai",
        "fallback_used": False,
        "attempts": 1,
        "cached_tokens": 0,
        "cost_known": True,
        "cost_usd": 0.0000024,
        **COMPLEXITY,
        **USAGE,
    }


def test_log_entry_of_a_complete_stream(
    start_gateway: GatewayFactory, upstreams: Upstreams, read_logs: LogReader
) -> None:
    usage = {**openai_event({}), "choices": [], "usage": USAGE}
    upstreams.outcomes["openai"] = [
        FakeBody(*STREAMS["openai"][:-1], sse(openai_event({}, "stop"), usage, b"[DONE]"))
    ]

    response = ask(start_gateway(), stream=True, stream_options={"include_usage": True})

    assert response.text.endswith("data: [DONE]\n\n")
    (entry,) = read_logs()
    assert 0 <= entry["ttft_ms"] <= entry["duration_ms"]
    assert without_times(entry) == {
        "level": "INFO",
        "logger": "aegis_ai.api.middleware",
        "event": COMPLETED,
        "request_id": "trace-1",
        "method": "POST",
        "path": CHAT_URL,
        "status_code": 200,
        "model": "gpt-6-luna",
        "stream": True,
        "provider": "openai",
        "fallback_used": False,
        "attempts": 1,
        "stream_outcome": "completed",
        "cached_tokens": 0,
        "cost_known": True,
        "cost_usd": 0.0000024,
        **COMPLEXITY,
        **USAGE,
    }


@pytest.mark.parametrize(
    ("ending", "code"),
    [(httpx.ReadError("broken"), "provider_unavailable"), (STALL, "provider_timeout")],
)
def test_log_entry_of_a_broken_stream(
    start_gateway: GatewayFactory,
    upstreams: Upstreams,
    read_logs: LogReader,
    ending: Any,
    code: str,
) -> None:
    upstreams.outcomes["openai"] = [FakeBody(*STREAMS["openai"][:2], ending)]
    client = start_gateway(stream_chunk_timeout_seconds=0.01, circuit_breaker_failure_threshold=1)

    response = ask(client, stream=True)

    assert '"request_id":"trace-1"' in response.text
    change, completed = read_logs()
    assert (change["event"], change["to_state"]) == ("circuit_state_change", "open")
    assert (completed["status_code"], completed["stream_outcome"]) == (200, "error")
    assert completed["error_code"] == code
    assert completed["ttft_ms"] <= completed["duration_ms"]
    assert change["request_id"] == completed["request_id"] == "trace-1"


@pytest.mark.parametrize(
    ("breaks", "spec_version"),
    [
        ("while sending the headers", "2.3"),
        ("while sending an event", "2.3"),
        ("while waiting for the provider", "2.3"),
        ("with an error", "2.4"),
    ],
)
def test_log_entry_of_a_disconnected_client(
    start_gateway: GatewayFactory,
    upstreams: Upstreams,
    read_logs: LogReader,
    breaks: str,
    spec_version: str,
) -> None:
    upstreams.outcomes["openai"] = [FakeBody(*STREAMS["openai"][:2], STALL)]
    client = start_gateway()

    connection = Connection(client.app, breaks=breaks, spec_version=spec_version)
    client.portal.call(connection.run)

    (entry,) = read_logs()
    assert (entry["event"], entry["stream_outcome"]) == (COMPLETED, "client_disconnected")
    assert (entry["status_code"], entry["provider"]) == (200, "openai")
    assert "error_code" not in entry
    # The provider reports the tokens at the end, which was not reached.
    assert entry["cost_known"] is False
    assert "cost_usd" not in entry


def test_stream_is_logged_at_its_end(
    start_gateway: GatewayFactory, upstreams: Upstreams, read_logs: LogReader
) -> None:
    upstreams.outcomes["openai"] = [FakeBody(*STREAMS["openai"])]
    logs_after_message = []

    class Observed(Connection):
        async def _send(self, message: dict[str, Any]) -> None:
            self.sent.append(message)
            logs_after_message.append(read_logs())

    client = start_gateway()
    client.portal.call(Observed(client.app, breaks="never").run)

    # The headers, four chunks, the end marker, and the end of the body.
    assert logs_after_message == [[]] * 7
    assert [entry["event"] for entry in read_logs()] == [COMPLETED]


def test_one_id_connects_all_events_of_a_request(
    start_gateway: GatewayFactory, upstreams: Upstreams, read_logs: LogReader
) -> None:
    limited = httpx.Response(429, headers={"Retry-After": "2"})
    upstreams.outcomes["openai"] = [limited, UNAVAILABLE]
    upstreams.outcomes["gemini"] = [httpx.ReadTimeout("slow")]
    client = start_gateway(circuit_breaker_failure_threshold=1)

    response = ask(client)

    assert response.headers["X-Aegis-Provider"] == "ollama"
    logs = read_logs()
    assert {entry["request_id"] for entry in logs} == {"trace-1"}
    opened = {
        "level": "WARNING",
        "event": "circuit_state_change",
        "from_state": "closed",
        "to_state": "open",
        "failure_count": 1,
        "cooldown_seconds": 30.0,
    }
    retry = {
        "level": "WARNING",
        "event": "provider_retry",
        "provider": "openai",
        "max_attempts": 3,
    }
    fallback = {"level": "WARNING", "event": "provider_fallback"}
    assert events(logs[:-1]) == [
        {**retry, "attempt": 1, "delay_seconds": 2.0, "reason": "rate_limited"},
        {**retry, "attempt": 2, "delay_seconds": 1.0, "reason": "unavailable"},
        {**opened, "provider": "openai"},
        {
            **fallback,
            "from_provider": "openai",
            "to_provider": "gemini",
            "reason": "unavailable",
        },
        {**opened, "provider": "gemini"},
        {**fallback, "from_provider": "gemini", "to_provider": "ollama", "reason": "timeout"},
    ]
    assert logs[-1]["event"] == COMPLETED
    assert (logs[-1]["fallback_used"], logs[-1]["attempts"]) == (True, 5)


def test_retry_after_a_timeout_is_logged(
    start_gateway: GatewayFactory, upstreams: Upstreams, read_logs: LogReader
) -> None:
    upstreams.outcomes["openai"] = [httpx.ReadTimeout("slow"), OPENAI_OK]

    assert ask(start_gateway(), "openai").status_code == 200

    retry, _ = read_logs()
    assert (retry["event"], retry["reason"]) == ("provider_retry", "timeout")


def test_recovery_of_a_circuit_is_logged(
    start_gateway: GatewayFactory,
    upstreams: Upstreams,
    read_logs: LogReader,
    fake_time: FakeTime,
) -> None:
    limited = httpx.Response(429, headers={"Retry-After": "90"})
    upstreams.outcomes["openai"] = [limited, OPENAI_OK]
    client = start_gateway()
    ask(client, request_id="first")
    ask(client, request_id="second")
    fake_time.advance(90)
    ask(client, request_id="third")

    logs = [entry for entry in read_logs() if entry["event"] != COMPLETED]

    fallback = {
        "level": "WARNING",
        "event": "provider_fallback",
        "from_provider": "openai",
        "to_provider": "gemini",
    }
    change = {"event": "circuit_state_change", "provider": "openai"}
    assert events(logs) == [
        {
            **change,
            "level": "WARNING",
            "from_state": "closed",
            "to_state": "open",
            "failure_count": 1,
            "cooldown_seconds": 90.0,
        },
        {**fallback, "reason": "rate_limited"},
        {**fallback, "reason": "circuit_open"},
        {
            **change,
            "level": "INFO",
            "from_state": "open",
            "to_state": "half_open",
            "failure_count": 1,
            "cooldown_seconds": 0.0,
        },
        {
            **change,
            "level": "INFO",
            "from_state": "half_open",
            "to_state": "closed",
            "failure_count": 0,
            "cooldown_seconds": 0.0,
        },
    ]
    ids = [entry["request_id"] for entry in logs]
    assert ids == ["first", "first", "second", "third", "third"]


@pytest.mark.parametrize(
    ("failing", "expected"),
    [
        # Both skipped: the request moves away from the default provider.
        (None, [("openai", "ollama", "circuit_open")]),
        # Gemini is skipped after openai has failed: openai is the reason for the fallback.
        ("openai", [("openai", "ollama", "unavailable")]),
    ],
)
def test_skipped_fallbacks_are_not_logged_as_used(
    start_gateway: GatewayFactory,
    upstreams: Upstreams,
    read_logs: LogReader,
    failing: str | None,
    expected: list[tuple[str, str, str]],
) -> None:
    client = start_gateway(circuit_breaker_failure_threshold=1, retry_max_attempts=1)
    for name in {"openai", "gemini"} - {failing}:
        client.app.state.circuit_breakers.get(name).try_acquire().record_failure()
    upstreams.outcomes["openai"] = [UNAVAILABLE]
    read_logs()

    assert ask(client).headers["X-Aegis-Provider"] == "ollama"

    fallbacks = [entry for entry in read_logs() if entry["event"] == "provider_fallback"]
    assert [(f["from_provider"], f["to_provider"], f["reason"]) for f in fallbacks] == expected


def test_request_without_any_call_is_logged_without_a_provider(
    start_gateway: GatewayFactory, read_logs: LogReader
) -> None:
    client = start_gateway(circuit_breaker_failure_threshold=1)
    client.app.state.circuit_breakers.get("openai").try_acquire().record_failure()
    read_logs()

    ask(client, "openai")

    (entry,) = read_logs()
    assert (entry["status_code"], entry["error_code"]) == (503, "circuit_breaker_open")
    assert not {"provider", "attempts", "fallback_used"} & set(entry)


@pytest.mark.parametrize("stream", [False, True])
def test_exhausted_pool_is_logged(
    start_gateway: GatewayFactory, upstreams: Upstreams, read_logs: LogReader, stream: bool
) -> None:
    upstreams.outcomes["openai"] = [httpx.PoolTimeout("full")]

    ask(start_gateway(), stream=stream)

    exhausted, completed = read_logs()
    assert events([exhausted]) == [
        {"level": "WARNING", "event": "http_pool_exhausted", "provider": "openai"}
    ]
    assert exhausted["request_id"] == completed["request_id"] == "trace-1"


def test_prompts_replies_and_keys_are_never_logged(
    start_gateway: GatewayFactory, upstreams: Upstreams, capsys: pytest.CaptureFixture[str]
) -> None:
    upstreams.outcomes["openai"] = [UNAVAILABLE, httpx.Response(400, text=PROMPT)]
    client = start_gateway(log_level="DEBUG", log_prompts=True, retry_max_attempts=1)
    client.app.state.provider_registry.register(Broken())

    for provider in (None, "openai", "broken", "gemini"):
        ask(client, provider)
        ask(client, provider, stream=True)

    output = capsys.readouterr()
    assert output.out.count(COMPLETED) == 8
    for text in (PROMPT, "From gemini", "test-key", "private upstream detail"):
        assert text not in output.out + output.err


def test_text_format(start_gateway: GatewayFactory, capsys: pytest.CaptureFixture[str]) -> None:
    ask(start_gateway(log_format="text"))

    lines = [line for line in capsys.readouterr().out.splitlines() if COMPLETED in line]
    assert len(lines) == 1
    assert " request_id=trace-1 method=POST path=/v1/chat/completions status_code=200 " in lines[0]
    assert lines[0].endswith(" provider=openai fallback_used=false attempts=1 cost_known=false")


async def call(app: Any, request_id: str = "trace-1", **scope: Any) -> list[dict[str, Any]]:
    """Send a request through the middleware alone and return the messages of the response."""
    sent: list[dict[str, Any]] = []

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    headers = [(b"x-request-id", request_id.encode())]
    scope = {"type": "http", "method": "GET", "path": "/", "headers": headers, **scope}
    await RequestContextMiddleware(app)(scope, None, send)
    return sent


async def test_simultaneous_requests_keep_their_ids(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    seen: dict[str, set[str | None]] = {"a": set(), "b": set()}

    async def app(scope: Any, receive: Any, send: Any) -> None:
        for _ in range(3):
            seen[scope["path"]].add(get_request_id())
            await asyncio.sleep(0)
        assert scope["state"]["request_id"] == get_request_id()
        await send({"type": "http.response.start", "status": 204})
        await send({"type": "http.response.body"})

    responses = await asyncio.gather(*(call(app, f"id-{name}", path=name) for name in seen))

    assert seen == {"a": {"id-a"}, "b": {"id-b"}}
    assert [r[0]["headers"] for r in responses] == [
        [(b"x-request-id", b"id-a")],
        [(b"x-request-id", b"id-b")],
    ]
    assert get_request_id() is None


@pytest.mark.parametrize("started", [False, True])
async def test_unfinished_responses_are_reported_to_the_server(
    caplog: pytest.LogCaptureFixture, started: bool
) -> None:
    caplog.set_level(logging.INFO)

    async def app(scope: Any, receive: Any, send: Any) -> None:
        if started:
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"part", "more_body": True})
        raise RuntimeError

    with pytest.raises(RuntimeError):
        await call(app)

    assert get_request_id() is None
    (record,) = caplog.records
    assert (record.message, record.status_code) == (COMPLETED, 200 if started else None)


async def test_other_connections_are_passed_on() -> None:
    async def app(scope: Any, receive: Any, send: Any) -> None:
        await send({"type": scope["type"], "request_id": get_request_id()})

    assert await call(app, type="lifespan") == [{"type": "lifespan", "request_id": None}]
