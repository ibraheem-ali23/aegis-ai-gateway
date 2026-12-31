import asyncio
import json
from collections.abc import AsyncGenerator
from typing import Any

import httpx
import pytest
from conftest import (
    STALL,
    UNAVAILABLE,
    FakeBody,
    FakeTime,
    GatewayFactory,
    Outcome,
    Upstreams,
    error_of,
    ndjson,
    sse,
)
from fastapi.testclient import TestClient
from starlette.requests import ClientDisconnect

from aegis_ai.providers import MockLLMProvider, ProviderUnavailableError
from aegis_ai.schemas import ChatCompletionChunk, ChatCompletionRequest

CHAT_URL = "/v1/chat/completions"
PROMPT = "private prompt text"
SECRET = "private upstream detail"


def openai_event(delta: dict[str, Any], finish_reason: str | None = None) -> dict[str, Any]:
    choice = {"index": 0, "delta": delta, "finish_reason": finish_reason}
    return {"id": "chatcmpl-1", "created": 1700000000, "model": "gpt-4o-mini", "choices": [choice]}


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


@pytest.fixture(autouse=True)
def streaming_vendors(upstreams: Upstreams) -> None:
    upstreams.outcomes = {vendor: [FakeBody(*parts)] for vendor, parts in STREAMS.items()}


def ask(
    client: TestClient, provider: str | None = None, *, stream: bool = True, **body: Any
) -> httpx.Response:
    return client.post(
        CHAT_URL,
        json={"messages": [{"role": "user", "content": PROMPT}], "stream": stream, **body},
        headers={"X-Aegis-Provider": provider} if provider else {},
    )


def events(response: httpx.Response) -> list[Any]:
    """Decode the events of a response, which must consist of nothing else."""
    assert response.status_code == 200
    *lines, rest = response.text.split("\n\n")
    assert rest == ""
    assert all(line.startswith("data: ") and "\n" not in line for line in lines)
    data = [line.removeprefix("data: ") for line in lines]
    return [event if event == "[DONE]" else json.loads(event) for event in data]


def text(chunks: list[Any]) -> str:
    return "".join(
        choice["delta"].get("content", "")
        for chunk in chunks
        if isinstance(chunk, dict)
        for choice in chunk.get("choices", [])
    )


def assert_streamed_by(response: httpx.Response, provider: str, *, fallback: bool) -> None:
    assert response.headers["X-Aegis-Provider"] == provider
    assert response.headers["X-Aegis-Fallback-Used"] == ("true" if fallback else "false")
    chunks = events(response)
    assert chunks[-1] == "[DONE]"
    assert text(chunks) == f"From {provider}"


def circuit(client: TestClient, provider: str = "openai") -> dict[str, Any]:
    report = client.get("/v1/providers/health").json()
    return {entry["name"]: entry for entry in report["providers"]}[provider]


def test_wire_format(start_gateway: GatewayFactory) -> None:
    response = ask(start_gateway())

    assert response.status_code == 200
    assert response.headers["Content-Type"] == "text/event-stream; charset=utf-8"
    assert response.headers["X-Aegis-Provider"] == "openai"
    assert response.headers["X-Aegis-Fallback-Used"] == "false"
    assert response.headers["Cache-Control"] == "no-cache"
    assert response.headers["Connection"] == "keep-alive"
    assert response.headers["X-Accel-Buffering"] == "no"
    assert "Content-Length" not in response.headers

    start = (
        'data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1700000000,'
        '"model":"gpt-4o-mini","choices":[{"index":0,"delta":'
    )
    assert response.text == (
        f'{start}{{"role":"assistant","content":""}}}}]}}\n\n'
        f'{start}{{"content":"From"}}}}]}}\n\n'
        f'{start}{{"content":" openai"}}}}]}}\n\n'
        f'{start}{{}},"finish_reason":"stop"}}]}}\n\n'
        "data: [DONE]\n\n"
    )


@pytest.mark.parametrize("provider", ["openai", "gemini", "ollama"])
def test_every_provider_streams(start_gateway: GatewayFactory, provider: str) -> None:
    client = start_gateway()

    assert_streamed_by(ask(client, provider), provider, fallback=False)
    assert circuit(client, provider)["total_successes"] == 1


def test_mock_streams_with_usage(start_gateway: GatewayFactory) -> None:
    client = start_gateway(default_provider="mock")

    chunks = events(ask(client, stream_options={"include_usage": True}))

    assert text(chunks) == f"Mock response to: {PROMPT}"
    assert chunks[-1] == "[DONE]"
    assert chunks[-2]["choices"] == []
    assert chunks[-2]["usage"] == {"prompt_tokens": 4, "completion_tokens": 9, "total_tokens": 13}
    assert all("usage" not in chunk for chunk in chunks[:-2])


def test_requests_without_stream_get_a_normal_response(
    start_gateway: GatewayFactory, upstreams: Upstreams
) -> None:
    upstreams.outcomes["openai"] = [
        httpx.Response(200, json={"choices": [{"message": {"content": "Whole"}}]})
    ]

    response = ask(start_gateway(), stream=False)

    assert response.headers["Content-Type"] == "application/json"
    assert response.json()["choices"][0]["message"]["content"] == "Whole"


@pytest.mark.parametrize(
    ("failure", "calls"),
    [
        (UNAVAILABLE, 3),
        (httpx.ConnectError("unreachable"), 3),
        (httpx.ReadTimeout("slow"), 1),
        (FakeBody(b""), 3),
        (FakeBody(httpx.ReadError("broken")), 3),
        (FakeBody(sse({"error": {"message": SECRET}})), 3),
    ],
    ids=["unavailable", "unreachable", "timeout", "empty", "broken", "error-event"],
)
def test_failure_before_the_first_chunk_falls_back(
    start_gateway: GatewayFactory, upstreams: Upstreams, failure: Outcome, calls: int
) -> None:
    upstreams.outcomes["openai"] = [failure]
    client = start_gateway()

    assert_streamed_by(ask(client), "gemini", fallback=True)
    assert upstreams.calls == ["openai"] * calls + ["gemini"]
    assert circuit(client)["failure_count"] == 1


def test_open_circuit_streams_from_the_fallback_at_once(
    start_gateway: GatewayFactory, upstreams: Upstreams, fake_time: FakeTime
) -> None:
    upstreams.outcomes["openai"] = [UNAVAILABLE, FakeBody(*STREAMS["openai"])]
    client = start_gateway(circuit_breaker_failure_threshold=1, retry_max_attempts=1)

    for _ in range(3):
        assert_streamed_by(ask(client), "gemini", fallback=True)
    assert upstreams.calls.count("openai") == 1

    fake_time.advance(30)
    assert_streamed_by(ask(client), "openai", fallback=False)
    assert circuit(client)["circuit_state"] == "closed"


def test_local_stream_stays_local_unless_cloud_fallback_is_allowed(
    start_gateway: GatewayFactory, upstreams: Upstreams
) -> None:
    upstreams.outcomes["ollama"] = [UNAVAILABLE]

    assert ask(start_gateway(default_provider="ollama")).status_code == 502
    assert set(upstreams.calls) == {"ollama"}

    allowed = start_gateway(default_provider="ollama", allow_cloud_fallback_from_local=True)
    assert_streamed_by(ask(allowed), "openai", fallback=True)


@pytest.mark.parametrize(
    ("failure", "provider", "status"),
    [
        (UNAVAILABLE, None, 502),
        (UNAVAILABLE, "openai", 502),
        (httpx.Response(401), None, 502),
        (httpx.Response(400), "openai", 502),
        (httpx.Response(429, headers={"Retry-After": "50"}), "openai", 502),
        (httpx.ReadTimeout("slow"), "openai", 504),
        (httpx.PoolTimeout("full"), None, 503),
        (UNAVAILABLE, "unknown", 404),
    ],
)
def test_errors_before_the_first_chunk_are_the_same_as_without_streaming(
    start_gateway: GatewayFactory,
    upstreams: Upstreams,
    failure: Outcome,
    provider: str | None,
    status: int,
) -> None:
    upstreams.outcomes = {vendor: [failure] for vendor in upstreams.outcomes}

    streamed = ask(start_gateway(), provider)
    normal = ask(start_gateway(), provider, stream=False)

    assert streamed.status_code == status
    assert error_of(streamed) == error_of(normal)
    assert set(streamed.headers) == set(normal.headers)
    assert streamed.headers.get("Retry-After") == normal.headers.get("Retry-After")
    assert "X-Aegis-Provider" not in streamed.headers


def test_open_circuit_returns_service_unavailable(
    start_gateway: GatewayFactory, upstreams: Upstreams, fake_time: FakeTime
) -> None:
    upstreams.outcomes["openai"] = [UNAVAILABLE]
    client = start_gateway(circuit_breaker_failure_threshold=1, retry_max_attempts=1)
    assert ask(client, "openai").status_code == 502
    fake_time.advance(9.5)

    response = ask(client, "openai")

    assert (response.status_code, response.headers["Retry-After"]) == (503, "21")
    assert response.headers["Content-Type"] == "application/json"
    assert upstreams.calls == ["openai"]


@pytest.mark.parametrize(
    ("ending", "error_type", "code", "message", "failures"),
    [
        (
            httpx.RemoteProtocolError(SECRET),
            "api_error",
            "provider_unavailable",
            "openai dropped the connection",
            1,
        ),
        (STALL, "timeout_error", "provider_timeout", "openai sent no data for 0.01 seconds", 1),
        (b"", "api_error", "provider_unavailable", "openai ended the stream too early", 1),
        (
            sse({"error": {"message": SECRET}}),
            "api_error",
            "provider_unavailable",
            "openai reported an error during the stream",
            1,
        ),
        (sse([SECRET]), "api_error", "provider_error", "openai returned a malformed response", 0),
    ],
    ids=["dropped", "stalled", "cut-off", "error-event", "malformed"],
)
def test_failure_during_the_stream_ends_with_an_error_event(
    start_gateway: GatewayFactory,
    upstreams: Upstreams,
    ending: Any,
    error_type: str,
    code: str,
    message: str,
    failures: int,
) -> None:
    upstreams.outcomes["openai"] = [FakeBody(*STREAMS["openai"][:2], ending)]
    client = start_gateway(stream_chunk_timeout_seconds=0.01)

    response = ask(client)

    assert response.headers["X-Aegis-Provider"] == "openai"
    *chunks, error = events(response)
    assert text(chunks) == "From"
    assert error == {
        "error": {
            "message": message,
            "type": error_type,
            "param": None,
            "code": code,
            "request_id": response.headers.get("X-Request-ID"),
        }
    }
    assert "[DONE]" not in response.text
    assert not any(secret in response.text for secret in (SECRET, PROMPT, "test-key"))
    # The reply has already started, so nobody else can take over.
    assert upstreams.calls == ["openai"]
    assert upstreams.bodies[0].closed
    assert circuit(client)["total_failures"] == failures


def test_error_event_always_has_a_message(start_gateway: GatewayFactory) -> None:
    class SilentFailure(MockLLMProvider):
        name = "silent"

        async def stream_chat_completion(
            self, request: ChatCompletionRequest
        ) -> AsyncGenerator[ChatCompletionChunk, None]:
            async for chunk in super().stream_chat_completion(request):
                yield chunk
                raise ProviderUnavailableError

    client = start_gateway()
    client.app.state.provider_registry.register(SilentFailure())

    error = events(ask(client, "silent"))[-1]

    assert error["error"]["message"] == "Bad Gateway"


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
            "path": CHAT_URL,
            "raw_path": CHAT_URL.encode(),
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
            body = {"stream": True, "messages": [{"role": "user", "content": PROMPT}]}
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


@pytest.mark.parametrize(
    "breaks",
    ["while sending the headers", "while sending an event", "while waiting for the provider"],
)
def test_client_disconnect_frees_a_half_open_circuit(
    start_gateway: GatewayFactory, upstreams: Upstreams, fake_time: FakeTime, breaks: str
) -> None:
    upstreams.outcomes["openai"] = [UNAVAILABLE, HANGING, HANGING, FakeBody(*STREAMS["openai"])]
    client = start_gateway(circuit_breaker_failure_threshold=1, retry_max_attempts=1)
    assert ask(client, "openai").status_code == 502
    fake_time.advance(30)

    for attempt in range(2):
        connection = Connection(client.app, breaks=breaks)
        client.portal.call(connection.run)

        # Each event reaches the client right away and not only with the end of the reply.
        assert ("From" in connection.body) is (breaks != "while sending the headers")
        assert "[DONE]" not in connection.body
        assert upstreams.bodies[attempt].closed
        state = circuit(client)
        assert (state["circuit_state"], state["total_failures"]) == ("half_open", 1)

    assert_streamed_by(ask(client, "openai"), "openai", fallback=False)
    assert circuit(client)["circuit_state"] == "closed"


def test_lost_connection_on_newer_servers_frees_a_half_open_circuit(
    start_gateway: GatewayFactory, upstreams: Upstreams, fake_time: FakeTime
) -> None:
    upstreams.outcomes["openai"] = [UNAVAILABLE, HANGING, FakeBody(*STREAMS["openai"])]
    client = start_gateway(circuit_breaker_failure_threshold=1, retry_max_attempts=1)
    assert ask(client, "openai").status_code == 502
    fake_time.advance(30)

    # From version 2.4 on, servers report a disconnect by failing to send.
    connection = Connection(client.app, breaks="with an error", spec_version="2.4")
    with pytest.raises(ClientDisconnect):
        client.portal.call(connection.run)

    assert upstreams.bodies[0].closed
    assert_streamed_by(ask(client, "openai"), "openai", fallback=False)


def test_schema_describes_both_formats(start_gateway: GatewayFactory) -> None:
    schema = start_gateway().get("/openapi.json").json()

    content = schema["paths"][CHAT_URL]["post"]["responses"]["200"]["content"]
    assert set(content) == {"application/json", "text/event-stream"}
    assert content["application/json"]["schema"]["$ref"].endswith("/ChatCompletionResponse")
