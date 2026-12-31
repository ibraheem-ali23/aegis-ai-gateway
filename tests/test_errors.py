import json
import logging
from collections.abc import AsyncGenerator
from typing import Any

import httpx
import pytest
from conftest import UNAVAILABLE, GatewayFactory, Outcome, Upstreams, error_of
from fastapi.testclient import TestClient

from aegis_ai.providers import (
    GatewayOverloadedError,
    MockLLMProvider,
    ProviderError,
    ProviderNotFoundError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from aegis_ai.resilience import CircuitBreakerOpenError, DeadlineExceededError
from aegis_ai.schemas import ChatCompletionChunk, ChatCompletionRequest

CHAT_URL = "/v1/chat/completions"
SENTINEL = "TOP_SECRET_USER_PROMPT_12345"
MESSAGES = [{"role": "user", "content": SENTINEL}]


def ask(client: TestClient, provider: str | None = None, **body: Any) -> httpx.Response:
    return client.post(
        CHAT_URL,
        json={"messages": MESSAGES, **body},
        headers={"X-Aegis-Provider": provider} if provider else {},
    )


def expected(message: str, error_type: str, code: str, param: str | None = None) -> dict[str, Any]:
    return {"message": message, "type": error_type, "param": param, "code": code}


class Failing(MockLLMProvider):
    """Provider that raises an error, for streams either before or after the first chunk."""

    def __init__(self, error: Exception, *, after_first_chunk: bool = False) -> None:
        super().__init__()
        self.name = "failing"
        self.error = error
        self.after_first_chunk = after_first_chunk

    async def complete(self, request: ChatCompletionRequest) -> Any:
        raise self.error

    async def stream_chat_completion(
        self, request: ChatCompletionRequest
    ) -> AsyncGenerator[ChatCompletionChunk, None]:
        async for chunk in super().stream_chat_completion(request):
            if self.after_first_chunk:
                yield chunk
            raise self.error


def start_failing(start_gateway: GatewayFactory, provider: Failing) -> TestClient:
    client = start_gateway(retry_max_attempts=1)
    client.app.state.provider_registry.register(provider)
    # Errors that reach the server are part of what these tests check.
    return TestClient(client.app, raise_server_exceptions=False)


@pytest.mark.parametrize(
    ("error", "status", "retry_after", "error_body"),
    [
        (
            ProviderNotFoundError("missing"),
            404,
            None,
            expected("missing", "not_found_error", "provider_not_found"),
        ),
        (
            ProviderError("rejected"),
            502,
            None,
            expected("rejected", "api_error", "provider_error"),
        ),
        (
            ProviderUnavailableError("down"),
            502,
            None,
            expected("down", "api_error", "provider_unavailable"),
        ),
        (
            ProviderUnavailableError("limited", retry_after=6.2),
            502,
            "7",
            expected("limited", "api_error", "provider_unavailable"),
        ),
        (
            ProviderUnavailableError("limited", retry_after=0),
            502,
            "1",
            expected("limited", "api_error", "provider_unavailable"),
        ),
        (
            CircuitBreakerOpenError("openai", 20.5),
            503,
            "21",
            expected(
                "openai is temporarily disabled by its circuit breaker",
                "service_unavailable_error",
                "circuit_breaker_open",
            ),
        ),
        (
            GatewayOverloadedError("full"),
            503,
            "1",
            expected("full", "service_unavailable_error", "gateway_overloaded"),
        ),
        (
            ProviderTimeoutError("slow"),
            504,
            None,
            expected("slow", "timeout_error", "provider_timeout"),
        ),
        (
            DeadlineExceededError("late"),
            504,
            None,
            expected("late", "timeout_error", "provider_timeout"),
        ),
        (
            RuntimeError(SENTINEL),
            500,
            None,
            expected("Internal server error", "server_error", "internal_server_error"),
        ),
    ],
    ids=lambda value: type(value).__name__ if isinstance(value, Exception) else "",
)
@pytest.mark.parametrize("stream", [False, True])
def test_errors_of_a_completion(
    start_gateway: GatewayFactory,
    error: Exception,
    status: int,
    retry_after: str | None,
    error_body: dict[str, Any],
    stream: bool,
) -> None:
    client = start_failing(start_gateway, Failing(error))

    response = ask(client, "failing", stream=stream)

    assert response.status_code == status
    assert response.headers.get("Retry-After") == retry_after
    assert error_of(response) == error_body


def test_unknown_route(start_gateway: GatewayFactory) -> None:
    response = start_gateway().get("/v1/unknown")

    assert response.status_code == 404
    assert error_of(response) == expected("Not Found", "not_found_error", "not_found")


def test_unsupported_method(start_gateway: GatewayFactory) -> None:
    response = start_gateway().get(CHAT_URL)

    assert (response.status_code, response.headers["Allow"]) == (405, "POST")
    assert error_of(response) == expected(
        "Method Not Allowed", "invalid_request_error", "method_not_allowed"
    )


def test_body_that_cannot_be_decoded(start_gateway: GatewayFactory) -> None:
    response = start_gateway().post(
        CHAT_URL, content=b'{"model": "\xff"}', headers={"Content-Type": "application/json"}
    )

    assert response.status_code == 400
    assert error_of(response) == expected(
        "There was an error parsing the body", "invalid_request_error", "bad_request"
    )


@pytest.mark.parametrize(
    ("body", "param", "message"),
    [
        ({"messages": [{"role": "user"}]}, "messages.0", "content must not be empty"),
        ({"messages": [{"role": "user", "content": [SENTINEL]}]}, "messages.0.content", None),
        ({"messages": [{"role": SENTINEL, "content": "Hi"}]}, "messages.0.role", None),
        ({"messages": SENTINEL}, "messages", "Input should be a valid list"),
        ({"messages": {SENTINEL: SENTINEL}}, "messages", "Input should be a valid list"),
        ({"messages": MESSAGES, "temperature": SENTINEL}, "temperature", None),
        ({"messages": MESSAGES, "stream": SENTINEL}, "stream", None),
        ({"messages": MESSAGES, "tools": [SENTINEL]}, "tools.0", None),
        ({"messages": MESSAGES, "tool_choice": [SENTINEL]}, "tool_choice.str", None),
        ({"model": SENTINEL}, "messages", "Field required"),
        (SENTINEL, None, None),
        (None, None, "Field required"),
    ],
)
def test_validation_errors_never_repeat_the_input(
    start_gateway: GatewayFactory,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
    body: Any,
    param: str | None,
    message: str | None,
) -> None:
    response = start_gateway().post(CHAT_URL, json=body)

    assert response.status_code == 422
    error = error_of(response)
    assert error == expected(error["message"], "invalid_request_error", "validation_error", param)
    assert error["message"].startswith(f"{param or 'request body'}: ")
    if message:
        assert error["message"].endswith(f": {message}")
    output = capsys.readouterr()
    for text in (response.text, output.out, output.err, caplog.text):
        assert SENTINEL not in text


def test_invalid_json(start_gateway: GatewayFactory, capsys: pytest.CaptureFixture[str]) -> None:
    response = start_gateway().post(
        CHAT_URL,
        content=f'{{"messages": "{SENTINEL}" oops',
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 422
    assert error_of(response) == expected(
        "request body: JSON decode error", "invalid_request_error", "validation_error"
    )
    assert SENTINEL not in capsys.readouterr().out


def test_invalid_query_parameter(start_gateway: GatewayFactory) -> None:
    response = start_gateway().get(f"/v1/providers/health?probe={SENTINEL}")

    assert response.status_code == 422
    assert error_of(response)["param"] == "probe"
    assert SENTINEL not in response.text


@pytest.mark.parametrize(
    ("outcome", "status", "retry_after"),
    [
        (httpx.Response(429, headers={"Retry-After": "50"}), 502, "50"),
        (UNAVAILABLE, 502, None),
        (httpx.PoolTimeout("full"), 503, "1"),
    ],
    ids=["rate-limited", "unavailable", "pool-exhausted"],
)
def test_client_is_told_when_to_try_again(
    start_gateway: GatewayFactory,
    upstreams: Upstreams,
    outcome: Outcome,
    status: int,
    retry_after: str | None,
) -> None:
    upstreams.outcomes["openai"] = [outcome]
    client = start_gateway()

    first = ask(client, "openai")

    assert (first.status_code, first.headers.get("Retry-After")) == (status, retry_after)
    if retry_after == "50":
        # From now on, the circuit answers for the provider.
        second = ask(client, "openai")
        assert (second.status_code, second.headers["Retry-After"]) == (503, "50")


def test_credentials_in_messages_are_masked(start_gateway: GatewayFactory) -> None:
    client = start_gateway()

    unknown = ask(client, "sk-proj-1234567890")

    assert error_of(unknown)["message"] == "Provider '[REDACTED]' is not registered"


def test_unexpected_error_is_logged_without_its_message(
    start_gateway: GatewayFactory, capsys: pytest.CaptureFixture[str]
) -> None:
    client = start_failing(start_gateway, Failing(RuntimeError(SENTINEL)))

    response = ask(client, "failing")

    assert response.status_code == 500
    assert not any(leak in response.text for leak in (SENTINEL, "RuntimeError", "Traceback", ".py"))
    output = capsys.readouterr()
    assert SENTINEL not in output.out + output.err
    (entry,) = [e for e in map(json.loads, output.out.splitlines()) if e["level"] == "ERROR"]
    assert entry["event"] == "unhandled_exception"
    assert entry["exception"][0] == "RuntimeError"
    assert any("in complete" in line for line in entry["exception"])


@pytest.mark.parametrize(
    ("error", "error_body", "is_bug"),
    [
        (
            ProviderTimeoutError("slow"),
            expected("slow", "timeout_error", "provider_timeout"),
            False,
        ),
        (
            RuntimeError(SENTINEL),
            expected("Internal server error", "server_error", "internal_server_error"),
            True,
        ),
    ],
)
def test_error_during_a_stream(
    start_gateway: GatewayFactory,
    caplog: pytest.LogCaptureFixture,
    error: Exception,
    error_body: dict[str, Any],
    is_bug: bool,
) -> None:
    client = start_failing(start_gateway, Failing(error, after_first_chunk=True))

    response = ask(client, "failing", stream=True)

    assert response.status_code == 200
    *_, last, rest = response.text.split("\n\n")
    assert rest == ""
    detail = json.loads(last.removeprefix("data: "))["error"]
    assert detail.pop("request_id") == response.headers.get("X-Request-ID")
    assert detail == error_body
    assert [r.message for r in caplog.records if r.levelno == logging.ERROR] == (
        ["unhandled_exception"] if is_bug else []
    )


def test_schema_describes_the_error_format(start_gateway: GatewayFactory) -> None:
    schema = start_gateway().get("/openapi.json").json()

    assert "HTTPValidationError" not in schema["components"]["schemas"]
    for path, method in ((CHAT_URL, "post"), ("/v1/providers", "get")):
        responses = schema["paths"][path][method]["responses"]
        assert set(responses) == {"200", "default"}
        content = responses["default"]["content"]["application/json"]
        assert content["schema"]["$ref"].endswith("/ErrorResponse")
