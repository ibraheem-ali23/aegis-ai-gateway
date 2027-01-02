import json
from typing import Any

import httpx
import pytest
from conftest import (
    GEMINI_OK,
    OPENAI_OK,
    STALL,
    STREAMS,
    UNAVAILABLE,
    Connection,
    FakeBody,
    GatewayFactory,
    LogReader,
    Outcome,
    Upstreams,
)
from fastapi.testclient import TestClient

from aegis_ai.core.config import Settings

CHAT_URL = "/v1/chat/completions"
HEADER = "X-Aegis-Complexity"
COMPLETED = "http_request_completed"
FIELDS = {
    "complexity",
    "complexity_score",
    "complexity_language",
    "complexity_signals",
    "estimated_input_tokens",
}

SIMPLE = "أهلاً"
MEDIUM = "Write a professional follow-up email to a client"
COMPLEX = "صمم بنية معمارية لنظام دفع إلكتروني وقارن بين Kafka و RabbitMQ"
PROMPTS = [
    (
        SIMPLE,
        {
            "complexity": "simple",
            "complexity_score": 0.0,
            "complexity_language": "ar",
            "complexity_signals": ["simple_greeting"],
            "estimated_input_tokens": 10,
        },
    ),
    (
        MEDIUM,
        {
            "complexity": "medium",
            "complexity_score": 0.35,
            "complexity_language": "en",
            "complexity_signals": ["moderate_intent_en"],
            "estimated_input_tokens": 20,
        },
    ),
    (
        COMPLEX,
        {
            "complexity": "complex",
            "complexity_score": 0.7,
            "complexity_language": "mixed",
            "complexity_signals": ["architectural_intent_ar", "comparative_intent_ar"],
            "estimated_input_tokens": 35,
        },
    ),
]


def ask(client: TestClient, prompt: str, provider: str | None = None, **body: Any) -> Any:
    headers = {"X-Aegis-Provider": provider} if provider else {}
    messages = [{"role": "user", "content": prompt}]
    return client.post(CHAT_URL, json={"messages": messages, **body}, headers=headers)


def complexity_of(entry: dict[str, Any]) -> dict[str, Any]:
    return {name: value for name, value in entry.items() if name in FIELDS}


def set_outcomes(upstreams: Upstreams, stream: bool) -> None:
    for vendor, reply in (("openai", OPENAI_OK), ("gemini", GEMINI_OK)):
        upstreams.outcomes[vendor] = [FakeBody(*STREAMS[vendor]) if stream else reply]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(("prompt", "expected"), PROMPTS)
def test_complexity_is_sent_and_logged(
    start_gateway: GatewayFactory,
    upstreams: Upstreams,
    read_logs: LogReader,
    prompt: str,
    expected: dict[str, Any],
    stream: bool,
) -> None:
    set_outcomes(upstreams, stream)

    response = ask(start_gateway(), prompt, stream=stream)

    assert response.status_code == 200
    assert response.headers["Content-Type"].startswith(
        "text/event-stream" if stream else "application/json"
    )
    assert response.headers.get_list(HEADER) == [expected["complexity"]]
    assert response.headers["X-Aegis-Provider"] == "openai"
    (entry,) = read_logs()
    assert entry["event"] == COMPLETED
    assert complexity_of(entry) == expected


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("fields", [{}, {"model": "auto"}, {"model": "flagship"}])
def test_complexity_does_not_change_the_routing(
    start_gateway: GatewayFactory, upstreams: Upstreams, fields: dict[str, Any], stream: bool
) -> None:
    """Every request has to reach the same provider with the same payload, with or without it."""
    set_outcomes(upstreams, stream)
    sent: dict[bool, list[Any]] = {}

    for enabled in (True, False):
        client = start_gateway(complexity_classifier_enabled=enabled)
        upstreams.requests.clear()
        for prompt, _ in PROMPTS:
            for provider in (None, "gemini"):
                ask(client, prompt, provider, stream=stream, **fields)
        sent[enabled] = [
            (vendor, str(request.url), json.loads(request.content))
            for vendor, request in upstreams.requests
        ]

    assert sent[True] == sent[False]
    assert [vendor for vendor, *_ in sent[True]] == ["openai", "gemini"] * 3
    assert len({payload["model"] for vendor, _, payload in sent[True] if vendor == "openai"}) == 1


def test_complexity_does_not_change_the_fallback(
    start_gateway: GatewayFactory, upstreams: Upstreams
) -> None:
    upstreams.outcomes["openai"] = [UNAVAILABLE]
    client = start_gateway(retry_max_attempts=1)

    responses = [ask(client, prompt) for prompt, _ in PROMPTS]

    assert upstreams.calls == ["openai", "gemini"] * 3
    assert [response.headers["X-Aegis-Fallback-Used"] for response in responses] == ["true"] * 3
    assert [response.headers[HEADER] for response in responses] == ["simple", "medium", "complex"]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("provider", "outcome", "status"),
    [
        ("openai", UNAVAILABLE, 502),
        ("openai", httpx.Response(401), 502),
        ("openai", httpx.PoolTimeout("full"), 503),
        ("openai", httpx.ReadTimeout("slow"), 504),
        ("unknown", OPENAI_OK, 404),
    ],
)
def test_failed_requests_are_logged_with_their_complexity(
    start_gateway: GatewayFactory,
    upstreams: Upstreams,
    read_logs: LogReader,
    provider: str,
    outcome: Outcome,
    status: int,
    stream: bool,
) -> None:
    prompt, expected = PROMPTS[2]
    upstreams.outcomes["openai"] = [outcome]

    response = ask(start_gateway(retry_max_attempts=1), prompt, provider, stream=stream)

    assert response.status_code == status
    assert HEADER not in response.headers
    completed = read_logs()[-1]
    assert (completed["event"], completed["status_code"]) == (COMPLETED, status)
    assert complexity_of(completed) == expected


def test_open_circuit_is_logged_with_the_complexity(
    start_gateway: GatewayFactory, read_logs: LogReader
) -> None:
    client = start_gateway(circuit_breaker_failure_threshold=1)
    client.app.state.circuit_breakers.get("openai").try_acquire().record_failure()

    assert ask(client, MEDIUM, "openai").status_code == 503

    assert read_logs()[-1]["complexity"] == "medium"


def test_unfinished_streams_are_logged_with_their_complexity(
    start_gateway: GatewayFactory, upstreams: Upstreams, read_logs: LogReader
) -> None:
    client = start_gateway()
    upstreams.outcomes["openai"] = [FakeBody(*STREAMS["openai"][:2], httpx.ReadError("broken"))]
    ask(client, MEDIUM, stream=True)
    upstreams.outcomes["openai"] = [FakeBody(*STREAMS["openai"][:2], STALL)]
    client.portal.call(Connection(client.app, breaks="while sending an event").run)

    broken, disconnected = read_logs()

    assert (broken["stream_outcome"], broken["complexity"]) == ("error", "medium")
    assert disconnected["stream_outcome"] == "client_disconnected"
    assert disconnected["complexity"] == "simple"


@pytest.mark.parametrize("stream", [False, True])
def test_classifier_can_be_turned_off(
    start_gateway: GatewayFactory, upstreams: Upstreams, read_logs: LogReader, stream: bool
) -> None:
    set_outcomes(upstreams, stream)
    client = start_gateway(complexity_classifier_enabled=False)
    # Any use of the classifier would be an error.
    client.app.state.complexity_classifier = None

    response = ask(client, COMPLEX, stream=stream)

    assert response.status_code == 200
    assert HEADER not in response.headers
    assert response.headers["X-Aegis-Provider"] == "openai"
    (entry,) = read_logs()
    assert not FIELDS & set(entry)


def test_configured_scores_are_used(start_gateway: GatewayFactory) -> None:
    client = start_gateway(complexity_simple_max_score=0.4, complexity_medium_max_score=0.9)

    levels = [ask(client, prompt).headers[HEADER] for prompt, _ in PROMPTS]

    assert levels == ["simple", "simple", "medium"]


@pytest.mark.parametrize("log_format", ["json", "text"])
def test_prompts_are_not_logged(
    start_gateway: GatewayFactory, capsys: pytest.CaptureFixture[str], log_format: str
) -> None:
    client = start_gateway(log_format=log_format, log_level="DEBUG")

    ask(client, f"{COMPLEX} TOP_SECRET_SENTINEL_XYZ")
    ask(client, "Debug TOP_SECRET_SENTINEL_XYZ", "gemini")

    output = capsys.readouterr()
    assert output.out.count(COMPLETED) == 2
    assert "architectural_intent_ar" in output.out
    for text in ("SENTINEL", "RabbitMQ", "صمم", "\\u0635\\u0645\\u0645"):
        assert text not in output.out + output.err


def test_invalid_requests_are_not_classified(
    start_gateway: GatewayFactory, read_logs: LogReader
) -> None:
    response = start_gateway().post(CHAT_URL, json={"messages": []})

    assert response.status_code == 422
    assert HEADER not in response.headers
    (entry,) = read_logs()
    assert not FIELDS & set(entry)


def test_enabled_by_default() -> None:
    assert Settings().complexity_classifier_enabled is True
