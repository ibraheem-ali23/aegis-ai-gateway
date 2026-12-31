import json
import logging
import re
import sys
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from aegis_ai.core.logging import (
    MAX_TEXT_LENGTH,
    REDACTED,
    JSONLogFormatter,
    TextLogFormatter,
    configure_logging,
    get_request_id,
    redact,
    request_id_var,
    reset_request_id,
    resolve_request_id,
    set_request_id,
)
from aegis_ai.main import create_app
from aegis_ai.schemas import ChatCompletionRequest

GENERATED_ID = re.compile(r"req_[0-9a-f]{24}")
SERVER_LOGGERS = ("uvicorn", "uvicorn.error", "uvicorn.access")
SECRETS = [
    "sk-proj-abc_DEF-123",
    "AIzaSyA-1234_567",
    "Bearer eyJhbGciOi.payload.signature",
    "bearer 0123456789",
]


@pytest.fixture(autouse=True)
def restore_logging() -> Iterator[None]:
    yield
    configure_logging("INFO", "json")


def new_record(event: str = "something_happened", **extra: Any) -> logging.LogRecord:
    record = logging.LogRecord("aegis_ai.test", logging.WARNING, __file__, 1, event, None, None)
    record.__dict__.update(extra)
    return record


def format_json(event: str = "something_happened", **extra: Any) -> dict[str, Any]:
    line = JSONLogFormatter().format(new_record(event, **extra))
    assert len(line.splitlines()) == 1
    return json.loads(line)


def format_text(event: str = "something_happened", **extra: Any) -> str:
    line = TextLogFormatter().format(new_record(event, **extra))
    assert len(line.splitlines()) == 1
    return line


@pytest.fixture
def request_id() -> Iterator[str]:
    token = set_request_id("my-trace_1.2")
    yield "my-trace_1.2"
    reset_request_id(token)


def test_json_line(request_id: str) -> None:
    entry = format_json(provider="openai", status_code=200, duration_ms=12.5, fallback_used=False)

    timestamp = entry.pop("timestamp")
    assert timestamp.endswith("Z")
    assert datetime.now(UTC) - datetime.fromisoformat(timestamp) < timedelta(minutes=1)
    assert entry == {
        "level": "WARNING",
        "logger": "aegis_ai.test",
        "event": "something_happened",
        "request_id": request_id,
        "provider": "openai",
        "status_code": 200,
        "duration_ms": 12.5,
        "fallback_used": False,
    }


def test_text_line(request_id: str) -> None:
    line = format_text(provider="openai", status_code=200, reason="two words", error_code=None)

    timestamp, rest = line.split(" ", 1)
    assert timestamp.endswith("Z")
    assert rest == (
        "WARNING  aegis_ai.test something_happened request_id=my-trace_1.2 provider=openai "
        'status_code=200 reason="two words" error_code=null'
    )


def test_lines_without_a_request_have_no_request_id() -> None:
    assert "request_id" not in format_json()
    assert "request_id" not in format_text()


def test_message_arguments_are_filled_in() -> None:
    record = logging.LogRecord("uvicorn", logging.INFO, __file__, 1, "Port %d", (8000,), None)

    assert json.loads(JSONLogFormatter().format(record))["event"] == "Port 8000"


def test_extra_fields_cannot_replace_the_standard_ones(request_id: str) -> None:
    entry = format_json(timestamp="x", level="x", logger="x", request_id="x")

    assert "x" not in entry.values()


@pytest.mark.parametrize(
    "text",
    ["first\nsecond", "\r\n", "\x1b[31m", "\x85", "\u2028", "مرحبا", "\ud800", '"quoted"', "a=b"],
)
def test_text_cannot_break_the_line_or_the_encoding(text: str) -> None:
    entry = format_json(text, model=text)

    assert (entry["event"], entry["model"]) == (text, text)
    for line in (format_text(text, model=text), JSONLogFormatter().format(new_record(text))):
        assert line.isascii()
        assert line.isprintable()
    assert format_text(model=text).endswith(f" model={json.dumps(text)}")


def test_values_that_json_does_not_know() -> None:
    request = ChatCompletionRequest(messages=[{"role": "user", "content": "private prompt"}])

    entry = format_json(
        ratio=float("nan"), limit=float("inf"), names=("a", "b"), nested={1: [request]}
    )

    assert entry["ratio"] == "nan"
    assert entry["limit"] == "inf"
    assert entry["names"] == ["a", "b"]
    # The text of an unknown object could contain a prompt.
    assert entry["nested"] == {"1": ["<ChatCompletionRequest>"]}


def test_long_text_is_cut_off() -> None:
    assert format_json(path="a" * 10_000)["path"] == "a" * MAX_TEXT_LENGTH + "..."


@pytest.mark.parametrize("secret", SECRETS)
def test_credentials_are_masked_everywhere(secret: str) -> None:
    token = set_request_id(secret)
    try:
        extra = {
            "reason": f"rejected key_{secret}, sorry",
            "nested": {"items": [secret], f"for {secret}": 1},
        }
        lines = [
            JSONLogFormatter().format(new_record(f"Failed with {secret}", **extra)),
            format_text(f"Failed with {secret}", **extra),
        ]
    finally:
        reset_request_id(token)

    for line in lines:
        assert secret.split()[-1] not in line
        assert line.count(REDACTED) == 5
        assert "Failed with" in line


@pytest.mark.parametrize("text", ["task-1", "disk-usage", "risk-free", "gpt-4o-mini", "AI", "sk"])
def test_ordinary_words_are_not_masked(text: str) -> None:
    assert redact(text) == text


@pytest.mark.parametrize(
    "name",
    [
        "authorization",
        "Authorization",
        "api_key",
        "openai_api_key",
        "gemini_api_key",
        "x-goog-api-key",
        "prompt",
        "messages",
        "content",
    ],
)
def test_sensitive_fields_are_dropped(name: str) -> None:
    extra = {name: "private", "nested": [{name: "private", "kept": 1}], "prompt_tokens": 7}

    entry = format_json(**extra)

    assert name not in entry
    assert entry["nested"] == [{"kept": 1}]
    assert entry["prompt_tokens"] == 7
    assert "private" not in format_text(**extra)


def test_exceptions_are_logged_without_their_messages() -> None:
    def fail() -> None:
        try:
            int("private prompt")
        except ValueError as error:
            raise RuntimeError("private detail") from error

    try:
        fail()
    except RuntimeError:
        record = new_record()
        record.exc_info = sys.exc_info()

    for formatter in (JSONLogFormatter(), TextLogFormatter()):
        line = formatter.format(record)
        assert "private" not in line
        assert len(line.splitlines()) == 1
    exception = json.loads(JSONLogFormatter().format(record))["exception"]
    assert exception[0] == "RuntimeError"
    assert "test_logging.py" in exception[1]
    assert exception[2].endswith(" in fail")
    assert exception[3] == "ValueError"


def test_hidden_causes_and_endless_chains() -> None:
    hidden, endless = RuntimeError(), RuntimeError()
    hidden.__context__, hidden.__suppress_context__ = ValueError(), True
    endless.__cause__ = endless

    for error, count in ((hidden, 1), (endless, 5)):
        record = new_record()
        record.exc_info = (type(error), error, None)
        assert (
            json.loads(JSONLogFormatter().format(record))["exception"] == ["RuntimeError"] * count
        )


@pytest.mark.parametrize("candidate", ["my-trace_1.2", "a", "a" * 64, "REQ.0"])
def test_valid_request_id_is_kept(candidate: str) -> None:
    assert resolve_request_id(candidate) == candidate


@pytest.mark.parametrize(
    "candidate",
    [
        None,
        "",
        "a" * 65,
        "bad\nid",
        "bad\r\nSet-Cookie: x=1",
        "id\n",
        "bad space",
        "ünïcode",
        "a/b",
    ],
)
def test_unsafe_request_id_is_replaced(candidate: str | None) -> None:
    generated = resolve_request_id(candidate)

    assert GENERATED_ID.fullmatch(generated)
    assert generated != resolve_request_id(candidate)


def test_request_id_is_bound_to_the_context() -> None:
    assert get_request_id() is None

    outer = set_request_id("outer")
    inner = set_request_id("inner")
    assert (get_request_id(), request_id_var.get()) == ("inner", "inner")
    reset_request_id(inner)
    assert get_request_id() == "outer"
    reset_request_id(outer)

    assert get_request_id() is None


def test_repeated_setup_writes_each_line_once(capsys: pytest.CaptureFixture[str]) -> None:
    before = len(logging.getLogger().handlers)
    for _ in range(3):
        create_app()

    logging.getLogger("aegis_ai.test").info("hello", extra={"provider": "openai"})

    assert len(logging.getLogger().handlers) == before
    output = capsys.readouterr()
    assert output.err == ""
    (line,) = output.out.splitlines()
    assert json.loads(line)["provider"] == "openai"


def test_setup_changes_level_and_format(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("WARNING", "text")

    for name in ("aegis_ai.test", "uvicorn.error"):
        logging.getLogger(name).info("too detailed")
        logging.getLogger(name).warning("important")

    lines = capsys.readouterr().out.splitlines()
    assert [line.split(" ", 1)[1] for line in lines] == [
        "WARNING  aegis_ai.test important",
        "WARNING  uvicorn.error important",
    ]


def test_setup_takes_over_the_loggers_of_the_server(capsys: pytest.CaptureFixture[str]) -> None:
    for name in SERVER_LOGGERS:
        logging.getLogger(name).addHandler(logging.StreamHandler(sys.stdout))
        logging.getLogger(name).propagate = False

    configure_logging("INFO", "json")

    # The server only writes its access log if this logger has handlers.
    assert logging.getLogger("uvicorn.access").hasHandlers() is False
    message = "Started server process [%d]"
    logging.getLogger("uvicorn.error").warning(message, 7, extra={"color_message": "\x1b[36m7"})

    (line,) = capsys.readouterr().out.splitlines()
    entry = json.loads(line)
    assert entry.pop("timestamp")
    assert entry == {
        "level": "WARNING",
        "logger": "uvicorn.error",
        "event": "Started server process [7]",
    }


def test_provider_calls_are_not_logged_by_the_http_client(
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging("DEBUG", "json")

    logging.getLogger("httpx").info("HTTP Request: POST https://user:password@openai.test")
    logging.getLogger("httpcore.http11").debug("response headers")

    assert capsys.readouterr().out == ""


def test_other_handlers_still_receive_the_records(caplog: pytest.LogCaptureFixture) -> None:
    configure_logging("INFO", "json")

    logging.getLogger("aegis_ai.test").info("hello", extra={"provider": "openai"})

    (record,) = caplog.records
    assert (record.message, record.provider) == ("hello", "openai")
