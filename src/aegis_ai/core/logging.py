import json
import logging
import math
import re
import sys
import traceback
from collections.abc import Mapping
from contextvars import ContextVar, Token
from datetime import UTC, datetime
from typing import Any, Literal, TextIO
from uuid import uuid4

REDACTED = "[REDACTED]"
MAX_TEXT_LENGTH = 500
MAX_EXCEPTION_CHAIN = 5

request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)

_VALID_REQUEST_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")

# Compared in lower case and with underscores, so that header names match as well.
_SENSITIVE_FIELDS = frozenset(
    {
        "authorization",
        "api_key",
        "openai_api_key",
        "gemini_api_key",
        "x_api_key",
        "x_goog_api_key",
        "prompt",
        "messages",
        "content",
    }
)
_CREDENTIAL = re.compile(
    r"(?<![a-z0-9])(?:(?P<scheme>bearer\s+)\S+|sk-[\w-]+)|AIza[\w-]+", re.IGNORECASE
)
_PLAIN_VALUE = re.compile(r"[!#-<>-~]+")

# Everything else on a record was passed as extra. uvicorn adds a colored copy of its messages.
_STANDARD_ATTRIBUTES = frozenset(vars(logging.makeLogRecord({}))) | {
    "message",
    "asctime",
    "color_message",
}


def get_request_id() -> str | None:
    """Return the ID of the request that is being served, if there is one."""
    return request_id_var.get()


def set_request_id(request_id: str) -> Token[str | None]:
    """Bind the ID to the current context and return the token that undoes it."""
    return request_id_var.set(request_id)


def reset_request_id(token: Token[str | None]) -> None:
    request_id_var.reset(token)


def resolve_request_id(candidate: str | None) -> str:
    """Return the ID sent by the client if it is safe to log and send back, or else a new one."""
    if candidate is not None and _VALID_REQUEST_ID.fullmatch(candidate):
        return candidate
    return f"req_{uuid4().hex[:24]}"


def redact(text: str) -> str:
    """Mask everything in the text that looks like a credential."""
    return _CREDENTIAL.sub(lambda match: (match["scheme"] or "") + REDACTED, text)


def _clean(value: Any) -> Any:
    """Return a copy of a logged value without secrets that can be encoded as JSON."""
    if value is None or isinstance(value, bool | int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, str):
        text = redact(value)
        return text if len(text) <= MAX_TEXT_LENGTH else f"{text[:MAX_TEXT_LENGTH]}..."
    if isinstance(value, Mapping):
        return {
            redact(str(name)): _clean(item)
            for name, item in value.items()
            if str(name).lower().replace("-", "_") not in _SENSITIVE_FIELDS
        }
    if isinstance(value, list | tuple | set | frozenset):
        return [_clean(item) for item in value]
    # The text of any other object, such as a request, could contain a prompt.
    return f"<{type(value).__name__}>"


def _describe_exception(error: BaseException | None) -> list[str]:
    """Return the types of an exception and its causes with the lines that raised them.

    The messages are left out, because they can quote the input that caused the error.
    """
    lines: list[str] = []
    for _ in range(MAX_EXCEPTION_CHAIN):
        if error is None:
            break
        lines.append(type(error).__qualname__)
        lines += [
            f"{frame.f_code.co_filename}:{line} in {frame.f_code.co_name}"
            for frame, line in traceback.walk_tb(error.__traceback__)
        ]
        error = error.__cause__ or (None if error.__suppress_context__ else error.__context__)
    return lines


def _collect_fields(record: logging.LogRecord) -> dict[str, Any]:
    created = datetime.fromtimestamp(record.created, UTC)
    fields: dict[str, Any] = {
        "timestamp": created.isoformat(timespec="milliseconds").replace("+00:00", "Z"),
        "level": record.levelname,
        "logger": record.name,
        "event": _clean(record.getMessage()),
    }
    if request_id := get_request_id():
        fields["request_id"] = _clean(request_id)
    extra = {k: v for k, v in vars(record).items() if k not in _STANDARD_ATTRIBUTES}
    for name, value in _clean(extra).items():
        fields.setdefault(name, value)
    if record.exc_info and record.exc_info[1]:
        fields["exception"] = _describe_exception(record.exc_info[1])
    return fields


class JSONLogFormatter(logging.Formatter):
    """Write each record as one line of JSON, with its extra fields and the request ID.

    Characters outside ASCII are escaped. The result is valid UTF-8 whatever encoding the output
    uses, and no text can break the line.
    """

    def format(self, record: logging.LogRecord) -> str:
        return json.dumps(_collect_fields(record))


class TextLogFormatter(logging.Formatter):
    """Write each record as one readable line with key=value pairs."""

    def format(self, record: logging.LogRecord) -> str:
        fields = _collect_fields(record)
        timestamp, level, name, event = (
            fields.pop(key) for key in ("timestamp", "level", "logger", "event")
        )
        if not (event.isascii() and event.isprintable()):
            event = json.dumps(event)
        pairs = "".join(f" {key}={_encode_value(value)}" for key, value in fields.items())
        return f"{timestamp} {level:<8} {name} {event}{pairs}"


def _encode_value(value: Any) -> str:
    if isinstance(value, str) and _PLAIN_VALUE.fullmatch(value):
        return value
    return json.dumps(value)


class _StdoutHandler(logging.StreamHandler):
    """Write to the current sys.stdout, which may be replaced while the process runs."""

    def __init__(self) -> None:
        super().__init__(sys.stdout)

    @property
    def stream(self) -> TextIO:
        return sys.stdout

    @stream.setter
    def stream(self, _: TextIO) -> None:
        pass


def configure_logging(level: str, fmt: Literal["json", "text"]) -> None:
    """Send the logs of the whole process to stdout in one format.

    This can be called repeatedly. Handlers that others have added to the root logger are kept.
    """
    root = logging.getLogger()
    handler = next((h for h in root.handlers if isinstance(h, _StdoutHandler)), None)
    if handler is None:
        handler = _StdoutHandler()
        root.addHandler(handler)
    handler.setFormatter(JSONLogFormatter() if fmt == "json" else TextLogFormatter())
    handler.setLevel(level)
    root.setLevel(level)

    # The server sets up its own handlers before it loads the application.
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        server_logger = logging.getLogger(name)
        server_logger.handlers.clear()
        # The gateway logs every request itself, and without the query string.
        server_logger.propagate = name != "uvicorn.access"
    # The HTTP client logs the URLs of provider calls and, when debugging, their headers.
    for name in ("httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.WARNING)
