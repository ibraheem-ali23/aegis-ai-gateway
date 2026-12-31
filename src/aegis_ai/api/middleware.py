import logging
import time
from typing import Any

from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from aegis_ai.core.logging import reset_request_id, resolve_request_id, set_request_id

REQUEST_ID_HEADER = "X-Request-ID"

logger = logging.getLogger(__name__)


def elapsed_ms(started_at: float) -> float:
    """Return the milliseconds since a time.monotonic() reading."""
    return round((time.monotonic() - started_at) * 1000, 2)


class RequestContextMiddleware:
    """Give every request an ID and log it once its response has ended.

    Handlers add what they know to request.state.log_context, which becomes part of the log entry.
    This is a plain ASGI application, because it must not buffer streams or hide from them that the
    client has disconnected.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        started_at = time.monotonic()
        request_id = resolve_request_id(Headers(scope=scope).get(REQUEST_ID_HEADER))
        log_context: dict[str, Any] = {}
        scope.setdefault("state", {}).update(
            request_id=request_id, started_at=started_at, log_context=log_context
        )
        status_code: int | None = None
        finished = False

        async def send_with_request_id(message: Message) -> None:
            nonlocal status_code, finished
            if message["type"] == "http.response.start":
                status_code = message["status"]
                message.setdefault("headers", [])
                MutableHeaders(scope=message)[REQUEST_ID_HEADER] = request_id
            await send(message)
            if message["type"] == "http.response.body":
                finished = not message.get("more_body", False)

        token = set_request_id(request_id)
        try:
            await self.app(scope, receive, send_with_request_id)
        except Exception:
            # An error that has been answered was also logged by its handler. The server only has to
            # know about the others, because it must cut off the connection.
            if not finished:
                raise
        finally:
            try:
                logger.info(
                    "http_request_completed",
                    extra={
                        "method": scope["method"],
                        "path": scope["path"],
                        "status_code": status_code,
                        "duration_ms": elapsed_ms(started_at),
                        **log_context,
                    },
                )
            finally:
                reset_request_id(token)
