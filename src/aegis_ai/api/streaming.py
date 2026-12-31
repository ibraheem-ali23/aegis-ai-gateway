from collections.abc import AsyncIterator, Mapping
from typing import Any

from fastapi.responses import StreamingResponse
from starlette.requests import ClientDisconnect
from starlette.types import Receive, Scope, Send

from aegis_ai.api.errors import (
    ErrorResponse,
    describe_error,
    error_context,
    log_unexpected_error,
)
from aegis_ai.providers import ProviderError
from aegis_ai.resilience import CommittedStream

STREAM_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    # Tells nginx to pass on each event at once instead of buffering the response.
    "X-Accel-Buffering": "no",
}


class ChatStreamResponse(StreamingResponse):
    """Sends the chunks of a reply as server-sent events in the OpenAI format.

    What is only known at the end of the stream, such as its outcome, is added to the log context.
    """

    media_type = "text/event-stream"

    def __init__(
        self, stream: CommittedStream, headers: Mapping[str, str], log_context: dict[str, Any]
    ) -> None:
        super().__init__(_encode_events(stream, log_context), headers={**STREAM_HEADERS, **headers})
        self._stream = stream
        self._log_context = log_context

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        # This stays true unless the end of the stream is reached.
        self._log_context["stream_outcome"] = "client_disconnected"
        try:
            await super().__call__(scope, receive, send)
        except ClientDisconnect:
            # Servers that support ASGI 2.4 report a lost connection as an error.
            pass
        finally:
            # A client that disconnects while an event is being sent, or before the first one,
            # leaves the stream open.
            await self._stream.aclose()


async def _encode_events(
    stream: CommittedStream, log_context: dict[str, Any]
) -> AsyncIterator[str]:
    try:
        async for chunk in stream:
            log_context["model"] = chunk.model
            if chunk.usage is not None:
                log_context.update(chunk.usage.model_dump())
            yield _event(chunk.model_dump_json(exclude_none=True))
    except Exception as error:
        # The status code has been sent already. Without the end marker, clients can tell that the
        # reply is not complete.
        if not isinstance(error, ProviderError):
            log_unexpected_error(error)
        _, detail = describe_error(error)
        log_context.update(error_context(detail), stream_outcome="error")
        yield _event(ErrorResponse(error=detail).model_dump_json())
    else:
        yield _event("[DONE]")
        log_context["stream_outcome"] = "completed"


def _event(data: str) -> str:
    return f"data: {data}\n\n"
