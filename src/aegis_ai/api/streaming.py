from collections.abc import AsyncIterator, Callable, Mapping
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
from aegis_ai.api.telemetry import completion_context
from aegis_ai.pricing import CostBreakdown
from aegis_ai.providers import ProviderError
from aegis_ai.resilience import CommittedStream
from aegis_ai.schemas import Usage

STREAM_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    # Tells nginx to pass on each event at once instead of buffering the response.
    "X-Accel-Buffering": "no",
}


class ChatStreamResponse(StreamingResponse):
    """Sends the chunks of a reply as server-sent events in the OpenAI format.

    What is only known at the end of the stream, such as its outcome and cost, is added to the log
    context.
    The token counts are always logged, but only sent with include_usage.
    """

    media_type = "text/event-stream"

    def __init__(
        self,
        stream: CommittedStream,
        headers: Mapping[str, str],
        log_context: dict[str, Any],
        *,
        include_usage: bool,
        calculate_cost: Callable[[str, Usage | None], CostBreakdown | None],
    ) -> None:
        super().__init__(self._encode_events(), headers={**STREAM_HEADERS, **headers})
        self._stream = stream
        self._log_context = log_context
        self._include_usage = include_usage
        self._calculate_cost = calculate_cost
        self._usage: Usage | None = None

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        # This stays true unless the end of the stream is reached.
        self._log_context["stream_outcome"] = "client_disconnected"
        try:
            await super().__call__(scope, receive, send)
        except ClientDisconnect:
            # Servers that support ASGI 2.4 report a lost connection as an error.
            pass
        finally:
            cost = self._calculate_cost(self._log_context["model"], self._usage)
            self._log_context.update(completion_context(self._usage, cost))
            # A client that disconnects while an event is being sent, or before the first one,
            # leaves the stream open.
            await self._stream.aclose()

    async def _encode_events(self) -> AsyncIterator[str]:
        try:
            async for chunk in self._stream:
                self._log_context["model"] = chunk.model
                if chunk.usage is not None:
                    # Some servers send a running total with every chunk, so the last one counts.
                    self._usage = chunk.usage
                    if not self._include_usage:
                        if not chunk.choices:
                            continue
                        chunk = chunk.model_copy(update={"usage": None})
                yield _event(chunk.model_dump_json(exclude_none=True))
        except Exception as error:
            # The status code has been sent already. Without the end marker, clients can tell that
            # the reply is not complete.
            if not isinstance(error, ProviderError):
                log_unexpected_error(error)
            _, detail = describe_error(error)
            self._log_context.update(error_context(detail), stream_outcome="error")
            yield _event(ErrorResponse(error=detail).model_dump_json())
        else:
            yield _event("[DONE]")
            self._log_context["stream_outcome"] = "completed"


def _event(data: str) -> str:
    return f"data: {data}\n\n"
