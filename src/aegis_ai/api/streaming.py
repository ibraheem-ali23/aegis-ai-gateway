from collections.abc import AsyncIterator, Mapping

from fastapi.responses import StreamingResponse
from starlette.types import Receive, Scope, Send

from aegis_ai.api.errors import ErrorResponse, describe_error, log_unexpected_error
from aegis_ai.providers import ProviderError
from aegis_ai.resilience import CommittedStream

STREAM_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    # Tells nginx to pass on each event at once instead of buffering the response.
    "X-Accel-Buffering": "no",
}


class ChatStreamResponse(StreamingResponse):
    """Sends the chunks of a reply as server-sent events in the OpenAI format."""

    media_type = "text/event-stream"

    def __init__(self, stream: CommittedStream, headers: Mapping[str, str]) -> None:
        super().__init__(_encode_events(stream), headers={**STREAM_HEADERS, **headers})
        self._stream = stream

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            # A client that disconnects while an event is being sent, or before the first one,
            # leaves the stream open.
            await self._stream.aclose()


async def _encode_events(stream: CommittedStream) -> AsyncIterator[str]:
    try:
        async for chunk in stream:
            yield _event(chunk.model_dump_json(exclude_none=True))
    except Exception as error:
        # The status code has been sent already. Without the end marker, clients can tell that the
        # reply is not complete.
        if not isinstance(error, ProviderError):
            log_unexpected_error(error)
        _, detail = describe_error(error)
        yield _event(ErrorResponse(error=detail).model_dump_json())
    else:
        yield _event("[DONE]")


def _event(data: str) -> str:
    return f"data: {data}\n\n"
