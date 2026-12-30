import asyncio
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import suppress
from typing import Any
from uuid import uuid4

import httpx

from aegis_ai.schemas import (
    ChatCompletionChunk,
    ChatCompletionChunkChoice,
    ChunkDelta,
    ToolCall,
    ToolCallDelta,
    ToolCallFunctionDelta,
    UsageInfo,
)

MAX_DRAIN_SECONDS = 1.0


class ChunkBuilder:
    """Builds the chunks of one reply, which all have the same ID, timestamp, and model."""

    def __init__(self, model: str) -> None:
        self.id = f"chatcmpl-{uuid4().hex}"
        self.created = int(time.time())
        self.model = model
        self._tool_calls = 0

    def start(self) -> ChatCompletionChunk:
        return self._delta(ChunkDelta(role="assistant", content=""))

    def text(self, content: str) -> ChatCompletionChunk:
        return self._delta(ChunkDelta(content=content))

    def tool_call(self, call: ToolCall) -> ChatCompletionChunk:
        delta = ToolCallDelta(
            index=self._tool_calls,
            id=call.id,
            type=call.type,
            function=ToolCallFunctionDelta(
                name=call.function.name, arguments=call.function.arguments
            ),
            extra_content=call.extra_content,
        )
        self._tool_calls += 1
        return self._delta(ChunkDelta(tool_calls=[delta]))

    def finish(self, reason: str) -> ChatCompletionChunk:
        return self._delta(ChunkDelta(), "tool_calls" if self._tool_calls else reason)

    def usage(self, prompt_tokens: int, completion_tokens: int) -> ChatCompletionChunk:
        usage = UsageInfo(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        )
        return self.build([], usage)

    def build(
        self, choices: list[ChatCompletionChunkChoice], usage: UsageInfo | None = None
    ) -> ChatCompletionChunk:
        return ChatCompletionChunk(
            id=self.id, created=self.created, model=self.model, choices=choices, usage=usage
        )

    def _delta(self, delta: ChunkDelta, finish_reason: str | None = None) -> ChatCompletionChunk:
        return self.build([ChatCompletionChunkChoice(delta=delta, finish_reason=finish_reason)])


class StreamTranslator(ABC):
    """Translates the events of one streamed reply into chunks."""

    # The provider said that the reply ends here, so nothing after this event matters.
    done = False
    # The provider said why the reply ended. A stream that stops without this was cut off.
    complete = False

    def __init__(self, model: str, *, include_usage: bool) -> None:
        self._chunks = ChunkBuilder(model)
        self._include_usage = include_usage
        self._started = False

    @abstractmethod
    def translate(self, event: dict[str, Any]) -> list[ChatCompletionChunk]:
        """Return the chunks for an event, which may be none."""

    def end(self) -> list[ChatCompletionChunk]:
        """Return the chunks that can only be built when the stream is over."""
        return []

    def _start(self, model: str | None) -> list[ChatCompletionChunk]:
        """Return the opening chunk for the first event and nothing for later ones.

        It is sent for any event, so that a model that is still thinking counts as responding.
        """
        if self._started:
            return []
        self._started = True
        self._chunks.model = model or self._chunks.model
        return [self._chunks.start()]


async def split_lines(body: AsyncIterator[bytes]) -> AsyncGenerator[bytes, None]:
    """Yield the lines of a body as soon as they are complete.

    Only line feeds count as line ends. httpx.Response.aiter_lines also splits at characters such as
    U+2028, which may appear inside JSON strings.
    """
    buffer = b""
    async for data in body:
        *lines, buffer = (buffer + data).split(b"\n")
        for line in lines:
            yield line
    if buffer:
        yield buffer


async def drain(lines: AsyncIterator[bytes]) -> None:
    """Read the rest of a body, because the pool can only reuse a connection after its end.

    If that fails or takes too long, the connection is given up instead.
    """
    with suppress(TimeoutError, httpx.RequestError):
        async with asyncio.timeout(MAX_DRAIN_SECONDS):
            async for _ in lines:
                pass
