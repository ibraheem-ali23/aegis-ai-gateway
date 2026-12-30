from collections.abc import AsyncGenerator, AsyncIterator

from aegis_ai.providers.base import ProviderTimeoutError, ProviderUnavailableError
from aegis_ai.resilience.circuit_breaker import CircuitPermit
from aegis_ai.schemas import ChatCompletionChunk


class CommittedStream(AsyncIterator[ChatCompletionChunk]):
    """A streamed reply whose first chunk has arrived, so no other provider can take over.

    It holds the circuit permit until the reply ends. A complete reply counts as a success, and a
    reply that breaks off as a failure. Any other end, such as a client that disconnects, gives the
    permit back without an outcome.

    Whoever receives a stream must read it to the end or close it. This is not an async generator,
    because closing one before its first iteration skips its cleanup. A client that disconnects that
    early would then block a half-open circuit forever.
    """

    def __init__(
        self,
        first: ChatCompletionChunk,
        rest: AsyncGenerator[ChatCompletionChunk, None],
        permit: CircuitPermit,
    ) -> None:
        self._first: ChatCompletionChunk | None = first
        self._rest = rest
        self._permit = permit

    async def __anext__(self) -> ChatCompletionChunk:
        if self._first is not None:
            first, self._first = self._first, None
            return first

        chunk = None
        try:
            chunk = await anext(self._rest)
            return chunk
        except StopAsyncIteration:
            self._permit.record_success()
            raise
        except (ProviderTimeoutError, ProviderUnavailableError):
            self._permit.record_failure()
            raise
        finally:
            if chunk is None:
                await self.aclose()

    async def aclose(self) -> None:
        """End the call to the provider. This has no effect on a stream that is already over."""
        self._first = None
        # The permit comes first, because closing the connection can be interrupted.
        self._permit.release()
        await self._rest.aclose()
