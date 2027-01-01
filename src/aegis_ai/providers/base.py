from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator

from aegis_ai.schemas import ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse


class ProviderError(Exception):
    """Base class for every failure raised by the provider layer."""


class ProviderNotFoundError(ProviderError):
    """The requested provider is not registered."""


class ProviderTimeoutError(ProviderError):
    """The provider did not answer in time."""


class ProviderUnavailableError(ProviderError):
    """The provider could not be reached or refused to serve the request.

    retry_after is the number of seconds the provider asked callers to wait, if it said so.
    rate_limited tells whether it refused because of too many requests.
    """

    def __init__(
        self, *args: object, retry_after: float | None = None, rate_limited: bool = False
    ) -> None:
        super().__init__(*args)
        self.retry_after = retry_after
        self.rate_limited = rate_limited


class GatewayOverloadedError(Exception):
    """The gateway has no capacity left to call a provider.

    This is not a ProviderError on purpose: no provider is at fault, so the request must not be
    retried, sent to another provider, or counted against a circuit. retry_after is the number of
    seconds the client should wait.
    """

    def __init__(self, *args: object, retry_after: float = 1.0) -> None:
        super().__init__(*args)
        self.retry_after = retry_after


class BaseLLMProvider(ABC):
    """Common interface for LLM backends.

    Implementations translate the gateway schema to and from their own wire format and raise
    ProviderError subclasses on failure, so callers never handle backend-specific exceptions.
    """

    name: str
    # Whether prompts stay on infrastructure the operator controls.
    is_local: bool = False

    @abstractmethod
    async def complete(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        """Return the completion for a chat request."""

    @abstractmethod
    def stream_chat_completion(
        self, request: ChatCompletionRequest
    ) -> AsyncGenerator[ChatCompletionChunk, None]:
        """Yield the completion for a chat request in chunks.

        The token counts are included if they are known, whether or not the client asked for them.
        Nothing is sent before the first iteration, which also raises errors such as a rejected
        request. A reply that breaks off raises an error instead of ending normally. Closing the
        generator cancels the call to the provider.
        """

    @abstractmethod
    async def health_check(self) -> bool:
        """Return whether the provider can currently serve requests."""
