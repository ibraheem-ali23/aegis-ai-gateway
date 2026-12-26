import time
from uuid import uuid4

from aegis_ai.providers.base import BaseLLMProvider, ProviderError
from aegis_ai.providers.model_map import resolve_model
from aegis_ai.schemas import (
    ChatChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ResponseMessage,
    UsageInfo,
)

CHARS_PER_TOKEN = 4


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // CHARS_PER_TOKEN) if text else 0


class MockLLMProvider(BaseLLMProvider):
    """Offline provider with deterministic replies and optional failure injection."""

    name = "mock"
    is_local = True

    def __init__(
        self,
        default_model: str = "mock-gpt-4o-mini",
        canned_response: str | None = None,
        fail_with: ProviderError | None = None,
    ) -> None:
        self.default_model = default_model
        self.canned_response = canned_response
        self.fail_with = fail_with

    async def complete(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        if self.fail_with is not None:
            raise self.fail_with

        reply = self.canned_response
        if reply is None:
            reply = f"Mock response to: {request.messages[-1].content}"

        prompt_tokens = sum(_estimate_tokens(message.content) for message in request.messages)
        completion_tokens = _estimate_tokens(reply)

        return ChatCompletionResponse(
            id=f"chatcmpl-{uuid4().hex}",
            created=int(time.time()),
            model=resolve_model(self.name, request.model, self.default_model),
            provider=self.name,
            choices=[ChatChoice(message=ResponseMessage(content=reply))],
            usage=UsageInfo(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            ),
        )

    async def health_check(self) -> bool:
        return self.fail_with is None
