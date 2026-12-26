import time
from typing import Any

import httpx

from aegis_ai.providers.http import HTTPLLMProvider, new_id
from aegis_ai.schemas import (
    ChatChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ResponseMessage,
    UsageInfo,
)


class OpenAIProvider(HTTPLLMProvider):
    """OpenAI chat completions, or any server that implements the same API."""

    name = "openai"
    health_path = "/models"

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        default_model: str,
        timeout: float = 30.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(
            base_url=base_url, default_model=default_model, timeout=timeout, client=client
        )
        self._api_key = api_key

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._api_key}"}

    def _build_request(
        self, request: ChatCompletionRequest, model: str
    ) -> tuple[str, dict[str, Any]]:
        # OpenAI rejects unknown message fields, so data kept for other vendors is dropped.
        messages = [
            message.model_dump(
                exclude_none=True, exclude={"tool_calls": {"__all__": {"extra_content"}}}
            )
            for message in request.messages
        ]
        optional = {
            "max_tokens": request.max_tokens,
            "tools": request.tools,
            "tool_choice": request.tool_choice,
            "response_format": request.response_format,
        }
        return "/chat/completions", {
            "model": model,
            "messages": messages,
            "temperature": request.temperature,
            **{key: value for key, value in optional.items() if value is not None},
        }

    def _parse_response(self, body: dict[str, Any], model: str) -> ChatCompletionResponse:
        if not body["choices"]:
            raise ValueError("response has no choices")

        choices = []
        for index, choice in enumerate(body["choices"]):
            message = choice.get("message") or {}
            choices.append(
                ChatChoice(
                    index=choice.get("index", index),
                    message=ResponseMessage(
                        content=message.get("content") or "",
                        tool_calls=message.get("tool_calls") or None,
                    ),
                    finish_reason=choice.get("finish_reason") or "stop",
                )
            )

        usage = body.get("usage") or {}
        prompt_tokens = usage.get("prompt_tokens") or 0
        completion_tokens = usage.get("completion_tokens") or 0
        return ChatCompletionResponse(
            id=body.get("id") or new_id("chatcmpl-"),
            created=body.get("created") or int(time.time()),
            model=body.get("model") or model,
            provider=self.name,
            choices=choices,
            usage=UsageInfo(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=usage.get("total_tokens") or prompt_tokens + completion_tokens,
            ),
        )
