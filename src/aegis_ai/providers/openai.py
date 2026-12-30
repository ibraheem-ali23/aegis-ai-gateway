import time
from typing import Any

import httpx

from aegis_ai.providers.http import HTTPLLMProvider, new_id
from aegis_ai.providers.streaming import StreamTranslator
from aegis_ai.schemas import (
    ChatChoice,
    ChatCompletionChunk,
    ChatCompletionChunkChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChunkDelta,
    ResponseMessage,
    ToolCallDelta,
    UsageInfo,
)


class OpenAIStreamTranslator(StreamTranslator):
    """Rebuilds the chunks, because compatible servers differ in the fields they send."""

    def translate(self, event: dict[str, Any]) -> list[ChatCompletionChunk]:
        choices = [
            _parse_chunk_choice(index, choice)
            for index, choice in enumerate(event.get("choices") or [])
        ]
        usage = event.get("usage") if self._include_usage else None
        if not choices and not usage:
            # Clients expect a choice in every chunk except the one with the usage.
            return []
        if any(choice.finish_reason for choice in choices):
            self.complete = True

        self._chunks.id = event.get("id") or self._chunks.id
        self._chunks.created = event.get("created") or self._chunks.created
        self._chunks.model = event.get("model") or self._chunks.model
        return [self._chunks.build(choices, _parse_usage(usage) if usage else None)]


class OpenAIProvider(HTTPLLMProvider):
    """OpenAI chat completions, or any server that implements the same API."""

    name = "openai"
    health_path = "/models"
    stream_translator = OpenAIStreamTranslator

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        default_model: str,
        timeout: float = 30.0,
        stream_chunk_timeout: float = 30.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(
            base_url=base_url,
            default_model=default_model,
            timeout=timeout,
            stream_chunk_timeout=stream_chunk_timeout,
            client=client,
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
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            "tools": request.tools,
            "tool_choice": request.tool_choice,
            "response_format": request.response_format,
        }
        return "/chat/completions", {
            "model": model,
            "messages": messages,
            **{key: value for key, value in optional.items() if value is not None},
        }

    def _build_stream_request(
        self, request: ChatCompletionRequest, model: str
    ) -> tuple[str, dict[str, Any]]:
        path, payload = self._build_request(request, model)
        payload["stream"] = True
        if request.stream_options and request.stream_options.include_usage:
            payload["stream_options"] = {"include_usage": True}
        return path, payload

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

        return ChatCompletionResponse(
            id=body.get("id") or new_id("chatcmpl-"),
            created=body.get("created") or int(time.time()),
            model=body.get("model") or model,
            provider=self.name,
            choices=choices,
            usage=_parse_usage(body.get("usage") or {}),
        )


def _parse_usage(usage: dict[str, Any]) -> UsageInfo:
    prompt_tokens = usage.get("prompt_tokens") or 0
    completion_tokens = usage.get("completion_tokens") or 0
    return UsageInfo(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=usage.get("total_tokens") or prompt_tokens + completion_tokens,
    )


def _parse_chunk_choice(position: int, choice: dict[str, Any]) -> ChatCompletionChunkChoice:
    delta = choice.get("delta") or {}
    return ChatCompletionChunkChoice(
        index=choice.get("index", position),
        delta=ChunkDelta(
            role="assistant" if delta.get("role") else None,
            content=delta.get("content"),
            tool_calls=[
                _parse_tool_call_delta(index, call)
                for index, call in enumerate(delta.get("tool_calls") or [])
            ]
            or None,
        ),
        finish_reason=choice.get("finish_reason") or None,
    )


def _parse_tool_call_delta(position: int, call: dict[str, Any]) -> ToolCallDelta:
    # Some servers send empty strings instead of leaving out the ID and type of later parts.
    fields = {key: value for key, value in call.items() if value not in (None, "")}
    return ToolCallDelta.model_validate({"index": position, **fields})
