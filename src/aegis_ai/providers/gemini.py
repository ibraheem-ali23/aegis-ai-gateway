from typing import Any
from urllib.parse import quote

import httpx

from aegis_ai.providers.base import ProviderError
from aegis_ai.providers.http import (
    HTTPLLMProvider,
    encode_arguments,
    new_id,
    requested_json_schema,
    tool_names_by_id,
)
from aegis_ai.providers.streaming import StreamTranslator
from aegis_ai.schemas import (
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    ToolCall,
    ToolFunctionCall,
)

FINISH_REASONS = {
    "MAX_TOKENS": "length",
    "SAFETY": "content_filter",
    "RECITATION": "content_filter",
    "BLOCKLIST": "content_filter",
    "PROHIBITED_CONTENT": "content_filter",
    "SPII": "content_filter",
}

# Gemini 3 and later reject a tool call without its thought signature. This documented placeholder
# is for calls that have none, such as those made by another provider earlier in the conversation.
PLACEHOLDER_SIGNATURE = "skip_thought_signature_validator"


class GeminiStreamTranslator(StreamTranslator):
    def __init__(self, model: str, *, include_usage: bool) -> None:
        super().__init__(model, include_usage=include_usage)
        self._finish_reason = "stop"
        self._tokens = (0, 0)

    def translate(self, event: dict[str, Any]) -> list[ChatCompletionChunk]:
        chunks = self._start(event.get("modelVersion"))
        for item in _parse_parts(event):
            if isinstance(item, ToolCall):
                chunks.append(self._chunks.tool_call(item))
            elif item:
                chunks.append(self._chunks.text(item))

        # There is no end marker, and some models repeat the finish reason and the token counts in
        # every event, so the last ones are kept until the stream is over.
        if finish_reason := _read_finish_reason(event):
            self._finish_reason = finish_reason
            self.complete = True
        if event.get("usageMetadata"):
            self._tokens = _count_tokens(event)
        return chunks

    def end(self) -> list[ChatCompletionChunk]:
        chunks = [self._chunks.finish(self._finish_reason)]
        if self._include_usage:
            chunks.append(self._chunks.usage(*self._tokens))
        return chunks


class GeminiProvider(HTTPLLMProvider):
    """Google Gemini through the native generateContent API."""

    name = "gemini"
    health_path = "/models"
    stream_translator = GeminiStreamTranslator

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
        # Sent as a header because query parameters end up in access logs.
        return {"x-goog-api-key": self._api_key}

    def _build_request(
        self, request: ChatCompletionRequest, model: str
    ) -> tuple[str, dict[str, Any]]:
        generation_config: dict[str, Any] = {}
        if request.temperature is not None:
            generation_config["temperature"] = request.temperature
        if request.max_tokens is not None:
            generation_config["maxOutputTokens"] = request.max_tokens
        response_format = request.response_format or {}
        if response_format.get("type") in ("json_object", "json_schema"):
            generation_config["responseMimeType"] = "application/json"
            if schema := requested_json_schema(response_format):
                generation_config["responseJsonSchema"] = schema

        payload: dict[str, Any] = {
            "contents": self._build_contents(request.messages),
            "generationConfig": generation_config,
        }
        system = [{"text": m.content} for m in request.messages if m.role == "system"]
        if system:
            payload["systemInstruction"] = {"parts": system}
        if request.tools:
            payload["tools"] = [
                {"functionDeclarations": [self._build_declaration(tool) for tool in request.tools]}
            ]
            if request.tool_choice is not None:
                payload["toolConfig"] = {
                    "functionCallingConfig": self._build_calling_config(request.tool_choice)
                }

        return f"{_model_path(model)}:generateContent", payload

    def _build_stream_request(
        self, request: ChatCompletionRequest, model: str
    ) -> tuple[str, dict[str, Any]]:
        _, payload = self._build_request(request, model)
        return f"{_model_path(model)}:streamGenerateContent?alt=sse", payload

    def _build_contents(self, messages: list[ChatMessage]) -> list[dict[str, Any]]:
        tool_names = tool_names_by_id(messages)
        contents: list[dict[str, Any]] = []
        for message in messages:
            if message.role == "system":
                continue
            role = "model" if message.role == "assistant" else "user"
            parts = self._build_parts(message, tool_names)
            # Results of parallel tool calls must share one turn, so equal roles are merged.
            if contents and contents[-1]["role"] == role:
                contents[-1]["parts"].extend(parts)
            else:
                contents.append({"role": role, "parts": parts})
        return contents

    def _build_parts(
        self, message: ChatMessage, tool_names: dict[str, str]
    ) -> list[dict[str, Any]]:
        if message.role == "tool":
            name = message.name or tool_names.get(message.tool_call_id or "")
            if not name:
                raise ProviderError("gemini requires tool messages to match an earlier tool call")
            result: dict[str, Any] = {"name": name, "response": {"result": message.content}}
            if message.tool_call_id:
                result["id"] = message.tool_call_id
            return [{"functionResponse": result}]

        parts: list[dict[str, Any]] = [{"text": message.content}] if message.content else []
        for index, call in enumerate(message.tool_calls or []):
            part: dict[str, Any] = {
                "functionCall": {
                    "id": call.id,
                    "name": call.function.name,
                    "args": self._decode_arguments(call),
                }
            }
            # Only the first of several parallel calls carries a signature.
            signature = _read_signature(call) or (PLACEHOLDER_SIGNATURE if index == 0 else None)
            if signature:
                part["thoughtSignature"] = signature
            parts.append(part)
        return parts

    def _build_declaration(self, tool: dict[str, Any]) -> dict[str, Any]:
        function = tool.get("function")
        if not isinstance(function, dict):
            raise ProviderError("gemini only supports function tools")
        declaration = {key: function[key] for key in ("name", "description") if key in function}
        if function.get("parameters"):
            declaration["parametersJsonSchema"] = function["parameters"]
        return declaration

    def _build_calling_config(self, tool_choice: str | dict[str, Any]) -> dict[str, Any]:
        if isinstance(tool_choice, str):
            return {"mode": {"none": "NONE", "required": "ANY"}.get(tool_choice, "AUTO")}
        function = tool_choice.get("function")
        if not isinstance(function, dict) or not function.get("name"):
            raise ProviderError("gemini does not support this tool_choice")
        return {"mode": "ANY", "allowedFunctionNames": [function["name"]]}

    def _parse_response(self, body: dict[str, Any], model: str) -> ChatCompletionResponse:
        parts = _parse_parts(body)
        prompt_tokens, completion_tokens = _count_tokens(body)
        return self._single_choice_response(
            model=body.get("modelVersion") or model,
            content="".join(part for part in parts if isinstance(part, str)),
            tool_calls=[part for part in parts if isinstance(part, ToolCall)],
            finish_reason=_read_finish_reason(body) or "stop",
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )


def _model_path(model: str) -> str:
    # The model name comes from the client, so it must not be able to alter the URL path.
    return f"/models/{quote(model, safe='')}"


def _first_candidate(body: dict[str, Any]) -> dict[str, Any]:
    return next(iter(body.get("candidates") or []), {})


def _parse_parts(body: dict[str, Any]) -> list[str | ToolCall]:
    """Return the texts and tool calls of a reply in order, without the model's thoughts."""
    result: list[str | ToolCall] = []
    for part in (_first_candidate(body).get("content") or {}).get("parts") or []:
        if call := part.get("functionCall"):
            result.append(_parse_tool_call(call, part.get("thoughtSignature")))
        elif not part.get("thought"):
            result.append(part.get("text") or "")
    return result


def _read_finish_reason(body: dict[str, Any]) -> str | None:
    if (body.get("promptFeedback") or {}).get("blockReason"):
        return "content_filter"
    reason = _first_candidate(body).get("finishReason")
    return FINISH_REASONS.get(reason, "stop") if reason else None


def _count_tokens(body: dict[str, Any]) -> tuple[int, int]:
    usage = body.get("usageMetadata") or {}
    # Thinking tokens are billed as output but reported separately.
    completion_tokens = (usage.get("candidatesTokenCount") or 0) + (
        usage.get("thoughtsTokenCount") or 0
    )
    return usage.get("promptTokenCount") or 0, completion_tokens


def _parse_tool_call(call: dict[str, Any], signature: str | None) -> ToolCall:
    return ToolCall(
        id=call.get("id") or new_id("call_"),
        function=ToolFunctionCall(
            name=call["name"], arguments=encode_arguments(call.get("args") or {})
        ),
        extra_content={"google": {"thought_signature": signature}} if signature else None,
    )


def _read_signature(call: ToolCall) -> str | None:
    google = (call.extra_content or {}).get("google")
    return google.get("thought_signature") if isinstance(google, dict) else None
