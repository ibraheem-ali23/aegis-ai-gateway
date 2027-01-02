import logging
from typing import Any

from aegis_ai.core.network import is_local_base_url, split_http_url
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
    Usage,
)

logger = logging.getLogger(__name__)


class OllamaStreamTranslator(StreamTranslator):
    def translate(self, event: dict[str, Any]) -> list[ChatCompletionChunk]:
        message = event["message"]
        chunks = self._start(event.get("model"))
        if message.get("content"):
            chunks.append(self._chunks.text(message["content"]))
        chunks += [self._chunks.tool_call(call) for call in _parse_tool_calls(message)]

        if event.get("done"):
            self.done = True
            chunks.append(self._chunks.finish(_finish_reason(event)))
            if usage := _parse_usage(event):
                chunks.append(self._chunks.usage(usage))
        return chunks


class OllamaProvider(HTTPLLMProvider):
    """Models served by an Ollama instance, which is only local if its base URL is."""

    name = "ollama"
    health_path = "/api/tags"
    stream_translator = OllamaStreamTranslator

    def __init__(self, *, base_url: str, **options: Any) -> None:
        super().__init__(base_url=base_url, **options)
        self.is_local = is_local_base_url(base_url)
        if not self.is_local:
            scheme, host = split_http_url(base_url) or (None, None)
            logger.warning("ollama_non_local_host", extra={"scheme": scheme, "host": host})

    def _build_request(
        self, request: ChatCompletionRequest, model: str
    ) -> tuple[str, dict[str, Any]]:
        options: dict[str, Any] = {}
        if request.temperature is not None:
            options["temperature"] = request.temperature
        if request.token_limit is not None:
            options["num_predict"] = request.token_limit

        tool_names = tool_names_by_id(request.messages)
        payload: dict[str, Any] = {
            "model": model,
            "messages": [self._build_message(message, tool_names) for message in request.messages],
            "stream": False,
            "options": options,
        }
        # Ollama has no tool_choice option; leaving the tools out is the only way to forbid them.
        if request.tools and request.tool_choice != "none":
            payload["tools"] = request.tools

        response_format = request.response_format or {}
        if response_format.get("type") == "json_object":
            payload["format"] = "json"
        elif response_format.get("type") == "json_schema":
            payload["format"] = requested_json_schema(response_format) or "json"
        return "/api/chat", payload

    def _build_stream_request(
        self, request: ChatCompletionRequest, model: str
    ) -> tuple[str, dict[str, Any]]:
        path, payload = self._build_request(request, model)
        return path, {**payload, "stream": True}

    def _event_data(self, line: bytes) -> bytes:
        # Ollama streams one JSON object per line instead of server-sent events.
        return line.strip()

    def _build_message(self, message: ChatMessage, tool_names: dict[str, str]) -> dict[str, Any]:
        result: dict[str, Any] = {"role": message.role, "content": message.content}
        if message.role == "tool":
            tool_name = message.name or tool_names.get(message.tool_call_id or "")
            if tool_name:
                result["tool_name"] = tool_name
        elif message.tool_calls:
            result["tool_calls"] = [
                {
                    "function": {
                        "name": call.function.name,
                        "arguments": self._decode_arguments(call),
                    }
                }
                for call in message.tool_calls
            ]
        return result

    def _parse_response(self, body: dict[str, Any], model: str) -> ChatCompletionResponse:
        message = body["message"]
        return self._single_choice_response(
            model=body.get("model") or model,
            content=message.get("content") or "",
            tool_calls=_parse_tool_calls(message),
            finish_reason=_finish_reason(body),
            usage=_parse_usage(body),
        )


def _parse_tool_calls(message: dict[str, Any]) -> list[ToolCall]:
    return [
        ToolCall(
            id=call.get("id") or new_id("call_"),
            function=ToolFunctionCall(
                name=call["function"]["name"],
                arguments=encode_arguments(call["function"].get("arguments") or {}),
            ),
        )
        for call in message.get("tool_calls") or []
    ]


def _finish_reason(body: dict[str, Any]) -> str:
    return "length" if body.get("done_reason") == "length" else "stop"


def _parse_usage(body: dict[str, Any]) -> Usage | None:
    prompt_tokens, completion_tokens = body.get("prompt_eval_count"), body.get("eval_count")
    if prompt_tokens is None and completion_tokens is None:
        return None
    return Usage.from_counts(prompt_tokens or 0, completion_tokens or 0)
