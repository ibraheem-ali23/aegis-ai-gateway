from typing import Any

from aegis_ai.providers.http import (
    HTTPLLMProvider,
    encode_arguments,
    new_id,
    requested_json_schema,
    tool_names_by_id,
)
from aegis_ai.schemas import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    ToolCall,
    ToolFunctionCall,
)


class OllamaProvider(HTTPLLMProvider):
    """Models served by an Ollama instance."""

    name = "ollama"
    is_local = True
    health_path = "/api/tags"

    def _build_request(
        self, request: ChatCompletionRequest, model: str
    ) -> tuple[str, dict[str, Any]]:
        options: dict[str, Any] = {}
        if request.temperature is not None:
            options["temperature"] = request.temperature
        if request.max_tokens is not None:
            options["num_predict"] = request.max_tokens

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
        tool_calls = [
            ToolCall(
                id=call.get("id") or new_id("call_"),
                function=ToolFunctionCall(
                    name=call["function"]["name"],
                    arguments=encode_arguments(call["function"].get("arguments") or {}),
                ),
            )
            for call in message.get("tool_calls") or []
        ]
        return self._single_choice_response(
            model=body.get("model") or model,
            content=message.get("content") or "",
            tool_calls=tool_calls,
            finish_reason="length" if body.get("done_reason") == "length" else "stop",
            prompt_tokens=body.get("prompt_eval_count") or 0,
            completion_tokens=body.get("eval_count") or 0,
        )
