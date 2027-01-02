import json
import ssl
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from typing import Any

import httpx
import pytest

from aegis_ai.providers import (
    BaseLLMProvider,
    GeminiProvider,
    OllamaProvider,
    OpenAIProvider,
    ProviderError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from aegis_ai.providers.http import get_ssl_context, parse_retry_after
from aegis_ai.schemas import ChatCompletionRequest

API_KEY = "test-key"
WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Current weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
    },
}
WEATHER_SCHEMA = {"type": "object", "properties": {"temp": {"type": "number"}}}
JSON_SCHEMA_FORMAT = {
    "type": "json_schema",
    "json_schema": {"name": "weather", "schema": WEATHER_SCHEMA},
}
TOOL_CONVERSATION = [
    {"role": "user", "content": "Weather in Cairo and Giza?"},
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"city": "Cairo"}'},
                "extra_content": {"google": {"thought_signature": "signature-1"}},
            },
            {
                "id": "call_2",
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"city": "Giza"}'},
            },
        ],
    },
    {"role": "tool", "tool_call_id": "call_1", "content": "31C"},
    {"role": "tool", "tool_call_id": "call_2", "content": "30C"},
]

OPENAI_REPLY = {
    "id": "chatcmpl-upstream",
    "created": 1700000000,
    "model": "gpt-6-luna-2026-10-01",
    "choices": [
        {"index": 0, "message": {"role": "assistant", "content": "Hi!"}, "finish_reason": "stop"}
    ],
    "usage": {"prompt_tokens": 9, "completion_tokens": 3, "total_tokens": 12},
}
OLLAMA_REPLY = {
    "model": "llama3.2",
    "message": {"role": "assistant", "content": "Hi!"},
    "done": True,
    "done_reason": "stop",
    "prompt_eval_count": 9,
    "eval_count": 3,
}
GEMINI_REPLY = {
    "candidates": [
        {
            "content": {"role": "model", "parts": [{"text": "Hi"}, {"text": "!"}]},
            "finishReason": "STOP",
        }
    ],
    "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 3, "totalTokenCount": 12},
    "modelVersion": "gemini-3.6-flash",
}


class Upstream:
    """Fake vendor API that records requests and answers with a fixed response or error."""

    def __init__(
        self,
        reply: Any = None,
        status: int = 200,
        error: Exception | None = None,
        headers: dict[str, str] | None = None,
    ):
        self.reply = reply
        self.status = status
        self.error = error
        self.headers = headers
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.error is not None:
            raise self.error
        if isinstance(self.reply, str):
            return httpx.Response(self.status, text=self.reply, headers=self.headers)
        return httpx.Response(self.status, json=self.reply, headers=self.headers)

    @property
    def payload(self) -> dict[str, Any]:
        return json.loads(self.requests[-1].content)


def openai(upstream: Upstream, base_url: str = "https://openai.test/v1/") -> OpenAIProvider:
    return OpenAIProvider(
        api_key=API_KEY,
        base_url=base_url,
        default_model="gpt-6-luna",
        client=httpx.AsyncClient(transport=httpx.MockTransport(upstream)),
    )


def ollama(upstream: Upstream) -> OllamaProvider:
    return OllamaProvider(
        base_url="http://ollama.test:11434",
        default_model="llama3.2",
        client=httpx.AsyncClient(transport=httpx.MockTransport(upstream)),
    )


def gemini(upstream: Upstream) -> GeminiProvider:
    return GeminiProvider(
        api_key=API_KEY,
        base_url="https://gemini.test/v1beta",
        default_model="gemini-3.6-flash",
        client=httpx.AsyncClient(transport=httpx.MockTransport(upstream)),
    )


ProviderFactory = Callable[[Upstream], BaseLLMProvider]
all_providers = pytest.mark.parametrize("build", [openai, ollama, gemini])


def make_request(**overrides: Any) -> ChatCompletionRequest:
    return ChatCompletionRequest.model_validate(
        {"messages": [{"role": "user", "content": "Hello"}], **overrides}
    )


def test_providers_are_not_local_by_themselves() -> None:
    # Ollama decides this for each instance, depending on its base URL.
    for provider in (OllamaProvider, OpenAIProvider, GeminiProvider):
        assert provider.is_local is False


@pytest.mark.parametrize(
    ("build", "reply", "model"),
    [
        (openai, OPENAI_REPLY, "gpt-6-luna-2026-10-01"),
        (ollama, OLLAMA_REPLY, "llama3.2"),
        (gemini, GEMINI_REPLY, "gemini-3.6-flash"),
    ],
)
async def test_reply_is_translated(build: ProviderFactory, reply: dict, model: str) -> None:
    provider = build(Upstream(reply))

    response = await provider.complete(make_request())

    assert response.id.startswith("chatcmpl-")
    assert response.created > 0
    assert response.provider == provider.name
    assert response.model == model
    assert response.choices[0].message.content == "Hi!"
    assert response.choices[0].message.tool_calls is None
    assert response.choices[0].finish_reason == "stop"
    assert response.usage.model_dump(exclude_none=True) == {
        "prompt_tokens": 9,
        "completion_tokens": 3,
        "total_tokens": 12,
    }


@pytest.mark.parametrize(
    ("build", "reply", "section"),
    [
        (openai, OPENAI_REPLY, None),
        (ollama, OLLAMA_REPLY, "options"),
        (gemini, GEMINI_REPLY, "generationConfig"),
    ],
)
@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({}, {}),
        ({"temperature": None}, {}),
        ({"temperature": 0.0}, {"temperature": 0.0}),
        ({"temperature": 0.7}, {"temperature": 0.7}),
    ],
)
async def test_temperature_is_sent_only_when_requested(
    build: ProviderFactory, reply: dict, section: str | None, overrides: dict, expected: dict
) -> None:
    upstream = Upstream(reply)

    await build(upstream).complete(make_request(**overrides))

    sent = upstream.payload[section] if section else upstream.payload
    assert {key: value for key, value in sent.items() if key == "temperature"} == expected


async def test_openai_minimal_request() -> None:
    upstream = Upstream(OPENAI_REPLY)

    await openai(upstream).complete(make_request())

    request = upstream.requests[0]
    assert request.method == "POST"
    assert str(request.url) == "https://openai.test/v1/chat/completions"
    assert request.headers["Authorization"] == f"Bearer {API_KEY}"
    assert upstream.payload == {
        "model": "gpt-6-luna",
        "messages": [{"role": "user", "content": "Hello"}],
    }


async def test_openai_forwards_optional_fields() -> None:
    upstream = Upstream(OPENAI_REPLY)
    options = {
        "temperature": 0.1,
        "max_completion_tokens": 50,
        "reasoning_effort": "low",
        "tools": [WEATHER_TOOL],
        "tool_choice": "required",
        "response_format": {"type": "json_object"},
    }

    await openai(upstream).complete(make_request(model="gemini-4-carbon", **options))

    assert upstream.payload == {
        "model": "gpt-6.2-sol",
        "messages": [{"role": "user", "content": "Hello"}],
        **options,
    }


OFFICIAL = "https://api.openai.com/v1"
CUSTOM = "https://llm.example.com/v1"
OLD, NEW, BOTH = (
    {"max_tokens": 50},
    {"max_completion_tokens": 50},
    {"max_tokens": 9, "max_completion_tokens": 50},
)


@pytest.mark.parametrize(
    ("base_url", "model", "sent", "expected"),
    [
        # OpenAI has deprecated max_tokens for all models.
        (OFFICIAL, "gpt-6-luna", OLD, NEW),
        (OFFICIAL, "gpt-3.5-turbo", OLD, NEW),
        ("https://eu.api.openai.com/v1/", "gpt-3.5-turbo", OLD, NEW),
        ("https://API.OpenAI.com", "gpt-3.5-turbo", OLD, NEW),
        # Other servers get the field that the client has used.
        (CUSTOM, "my-model", OLD, OLD),
        (CUSTOM, "my-model", NEW, NEW),
        (CUSTOM, "my-model", BOTH, NEW),
        ("https://api.openai.com.example.com/v1", "my-model", OLD, OLD),
        ("https://proxy.example.com/api.openai.com/v1", "my-model", OLD, OLD),
        # These models do not accept max_tokens anywhere.
        (CUSTOM, "gpt-6-luna", OLD, NEW),
        (CUSTOM, "gpt-6.2-sol-2026-11-05", OLD, NEW),
        (CUSTOM, "gpt-5", OLD, NEW),
        (CUSTOM, "o3-mini", OLD, NEW),
        (CUSTOM, "ft:gpt-5.4-mini:acme::1", OLD, NEW),
        (CUSTOM, "gpt-35-turbo", OLD, OLD),
        (CUSTOM, "gpt-50b", OLD, OLD),
        (CUSTOM, "o1x-custom", OLD, OLD),
        (OFFICIAL, "gpt-6-luna", {}, {}),
    ],
)
async def test_openai_token_limit_field(
    base_url: str, model: str, sent: dict[str, int], expected: dict[str, int]
) -> None:
    upstream = Upstream(OPENAI_REPLY)

    await openai(upstream, base_url).complete(make_request(model=model, **sent))

    limits = {key: value for key, value in upstream.payload.items() if key.startswith("max_")}
    assert limits == expected
    assert upstream.payload["model"] == model


@pytest.mark.parametrize(
    ("model", "options", "expected"),
    [
        ("gpt-6-luna", {"tools": [WEATHER_TOOL]}, "none"),
        ("gpt-6-luna-2026-10-01", {"tools": [WEATHER_TOOL]}, "none"),
        ("fast", {"tools": [WEATHER_TOOL]}, "none"),
        ("gpt-6-luna", {"tools": [WEATHER_TOOL], "reasoning_effort": "high"}, "high"),
        ("gpt-6-luna", {"reasoning_effort": "minimal"}, "minimal"),
        ("gpt-6-luna", {"tools": []}, None),
        ("gpt-6-luna", {}, None),
        # Other models either reject "none" or do not need it.
        ("gpt-6.2-sol", {"tools": [WEATHER_TOOL]}, None),
        ("gpt-6-luna-pro", {"tools": [WEATHER_TOOL]}, None),
        ("my-model", {"reasoning_effort": "low"}, "low"),
    ],
)
async def test_openai_reasoning_effort(model: str, options: dict, expected: str | None) -> None:
    upstream = Upstream(OPENAI_REPLY)

    await openai(upstream).complete(make_request(model=model, **options))

    assert upstream.payload.get("reasoning_effort") == expected
    assert ("reasoning_effort" in upstream.payload) is (expected is not None)


@pytest.mark.parametrize("sent", [OLD, NEW, BOTH])
async def test_other_providers_accept_both_token_limits(sent: dict[str, int]) -> None:
    upstream = Upstream(GEMINI_REPLY)
    await gemini(upstream).complete(make_request(reasoning_effort="low", **sent))
    assert upstream.payload["generationConfig"] == {"maxOutputTokens": 50}

    upstream = Upstream(OLLAMA_REPLY)
    await ollama(upstream).complete(make_request(reasoning_effort="low", **sent))
    assert upstream.payload["options"] == {"num_predict": 50}


@pytest.mark.parametrize(
    ("build", "reply", "cached"),
    [
        (openai, {"usage": {"prompt_tokens": 9, "completion_tokens": 3}}, None),
        (
            openai,
            {
                "usage": {
                    "prompt_tokens": 9,
                    "completion_tokens": 3,
                    "total_tokens": 12,
                    "prompt_tokens_details": {"cached_tokens": 4, "audio_tokens": 0},
                }
            },
            4,
        ),
        (
            openai,
            {
                "usage": {
                    "prompt_tokens": 9,
                    "completion_tokens": 3,
                    "prompt_tokens_details": {"cached_tokens": 0},
                }
            },
            0,
        ),
        (
            openai,
            {
                "usage": {
                    "prompt_tokens": 9,
                    "completion_tokens": 3,
                    "prompt_tokens_details": {"audio_tokens": 0},
                }
            },
            None,
        ),
        (
            gemini,
            {
                "usageMetadata": {
                    "promptTokenCount": 9,
                    "cachedContentTokenCount": 4,
                    "candidatesTokenCount": 3,
                }
            },
            4,
        ),
        (gemini, {"usageMetadata": {"promptTokenCount": 9, "thoughtsTokenCount": 3}}, None),
        (ollama, {"prompt_eval_count": 9, "eval_count": 3}, None),
    ],
)
async def test_usage_with_cached_tokens(
    build: ProviderFactory, reply: dict, cached: int | None
) -> None:
    base = {openai: OPENAI_REPLY, gemini: GEMINI_REPLY, ollama: OLLAMA_REPLY}[build]

    usage = (await build(Upstream({**base, **reply})).complete(make_request())).usage

    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (9, 3, 12)
    details = None if cached is None else {"cached_tokens": cached}
    assert usage.model_dump()["prompt_tokens_details"] == details


@pytest.mark.parametrize(
    ("build", "reply"),
    [
        (openai, {"usage": None}),
        (openai, {"usage": {}}),
        # Half of the counts would give a cost that is too low.
        (openai, {"usage": {"prompt_tokens": 9}}),
        (openai, {"usage": {"completion_tokens": 3, "total_tokens": 12}}),
        (gemini, {"usageMetadata": {}}),
        (gemini, {"usageMetadata": {"candidatesTokenCount": 3}}),
        (ollama, {"prompt_eval_count": None, "eval_count": None}),
    ],
)
async def test_missing_usage_is_unknown_and_not_zero(build: ProviderFactory, reply: dict) -> None:
    base = {openai: OPENAI_REPLY, gemini: GEMINI_REPLY, ollama: OLLAMA_REPLY}[build]

    assert (await build(Upstream({**base, **reply})).complete(make_request())).usage is None


@pytest.mark.parametrize(
    ("build", "reply"),
    [
        (openai, {"usage": {"prompt_tokens": 9, "completion_tokens": 0, "total_tokens": 9}}),
        # Gemini leaves out counts that are zero, and Ollama those of a cached prompt.
        (gemini, {"usageMetadata": {"promptTokenCount": 9, "totalTokenCount": 9}}),
        (ollama, {"prompt_eval_count": 9, "eval_count": None}),
    ],
)
async def test_reported_zero_is_kept(build: ProviderFactory, reply: dict) -> None:
    base = {openai: OPENAI_REPLY, gemini: GEMINI_REPLY, ollama: OLLAMA_REPLY}[build]

    usage = (await build(Upstream({**base, **reply})).complete(make_request())).usage

    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (9, 0, 9)


async def test_openai_tool_conversation_drops_vendor_data() -> None:
    upstream = Upstream(OPENAI_REPLY)

    await openai(upstream).complete(make_request(messages=TOOL_CONVERSATION))

    assistant, first_result = upstream.payload["messages"][1:3]
    assert assistant["tool_calls"][0] == {
        "id": "call_1",
        "type": "function",
        "function": {"name": "get_weather", "arguments": '{"city": "Cairo"}'},
    }
    assert first_result == {"role": "tool", "tool_call_id": "call_1", "content": "31C"}


async def test_ollama_request() -> None:
    upstream = Upstream(OLLAMA_REPLY)

    await ollama(upstream).complete(
        make_request(model="gpt-4o", temperature=0.1, max_tokens=50, tools=[WEATHER_TOOL])
    )

    assert str(upstream.requests[0].url) == "http://ollama.test:11434/api/chat"
    assert "Authorization" not in upstream.requests[0].headers
    assert upstream.payload == {
        "model": "llama3.2",
        "messages": [{"role": "user", "content": "Hello"}],
        "stream": False,
        "options": {"temperature": 0.1, "num_predict": 50},
        "tools": [WEATHER_TOOL],
    }


async def test_ollama_tool_conversation() -> None:
    upstream = Upstream(OLLAMA_REPLY)

    await ollama(upstream).complete(make_request(messages=TOOL_CONVERSATION))

    assert upstream.payload["messages"][1:] == [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"function": {"name": "get_weather", "arguments": {"city": "Cairo"}}},
                {"function": {"name": "get_weather", "arguments": {"city": "Giza"}}},
            ],
        },
        {"role": "tool", "content": "31C", "tool_name": "get_weather"},
        {"role": "tool", "content": "30C", "tool_name": "get_weather"},
    ]


async def test_ollama_omits_tools_when_forbidden() -> None:
    upstream = Upstream(OLLAMA_REPLY)

    await ollama(upstream).complete(make_request(tools=[WEATHER_TOOL], tool_choice="none"))

    assert "tools" not in upstream.payload


@pytest.mark.parametrize(
    ("response_format", "expected"),
    [({"type": "json_object"}, "json"), (JSON_SCHEMA_FORMAT, WEATHER_SCHEMA)],
)
async def test_ollama_json_output(response_format: dict, expected: Any) -> None:
    upstream = Upstream(OLLAMA_REPLY)

    await ollama(upstream).complete(make_request(response_format=response_format))

    assert upstream.payload["format"] == expected


async def test_gemini_request() -> None:
    upstream = Upstream(GEMINI_REPLY)
    messages = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi."},
        {"role": "user", "content": "How are you?"},
    ]

    await gemini(upstream).complete(
        make_request(model="gpt-4o", messages=messages, temperature=0.1, max_tokens=50)
    )

    request = upstream.requests[0]
    assert str(request.url) == "https://gemini.test/v1beta/models/gemini-4-carbon:generateContent"
    assert request.headers["x-goog-api-key"] == API_KEY
    assert upstream.payload == {
        "systemInstruction": {"parts": [{"text": "Be brief."}]},
        "contents": [
            {"role": "user", "parts": [{"text": "Hello"}]},
            {"role": "model", "parts": [{"text": "Hi."}]},
            {"role": "user", "parts": [{"text": "How are you?"}]},
        ],
        "generationConfig": {"temperature": 0.1, "maxOutputTokens": 50},
    }


async def test_gemini_model_name_cannot_change_the_path() -> None:
    upstream = Upstream(GEMINI_REPLY)

    await gemini(upstream).complete(make_request(model="../../files?key=x#"))

    assert upstream.requests[0].url.raw_path == (
        b"/v1beta/models/..%2F..%2Ffiles%3Fkey%3Dx%23:generateContent"
    )


@pytest.mark.parametrize(
    ("response_format", "expected"),
    [
        ({"type": "json_object"}, {"responseMimeType": "application/json"}),
        (
            JSON_SCHEMA_FORMAT,
            {"responseMimeType": "application/json", "responseJsonSchema": WEATHER_SCHEMA},
        ),
        ({"type": "text"}, {}),
    ],
)
async def test_gemini_json_output(response_format: dict, expected: dict) -> None:
    upstream = Upstream(GEMINI_REPLY)

    await gemini(upstream).complete(make_request(response_format=response_format))

    assert upstream.payload["generationConfig"] == expected


@pytest.mark.parametrize(
    ("tool_choice", "expected"),
    [
        ("auto", {"mode": "AUTO"}),
        ("none", {"mode": "NONE"}),
        ("required", {"mode": "ANY"}),
        (
            {"type": "function", "function": {"name": "get_weather"}},
            {"mode": "ANY", "allowedFunctionNames": ["get_weather"]},
        ),
    ],
)
async def test_gemini_tools(tool_choice: Any, expected: dict) -> None:
    upstream = Upstream(GEMINI_REPLY)

    await gemini(upstream).complete(make_request(tools=[WEATHER_TOOL], tool_choice=tool_choice))

    assert upstream.payload["tools"] == [
        {
            "functionDeclarations": [
                {
                    "name": "get_weather",
                    "description": "Current weather",
                    "parametersJsonSchema": WEATHER_TOOL["function"]["parameters"],
                }
            ]
        }
    ]
    assert upstream.payload["toolConfig"] == {"functionCallingConfig": expected}


async def test_gemini_tool_conversation() -> None:
    upstream = Upstream(GEMINI_REPLY)

    await gemini(upstream).complete(make_request(messages=TOOL_CONVERSATION))

    assert upstream.payload["contents"][1:] == [
        {
            "role": "model",
            "parts": [
                {
                    "functionCall": {
                        "id": "call_1",
                        "name": "get_weather",
                        "args": {"city": "Cairo"},
                    },
                    "thoughtSignature": "signature-1",
                },
                {
                    "functionCall": {
                        "id": "call_2",
                        "name": "get_weather",
                        "args": {"city": "Giza"},
                    }
                },
            ],
        },
        {
            "role": "user",
            "parts": [
                {
                    "functionResponse": {
                        "id": "call_1",
                        "name": "get_weather",
                        "response": {"result": "31C"},
                    }
                },
                {
                    "functionResponse": {
                        "id": "call_2",
                        "name": "get_weather",
                        "response": {"result": "30C"},
                    }
                },
            ],
        },
    ]


async def test_gemini_marks_tool_calls_made_by_other_providers() -> None:
    upstream = Upstream(GEMINI_REPLY)
    call = {"id": "call_1", "function": {"name": "get_time", "arguments": ""}}
    messages = [
        {"role": "user", "content": "Time?"},
        {"role": "assistant", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "call_1", "content": "12:00"},
    ]

    await gemini(upstream).complete(make_request(messages=messages))

    assert upstream.payload["contents"][1]["parts"] == [
        {
            "functionCall": {"id": "call_1", "name": "get_time", "args": {}},
            "thoughtSignature": "skip_thought_signature_validator",
        }
    ]


@pytest.mark.parametrize(
    ("build", "reply"),
    [
        (
            openai,
            {
                "choices": [
                    {
                        "message": {
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_9",
                                    "type": "function",
                                    "function": {
                                        "name": "get_weather",
                                        "arguments": '{"city": "القاهرة"}',
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            },
        ),
        (
            ollama,
            {
                "message": {
                    "content": "",
                    "tool_calls": [
                        {"function": {"name": "get_weather", "arguments": {"city": "القاهرة"}}}
                    ],
                },
                "done_reason": "stop",
            },
        ),
        (
            gemini,
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "functionCall": {
                                        "name": "get_weather",
                                        "args": {"city": "القاهرة"},
                                    }
                                }
                            ]
                        },
                        "finishReason": "STOP",
                    }
                ]
            },
        ),
    ],
)
async def test_tool_calls_are_parsed(build: ProviderFactory, reply: dict) -> None:
    response = await build(Upstream(reply)).complete(make_request(tools=[WEATHER_TOOL]))

    choice = response.choices[0]
    assert choice.finish_reason == "tool_calls"
    assert choice.message.content == ""
    assert len(choice.message.tool_calls) == 1
    call = choice.message.tool_calls[0]
    assert call.id.startswith("call_")
    assert call.type == "function"
    assert call.function.name == "get_weather"
    assert call.function.arguments == '{"city": "القاهرة"}'
    assert response.usage is None


async def test_gemini_signature_survives_a_round_trip() -> None:
    part = {
        "functionCall": {"id": "abc", "name": "get_weather", "args": {"city": "Cairo"}},
        "thoughtSignature": "signature-9",
    }
    reply = {"candidates": [{"content": {"parts": [part]}, "finishReason": "STOP"}]}
    first = await gemini(Upstream(reply)).complete(make_request(tools=[WEATHER_TOOL]))
    message = first.choices[0].message.model_dump(exclude_none=True)

    upstream = Upstream(GEMINI_REPLY)
    await gemini(upstream).complete(
        make_request(
            messages=[
                {"role": "user", "content": "Weather?"},
                message,
                {"role": "tool", "tool_call_id": "abc", "content": "31C"},
            ]
        )
    )

    assert upstream.payload["contents"][1]["parts"] == [part]


async def test_gemini_ignores_thought_text_but_counts_its_tokens() -> None:
    reply = {
        "candidates": [
            {"content": {"parts": [{"text": "Thinking...", "thought": True}, {"text": "42"}]}}
        ],
        "usageMetadata": {
            "promptTokenCount": 5,
            "candidatesTokenCount": 1,
            "thoughtsTokenCount": 20,
            "totalTokenCount": 26,
        },
    }

    response = await gemini(Upstream(reply)).complete(make_request())

    assert response.choices[0].message.content == "42"
    assert response.usage.completion_tokens == 21
    assert response.usage.total_tokens == 26


@pytest.mark.parametrize(
    ("build", "reply"),
    [
        (openai, {"choices": [{"message": {"role": "assistant", "content": None}}]}),
        (openai, {"choices": [{"message": {"role": "assistant"}, "finish_reason": None}]}),
        (openai, {"choices": [{"message": {"content": "", "tool_calls": []}}], "usage": None}),
        (ollama, {"message": {"role": "assistant", "content": ""}}),
        (ollama, {"message": {"role": "assistant", "content": None, "tool_calls": None}}),
        (gemini, {}),
        (gemini, {"candidates": []}),
        (gemini, {"candidates": [{"finishReason": "STOP"}]}),
        (gemini, {"candidates": [{"content": {"role": "model"}}]}),
        (gemini, {"candidates": [{"content": {"parts": []}}], "usageMetadata": {}}),
    ],
)
async def test_empty_reply_is_valid(build: ProviderFactory, reply: dict) -> None:
    response = await build(Upstream(reply)).complete(make_request())

    message = response.choices[0].message
    assert (message.content, message.tool_calls) == ("", None)
    assert response.choices[0].finish_reason == "stop"
    assert response.usage is None


@pytest.mark.parametrize(
    ("build", "reply", "expected"),
    [
        (openai, {"choices": [{"message": {}, "finish_reason": "length"}]}, "length"),
        (ollama, {"message": {"content": "Hi"}, "done_reason": "length"}, "length"),
        (gemini, {"candidates": [{"finishReason": "MAX_TOKENS"}]}, "length"),
        (gemini, {"candidates": [{"finishReason": "SAFETY"}]}, "content_filter"),
        (gemini, {"promptFeedback": {"blockReason": "SAFETY"}}, "content_filter"),
    ],
)
async def test_finish_reasons(build: ProviderFactory, reply: dict, expected: str) -> None:
    response = await build(Upstream(reply)).complete(make_request())

    assert response.choices[0].finish_reason == expected


@all_providers
@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (httpx.ReadTimeout("secret detail"), ProviderTimeoutError),
        (httpx.ConnectTimeout("secret detail"), ProviderTimeoutError),
        (httpx.ConnectError("secret detail"), ProviderUnavailableError),
        (httpx.RemoteProtocolError("secret detail"), ProviderUnavailableError),
    ],
)
async def test_network_errors(
    build: ProviderFactory, error: Exception, expected: type[ProviderError]
) -> None:
    provider = build(Upstream(error=error))

    with pytest.raises(ProviderError) as exc_info:
        await provider.complete(make_request())

    assert type(exc_info.value) is expected
    assert provider.name in str(exc_info.value)
    assert "secret detail" not in str(exc_info.value)


@all_providers
@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (429, ProviderUnavailableError),
        (500, ProviderUnavailableError),
        (503, ProviderUnavailableError),
        (302, ProviderError),
        (400, ProviderError),
        (401, ProviderError),
        (404, ProviderError),
    ],
)
async def test_http_errors(
    build: ProviderFactory, status: int, expected: type[ProviderError]
) -> None:
    upstream = Upstream({"error": {"message": f"bad key {API_KEY}"}}, status=status)

    with pytest.raises(ProviderError, match=f"returned HTTP {status}") as exc_info:
        await build(upstream).complete(make_request())

    assert type(exc_info.value) is expected
    assert API_KEY not in str(exc_info.value)


NOW = datetime(2026, 12, 27, 12, 0, 0, tzinfo=UTC)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("2", 2.0),
        ("1.5", 1.5),
        ("0", 0.0),
        ("Sun, 27 Dec 2026 12:00:30 GMT", 30.0),
        ("Sun, 27 Dec 2026 14:00:30 +0200", 30.0),
        ("Sun, 27 Dec 2026 12:00:30 -0000", 30.0),
        ("Sun, 27 Dec 2026 11:59:59 GMT", None),
        ("Sun, 27 Dec 2026 12:00:30 +99999999999999", None),
        ("-1", None),
        ("nan", None),
        ("inf", None),
        ("soon", None),
        ("", None),
        (None, None),
    ],
)
def test_parse_retry_after(value: str | None, expected: float | None) -> None:
    assert parse_retry_after(value, now=NOW) == expected


def test_parse_retry_after_date_is_relative_to_the_current_time() -> None:
    header = format_datetime(datetime.now(UTC) + timedelta(minutes=10), usegmt=True)

    assert parse_retry_after(header) == pytest.approx(600, abs=5)


@all_providers
@pytest.mark.parametrize(
    ("status", "header", "expected"),
    [
        (429, "2", 2.0),
        (503, "1.5", 1.5),
        (429, "soon", None),
        (429, "-5", None),
        (429, None, None),
        (500, "2", None),
    ],
)
async def test_retry_after_is_attached_to_the_error(
    build: ProviderFactory, status: int, header: str | None, expected: float | None
) -> None:
    headers = {"Retry-After": header} if header else None

    with pytest.raises(ProviderUnavailableError) as exc_info:
        await build(Upstream({}, status=status, headers=headers)).complete(make_request())

    assert exc_info.value.retry_after == expected


@all_providers
@pytest.mark.parametrize("reply", ["not json", "", [], "null"])
async def test_malformed_body(build: ProviderFactory, reply: Any) -> None:
    with pytest.raises(ProviderError, match="malformed response") as exc_info:
        await build(Upstream(reply)).complete(make_request())

    assert type(exc_info.value) is ProviderError


@pytest.mark.parametrize(
    ("build", "reply"),
    [
        (openai, {"error": {"message": "failed"}}),
        (openai, {"choices": []}),
        (openai, {"choices": [{"message": {"tool_calls": [{"id": "call_1"}]}}]}),
        (ollama, {"error": "failed"}),
        (ollama, {"message": {"tool_calls": [{"function": {}}]}}),
        (gemini, {"candidates": [{"content": {"parts": [{"functionCall": {"args": {}}}]}}]}),
    ],
)
async def test_unexpected_payload(build: ProviderFactory, reply: dict) -> None:
    with pytest.raises(ProviderError, match="malformed response"):
        await build(Upstream(reply)).complete(make_request())


@pytest.mark.parametrize("build", [ollama, gemini])
@pytest.mark.parametrize("arguments", ["{broken", "[1, 2]"])
async def test_undecodable_tool_arguments(build: ProviderFactory, arguments: str) -> None:
    upstream = Upstream({})
    call = {"id": "call_1", "function": {"name": "get_weather", "arguments": arguments}}

    with pytest.raises(ProviderError, match="arguments to be a JSON object"):
        await build(upstream).complete(
            make_request(messages=[{"role": "assistant", "tool_calls": [call]}])
        )

    assert upstream.requests == []


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"tools": [{"type": "web_search"}]}, "only supports function tools"),
        (
            {"tools": [WEATHER_TOOL], "tool_choice": {"type": "allowed_tools"}},
            "does not support this tool_choice",
        ),
        (
            {"messages": [{"role": "tool", "tool_call_id": "unknown", "content": "31C"}]},
            "match an earlier tool call",
        ),
    ],
)
async def test_gemini_rejects_untranslatable_requests(overrides: dict, message: str) -> None:
    upstream = Upstream({})

    with pytest.raises(ProviderError, match=message):
        await gemini(upstream).complete(make_request(**overrides))

    assert upstream.requests == []


@pytest.mark.parametrize(
    ("build", "url"),
    [
        (openai, "https://openai.test/v1/models"),
        (ollama, "http://ollama.test:11434/api/tags"),
        (gemini, "https://gemini.test/v1beta/models"),
    ],
)
async def test_health_check_succeeds(build: ProviderFactory, url: str) -> None:
    upstream = Upstream({})

    assert await build(upstream).health_check() is True
    assert upstream.requests[0].method == "GET"
    assert str(upstream.requests[0].url) == url


@all_providers
@pytest.mark.parametrize(
    "upstream",
    [
        Upstream({}, status=401),
        Upstream({}, status=503),
        Upstream(error=httpx.ConnectError("down")),
        Upstream(error=httpx.ReadTimeout("slow")),
    ],
    ids=["unauthorized", "server-error", "unreachable", "timeout"],
)
async def test_health_check_fails(build: ProviderFactory, upstream: Upstream) -> None:
    assert await build(upstream).health_check() is False


async def test_client_is_created_and_closed_when_not_injected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clients: list[httpx.AsyncClient] = []
    real_client = httpx.AsyncClient

    def create_client(**_: Any) -> httpx.AsyncClient:
        clients.append(real_client(transport=httpx.MockTransport(Upstream(OLLAMA_REPLY))))
        return clients[-1]

    monkeypatch.setattr(httpx, "AsyncClient", create_client)
    provider = OllamaProvider(base_url="http://ollama.test", default_model="llama3.2")

    await provider.complete(make_request())
    await provider.health_check()

    assert [client.is_closed for client in clients] == [True, True]


async def test_certificates_are_loaded_once(monkeypatch: pytest.MonkeyPatch) -> None:
    contexts: list[ssl.SSLContext] = []
    real_client = httpx.AsyncClient

    def create_client(*, verify: ssl.SSLContext) -> httpx.AsyncClient:
        contexts.append(verify)
        return real_client(transport=httpx.MockTransport(Upstream(OLLAMA_REPLY)))

    monkeypatch.setattr(httpx, "AsyncClient", create_client)

    for _ in range(2):
        provider = OllamaProvider(base_url="http://ollama.test", default_model="llama3.2")
        await provider.complete(make_request())
        await provider.complete(make_request())

    assert len(contexts) == 4
    assert all(context is get_ssl_context() for context in contexts)


def test_shared_certificates_are_verified() -> None:
    context = get_ssl_context()

    assert context.verify_mode is ssl.CERT_REQUIRED
    assert context.check_hostname is True
    assert context.get_ca_certs()


async def test_injected_client_stays_open_and_uses_provider_timeout() -> None:
    upstream = Upstream(OLLAMA_REPLY)
    client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    provider = OllamaProvider(
        base_url="http://ollama.test", default_model="llama3.2", timeout=7.5, client=client
    )

    await provider.complete(make_request())

    assert not client.is_closed
    assert upstream.requests[0].extensions["timeout"]["read"] == 7.5


async def test_invalid_base_url() -> None:
    provider = OllamaProvider(base_url="http://localhost:port", default_model="llama3.2")

    assert await provider.health_check() is False
    with pytest.raises(ProviderError, match="invalid base URL"):
        await provider.complete(make_request())
