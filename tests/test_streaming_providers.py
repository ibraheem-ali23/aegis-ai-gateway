import asyncio
import copy
import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
from conftest import STALL, FakeBody, ndjson, sse

from aegis_ai.core.config import Settings
from aegis_ai.providers import (
    GatewayOverloadedError,
    MockLLMProvider,
    OllamaProvider,
    ProviderError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    build_provider_registry,
    streaming,
)
from aegis_ai.schemas import ChatCompletionChunk, ChatCompletionRequest

DONE = b"[DONE]"
WITH_USAGE = {"stream_options": {"include_usage": True}}
SECRET = "private upstream detail"


def openai_chunk(
    delta: dict[str, Any] | None = None, finish_reason: str | None = None, **fields: Any
) -> dict[str, Any]:
    choice = {"index": 0, "delta": delta or {}, "logprobs": None, "finish_reason": finish_reason}
    return {
        "id": "chatcmpl-upstream",
        "object": "chat.completion.chunk",
        "created": 1700000000,
        "model": "gpt-6-luna-2026-10-01",
        "system_fingerprint": "fp_1",
        "choices": [choice],
        **fields,
    }


def gemini_event(*parts: dict[str, Any], finish: str | None = None, **fields: Any) -> dict:
    candidate: dict[str, Any] = {"index": 0, "content": {"role": "model", "parts": list(parts)}}
    if finish:
        candidate["finishReason"] = finish
    return {"candidates": [candidate], "modelVersion": "gemini-3.6-flash", **fields}


def ollama_event(content: str = "", *, done: str | None = None, **fields: Any) -> dict:
    message = {"role": "assistant", "content": content, **fields.pop("message", {})}
    end = {"done": True, "done_reason": done} if done else {"done": False}
    return {"model": "llama3.2", "message": message, **end, **fields}


OPENAI_EVENTS = [
    openai_chunk({"role": "assistant", "content": ""}),
    openai_chunk({"content": "Hi"}),
    openai_chunk({"content": "!"}),
    openai_chunk(finish_reason="stop"),
]
OPENAI_USAGE = openai_chunk(
    choices=[],
    usage={
        "prompt_tokens": 9,
        "completion_tokens": 3,
        "total_tokens": 12,
        "completion_tokens_details": {"reasoning_tokens": 0},
    },
)
GEMINI_TOKENS = {"usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 3}}
REPLIES = {
    "openai": sse(*OPENAI_EVENTS, OPENAI_USAGE, DONE),
    "gemini": sse(
        gemini_event({"text": "Hi"}, usageMetadata={"promptTokenCount": 9}),
        gemini_event({"text": "!"}, finish="STOP", **GEMINI_TOKENS),
    ),
    "ollama": ndjson(
        ollama_event("Hi"),
        ollama_event("!"),
        ollama_event(done="stop", prompt_eval_count=9, eval_count=3),
    ),
}
# The beginning of a reply, which is not complete yet.
FIRST_PART = {
    "openai": sse(*OPENAI_EVENTS[:2]),
    "gemini": sse(gemini_event({"text": "Hi"})),
    "ollama": ndjson(ollama_event("Hi")),
}
all_vendors = pytest.mark.parametrize("vendor", ["openai", "gemini", "ollama"])


class Vendor:
    """Fake vendor API with a provider that calls it."""

    def __init__(
        self,
        name: str,
        *parts: bytes | Exception | type[STALL],
        status: int = 200,
        headers: dict[str, str] | None = None,
        error: Exception | None = None,
        **settings: Any,
    ) -> None:
        self.body = FakeBody(*parts)
        self.response = httpx.Response(status, headers=headers, stream=self.body)
        self.error = error
        self.requests: list[httpx.Request] = []
        self.sent_timeouts: dict[str, float | None] = {}
        self.client = httpx.AsyncClient(transport=httpx.MockTransport(self._answer), timeout=5)
        self.provider = build_provider_registry(
            Settings(
                openai_api_key="test-key",
                openai_base_url="https://openai.test/v1",
                gemini_api_key="test-key",
                gemini_base_url="https://gemini.test",
                ollama_base_url="http://ollama.test",
                **settings,
            ),
            client=self.client,
        ).get(name)

    def _answer(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        self.sent_timeouts = copy.copy(request.extensions["timeout"])
        if self.error:
            raise self.error
        return self.response

    @property
    def payload(self) -> dict[str, Any]:
        return json.loads(self.requests[0].content)

    def stream(self, **request: Any) -> AsyncIterator[ChatCompletionChunk]:
        return self.provider.stream_chat_completion(make_request(**request))


def make_request(**overrides: Any) -> ChatCompletionRequest:
    return ChatCompletionRequest.model_validate(
        {"messages": [{"role": "user", "content": "Hello"}], "stream": True, **overrides}
    )


async def collect(chunks: AsyncIterator[ChatCompletionChunk]) -> list[ChatCompletionChunk]:
    return [chunk async for chunk in chunks]


def dump(chunk: ChatCompletionChunk) -> dict[str, Any]:
    return chunk.model_dump(exclude_none=True)


def text(chunks: list[ChatCompletionChunk]) -> str:
    return "".join(choice.delta.content or "" for chunk in chunks for choice in chunk.choices)


def deltas(chunks: list[ChatCompletionChunk]) -> list[dict[str, Any]]:
    return [dump(chunk)["choices"][0]["delta"] for chunk in chunks if chunk.choices]


def finish_reasons(chunks: list[ChatCompletionChunk]) -> list[str | None]:
    return [choice.finish_reason for chunk in chunks for choice in chunk.choices]


@all_vendors
async def test_text_is_streamed_in_openai_format(vendor: str) -> None:
    upstream = Vendor(vendor, REPLIES[vendor])

    chunks = await collect(upstream.stream())

    assert deltas(chunks) == [
        {"role": "assistant", "content": ""},
        {"content": "Hi"},
        {"content": "!"},
        {},
    ]
    assert finish_reasons(chunks) == [None, None, None, "stop"]
    assert {chunk.object for chunk in chunks} == {"chat.completion.chunk"}
    # Every chunk belongs to the same reply.
    assert len({(chunk.id, chunk.created, chunk.model) for chunk in chunks}) == 1
    assert chunks[0].id.startswith("chatcmpl-")
    assert chunks[0].created > 0
    models = {"openai": "gpt-6-luna-2026-10-01", "gemini": "gemini-3.6-flash"}
    assert chunks[0].model == models.get(vendor, "llama3.2")


@all_vendors
@pytest.mark.parametrize("options", [{}, WITH_USAGE])
async def test_usage_is_always_reported(vendor: str, options: dict) -> None:
    chunks = await collect(Vendor(vendor, REPLIES[vendor]).stream(**options))

    assert finish_reasons(chunks) == [None, None, None, "stop"]
    assert [chunk.usage for chunk in chunks[:-1]] == [None] * 4
    last = dump(chunks[-1])
    assert last["choices"] == []
    assert last["usage"] == {"prompt_tokens": 9, "completion_tokens": 3, "total_tokens": 12}
    assert last["id"] == chunks[0].id


NO_USAGE = {
    "openai": sse(*OPENAI_EVENTS, DONE),
    "gemini": sse(gemini_event({"text": "Hi!"}, finish="STOP")),
    "ollama": ndjson(ollama_event("Hi!"), ollama_event(done="stop")),
}


@all_vendors
async def test_missing_usage_is_not_made_up(vendor: str) -> None:
    chunks = await collect(Vendor(vendor, NO_USAGE[vendor]).stream(**WITH_USAGE))

    assert text(chunks) == "Hi!"
    assert all(chunk.choices and chunk.usage is None for chunk in chunks)


@pytest.mark.parametrize(
    ("vendor", "body"),
    [
        (
            "openai",
            sse(
                *OPENAI_EVENTS,
                openai_chunk(
                    choices=[],
                    usage={
                        "prompt_tokens": 9,
                        "completion_tokens": 3,
                        "prompt_tokens_details": {"cached_tokens": 4},
                    },
                ),
                DONE,
            ),
        ),
        (
            "gemini",
            sse(
                gemini_event(
                    {"text": "Hi!"},
                    finish="STOP",
                    usageMetadata={
                        "promptTokenCount": 9,
                        "candidatesTokenCount": 3,
                        "cachedContentTokenCount": 4,
                    },
                )
            ),
        ),
    ],
)
async def test_cached_tokens_are_reported(vendor: str, body: bytes) -> None:
    chunks = await collect(Vendor(vendor, body).stream())

    assert chunks[-1].usage.cached_tokens == 4
    assert chunks[-1].usage.total_tokens == 12


async def test_gemini_keeps_the_last_token_counts() -> None:
    upstream = Vendor(
        "gemini",
        sse(
            gemini_event({"text": "Hi!"}, **GEMINI_TOKENS),
            # The counts may be missing at the end.
            gemini_event(finish="STOP", usageMetadata={}),
        ),
    )

    assert (await collect(upstream.stream()))[-1].usage.total_tokens == 12


async def test_openai_usage_alone_is_an_empty_reply() -> None:
    # Otherwise the gateway would commit to a stream that has nothing to say.
    assert await collect(Vendor("openai", sse(OPENAI_USAGE, DONE)).stream()) == []


@pytest.mark.parametrize(
    "options",
    [{}, {"stream_options": {}}, {"stream_options": {"include_usage": False}}, WITH_USAGE],
)
async def test_openai_request(options: dict) -> None:
    upstream = Vendor("openai", REPLIES["openai"])

    await collect(upstream.stream(temperature=0.1, **options))

    request = upstream.requests[0]
    assert (request.method, str(request.url)) == ("POST", "https://openai.test/v1/chat/completions")
    assert request.headers["Authorization"] == "Bearer test-key"
    assert upstream.payload == {
        "model": "gpt-6-luna",
        "messages": [{"role": "user", "content": "Hello"}],
        "temperature": 0.1,
        "stream": True,
        # The gateway always needs the token counts.
        **WITH_USAGE,
    }


async def test_gemini_request() -> None:
    upstream = Vendor("gemini", REPLIES["gemini"])

    await collect(upstream.stream(model="odd/name?x", max_tokens=5))

    request = upstream.requests[0]
    assert request.url.raw_path == b"/models/odd%2Fname%3Fx:streamGenerateContent?alt=sse"
    assert request.headers["x-goog-api-key"] == "test-key"
    assert upstream.payload == {
        "contents": [{"role": "user", "parts": [{"text": "Hello"}]}],
        "generationConfig": {"maxOutputTokens": 5},
    }


async def test_ollama_request() -> None:
    upstream = Vendor("ollama", REPLIES["ollama"])

    await collect(upstream.stream(max_tokens=5))

    assert str(upstream.requests[0].url) == "http://ollama.test/api/chat"
    assert upstream.payload == {
        "model": "llama3.2",
        "messages": [{"role": "user", "content": "Hello"}],
        "stream": True,
        "options": {"num_predict": 5},
    }


async def test_openai_tool_calls_are_passed_on_in_parts() -> None:
    def part(index: int, arguments: str, **call: Any) -> dict[str, Any]:
        function = {"arguments": arguments, **call.pop("function", {})}
        return openai_chunk({"tool_calls": [{"index": index, **call, "function": function}]})

    upstream = Vendor(
        "openai",
        sse(
            openai_chunk({"role": "assistant", "content": None}),
            part(0, "", id="call_1", type="function", function={"name": "get_weather"}),
            part(0, '{"city": '),
            # Some servers repeat the ID and type as empty strings.
            part(0, '"Cairo"}', id="", type=""),
            part(1, "{}", id="call_2", type="function", function={"name": "get_time"}),
            openai_chunk(finish_reason="tool_calls"),
            DONE,
        ),
    )

    chunks = await collect(upstream.stream())

    assert deltas(chunks) == [
        {"role": "assistant"},
        {
            "tool_calls": [
                {
                    "index": 0,
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": ""},
                }
            ]
        },
        {"tool_calls": [{"index": 0, "function": {"arguments": '{"city": '}}]},
        {"tool_calls": [{"index": 0, "function": {"arguments": '"Cairo"}'}}]},
        {
            "tool_calls": [
                {
                    "index": 1,
                    "id": "call_2",
                    "type": "function",
                    "function": {"name": "get_time", "arguments": "{}"},
                }
            ]
        },
        {},
    ]
    assert finish_reasons(chunks)[-1] == "tool_calls"


async def test_gemini_tool_calls_keep_their_signature() -> None:
    upstream = Vendor(
        "gemini",
        sse(
            gemini_event({"text": "Checking."}),
            gemini_event(
                {
                    "functionCall": {"id": "abc", "name": "get_weather", "args": {"city": "Giza"}},
                    "thoughtSignature": "signature-1",
                },
                {"functionCall": {"name": "get_time"}},
            ),
            gemini_event({"functionCall": {"name": "get_date"}}),
            gemini_event({"text": "", "thoughtSignature": "signature-2"}, finish="STOP"),
        ),
    )

    chunks = await collect(upstream.stream())

    calls = [delta["tool_calls"][0] for delta in deltas(chunks) if "tool_calls" in delta]
    assert calls[0] == {
        "index": 0,
        "id": "abc",
        "type": "function",
        "function": {"name": "get_weather", "arguments": '{"city": "Giza"}'},
        "extra_content": {"google": {"thought_signature": "signature-1"}},
    }
    assert [(call["index"], call["function"]["name"]) for call in calls] == [
        (0, "get_weather"),
        (1, "get_time"),
        (2, "get_date"),
    ]
    assert all(call["id"] and "extra_content" not in call for call in calls[1:])
    assert calls[1]["id"] != calls[2]["id"]
    assert text(chunks) == "Checking."
    assert finish_reasons(chunks) == [None] * 5 + ["tool_calls"]


async def test_ollama_tool_calls() -> None:
    call = {"function": {"name": "get_weather", "arguments": {"city": "القاهرة"}}}
    upstream = Vendor(
        "ollama",
        ndjson(
            ollama_event(message={"tool_calls": [call]}),
            ollama_event(message={"tool_calls": [{"id": "call_x", **call}]}),
            ollama_event(done="stop"),
        ),
    )

    chunks = await collect(upstream.stream())

    calls = [delta["tool_calls"][0] for delta in deltas(chunks) if "tool_calls" in delta]
    assert [(call["index"], call["type"], call["function"]) for call in calls] == [
        (index, "function", {"name": "get_weather", "arguments": '{"city": "القاهرة"}'})
        for index in range(2)
    ]
    assert calls[0]["id"].startswith("call_")
    assert calls[1]["id"] == "call_x"
    assert finish_reasons(chunks) == [None, None, None, "tool_calls"]


@pytest.mark.parametrize(
    ("vendor", "reply", "expected"),
    [
        ("openai", sse(openai_chunk(finish_reason="length"), DONE), "length"),
        ("gemini", sse(gemini_event(finish="MAX_TOKENS")), "length"),
        ("gemini", sse(gemini_event(finish="SAFETY")), "content_filter"),
        ("gemini", sse({"promptFeedback": {"blockReason": "SAFETY"}}), "content_filter"),
        # Some models repeat STOP in every event, so only the last reason counts.
        (
            "gemini",
            sse(
                gemini_event({"text": "Hi"}, finish="STOP"),
                gemini_event({"text": "!"}, finish="MAX_TOKENS"),
            ),
            "length",
        ),
        ("ollama", ndjson(ollama_event(done="length")), "length"),
    ],
)
async def test_finish_reasons(vendor: str, reply: bytes, expected: str) -> None:
    chunks = await collect(Vendor(vendor, reply).stream())

    assert [reason for reason in finish_reasons(chunks) if reason] == [expected]
    assert chunks[-1].choices[0].finish_reason == expected


async def test_text_in_the_last_event_is_not_lost() -> None:
    chunks = await collect(Vendor("ollama", ndjson(ollama_event("Hi!", done="stop"))).stream())

    assert text(chunks) == "Hi!"
    assert finish_reasons(chunks) == [None, None, "stop"]


async def test_gemini_counts_thinking_tokens_but_hides_thoughts() -> None:
    tokens = {"promptTokenCount": 5, "candidatesTokenCount": 1, "thoughtsTokenCount": 20}
    upstream = Vendor(
        "gemini",
        sse(
            gemini_event({"text": "Thinking...", "thought": True}),
            gemini_event({"text": "42"}, finish="STOP", usageMetadata=tokens),
        ),
    )

    chunks = await collect(upstream.stream())

    assert text(chunks) == "42"
    assert chunks[-1].usage.model_dump(exclude_none=True) == {
        "prompt_tokens": 5,
        "completion_tokens": 21,
        "total_tokens": 26,
    }


async def test_ollama_model_that_is_still_thinking_opens_the_stream() -> None:
    upstream = Vendor(
        "ollama",
        ndjson(ollama_event(message={"thinking": "Hmm"})),
        STALL,
    )
    stream = upstream.stream()

    assert dump(await anext(stream))["choices"][0]["delta"] == {"role": "assistant", "content": ""}
    await stream.aclose()


async def test_openai_compatible_servers_may_leave_out_fields() -> None:
    upstream = Vendor(
        "openai",
        sse(
            # Azure starts with the result of its prompt filter.
            {"id": "", "model": "", "choices": [], "prompt_filter_results": []},
            {"choices": [{"delta": {"role": "assistant", "content": "Hi"}}]},
            {"choices": [{"delta": {"role": "", "content": "!"}, "finish_reason": ""}]},
            {"choices": [{"delta": None, "finish_reason": "stop"}], "usage": {"prompt_tokens": 1}},
            DONE,
        ),
    )

    chunks = await collect(upstream.stream())

    assert deltas(chunks) == [{"role": "assistant", "content": "Hi"}, {"content": "!"}, {}]
    assert finish_reasons(chunks) == [None, None, "stop"]
    assert len({(chunk.id, chunk.created) for chunk in chunks}) == 1
    assert chunks[0].id.startswith("chatcmpl-")
    assert chunks[0].model == "gpt-6-luna"
    assert all(chunk.choices for chunk in chunks)
    # Only half of the token counts are known.
    assert all(chunk.usage is None for chunk in chunks)


async def test_openai_usage_next_to_a_choice_is_kept() -> None:
    last = openai_chunk(finish_reason="stop", usage={"prompt_tokens": 1, "completion_tokens": 2})

    chunks = await collect(Vendor("openai", sse(last, DONE)).stream())

    assert chunks[0].choices[0].finish_reason == "stop"
    assert chunks[0].usage.total_tokens == 3


@pytest.mark.parametrize("size", [1, 7, 10_000])
@all_vendors
async def test_events_may_be_split_anywhere(vendor: str, size: int) -> None:
    # U+2028 and U+0085 end a line for str.splitlines, but they are valid inside JSON strings.
    content = "مرحبا\u2028wor\u0085ld 👋"
    events = {
        "openai": sse(json.dumps(openai_chunk({"content": content}), ensure_ascii=False).encode()),
        "gemini": sse(json.dumps(gemini_event({"text": content}), ensure_ascii=False).encode()),
        "ollama": json.dumps(ollama_event(content), ensure_ascii=False).encode() + b"\n",
    }
    reply = events[vendor] + REPLIES[vendor]
    parts = [reply[start : start + size] for start in range(0, len(reply), size)]

    chunks = await collect(Vendor(vendor, *parts).stream())

    assert text(chunks) == content + "Hi!"


async def test_other_lines_of_an_event_stream_are_ignored() -> None:
    reply = sse(openai_chunk({"content": "Hi"}), openai_chunk(finish_reason="stop"), DONE)
    noisy = b": keep-alive\n\nevent: message\nid: 1\nretry: 10\n" + reply
    compact = noisy.replace(b"data: ", b"data:").replace(b"\n", b"\r\n")

    chunks = await collect(Vendor("openai", compact).stream())

    assert text(chunks) == "Hi"


async def test_last_line_does_not_need_a_line_end() -> None:
    chunks = await collect(Vendor("ollama", REPLIES["ollama"].rstrip()).stream())

    assert finish_reasons(chunks)[-1] == "stop"


async def test_openai_stream_may_end_without_a_marker() -> None:
    chunks = await collect(Vendor("openai", sse(*OPENAI_EVENTS)).stream())

    assert text(chunks) == "Hi!"


@all_vendors
async def test_stream_that_is_cut_off_is_an_error(vendor: str) -> None:
    upstream = Vendor(vendor, FIRST_PART[vendor])
    chunks = []

    with pytest.raises(ProviderUnavailableError, match=f"{vendor} ended the stream too early"):
        async for chunk in upstream.stream():
            chunks.append(chunk)

    assert text(chunks) == "Hi"


@pytest.mark.parametrize(
    ("vendor", "body"),
    [
        ("openai", b""),
        ("openai", b": nothing\n\n"),
        ("openai", b'{"choices": []}'),
        ("gemini", b""),
        ("gemini", b": nothing\n\n"),
        ("ollama", b""),
        ("ollama", b"\n\n"),
    ],
)
async def test_stream_without_events_is_an_error(vendor: str, body: bytes) -> None:
    with pytest.raises(ProviderUnavailableError):
        await collect(Vendor(vendor, body).stream())


@pytest.mark.parametrize(
    ("vendor", "error"),
    [
        ("openai", sse({"error": {"message": SECRET, "type": "server_error"}})),
        ("gemini", sse({"error": {"code": 503, "message": SECRET, "status": "UNAVAILABLE"}})),
        ("ollama", ndjson({"error": SECRET})),
    ],
)
@pytest.mark.parametrize("started", [False, True])
async def test_error_event(vendor: str, error: bytes, started: bool) -> None:
    upstream = Vendor(vendor, FIRST_PART[vendor] if started else b"", error)
    chunks = []

    with pytest.raises(ProviderUnavailableError, match="reported an error") as exc_info:
        async for chunk in upstream.stream():
            chunks.append(chunk)

    assert text(chunks) == ("Hi" if started else "")
    assert SECRET not in str(exc_info.value)
    assert upstream.body.closed


@pytest.mark.parametrize(
    ("vendor", "event"),
    [
        ("openai", sse(b"{broken")),
        ("openai", sse(b"\xff")),
        ("openai", sse([])),
        ("openai", sse({"choices": [{"delta": {"content": 5}}]})),
        ("openai", sse({"choices": [{"delta": {"tool_calls": [{"function": "x"}]}}]})),
        ("gemini", sse(gemini_event({"functionCall": {"args": {}}}))),
        ("ollama", ndjson({"done": False})),
        ("ollama", ndjson(ollama_event(message={"tool_calls": [{}]}))),
    ],
)
async def test_malformed_event(vendor: str, event: bytes) -> None:
    upstream = Vendor(vendor, event, REPLIES[vendor])

    # The error comes first, so that the request can still be answered with an HTTP status.
    with pytest.raises(ProviderError, match="malformed response") as exc_info:
        await anext(upstream.stream())

    assert type(exc_info.value) is ProviderError
    assert upstream.body.closed


@all_vendors
@pytest.mark.parametrize(
    ("status", "header", "expected", "retry_after"),
    [
        (429, "2", ProviderUnavailableError, 2.0),
        (503, "1.5", ProviderUnavailableError, 1.5),
        (429, None, ProviderUnavailableError, None),
        (500, "2", ProviderUnavailableError, None),
        (302, None, ProviderError, None),
        (400, None, ProviderError, None),
        (401, None, ProviderError, None),
        (404, None, ProviderError, None),
    ],
)
async def test_rejected_stream(
    vendor: str,
    status: int,
    header: str | None,
    expected: type[ProviderError],
    retry_after: float | None,
) -> None:
    headers = {"Retry-After": header} if header else None
    upstream = Vendor(vendor, SECRET.encode(), status=status, headers=headers)

    with pytest.raises(ProviderError, match=f"^{vendor} returned HTTP {status}$") as exc_info:
        await anext(upstream.stream())

    assert type(exc_info.value) is expected
    assert getattr(exc_info.value, "retry_after", None) == retry_after
    assert upstream.body.read_to_end
    assert upstream.body.closed


@pytest.mark.parametrize("ending", [STALL, httpx.ReadError("broken")])
async def test_unreadable_error_body_does_not_hide_the_status(
    monkeypatch: pytest.MonkeyPatch, ending: Any
) -> None:
    monkeypatch.setattr(streaming, "MAX_DRAIN_SECONDS", 0.01)
    upstream = Vendor("openai", b"{", ending, status=503, headers={"Retry-After": "7"})

    with pytest.raises(ProviderUnavailableError, match="returned HTTP 503") as exc_info:
        await anext(upstream.stream())

    assert exc_info.value.retry_after == 7.0
    assert upstream.body.closed


@all_vendors
@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (httpx.ConnectTimeout(SECRET), ProviderTimeoutError),
        (httpx.ReadTimeout(SECRET), ProviderTimeoutError),
        (httpx.ConnectError(SECRET), ProviderUnavailableError),
        (httpx.RemoteProtocolError(SECRET), ProviderUnavailableError),
        (httpx.PoolTimeout(SECRET), GatewayOverloadedError),
    ],
)
async def test_stream_cannot_be_opened(
    vendor: str, error: Exception, expected: type[Exception]
) -> None:
    with pytest.raises((ProviderError, GatewayOverloadedError)) as exc_info:
        await anext(Vendor(vendor, error=error).stream())

    assert type(exc_info.value) is expected
    assert SECRET not in str(exc_info.value)


@all_vendors
@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (httpx.ReadTimeout(SECRET), ProviderTimeoutError),
        (httpx.ReadError(SECRET), ProviderUnavailableError),
        (httpx.NetworkError(SECRET), ProviderUnavailableError),
        (httpx.RemoteProtocolError(SECRET), ProviderUnavailableError),
    ],
)
async def test_connection_breaks_during_the_stream(
    vendor: str, error: Exception, expected: type[ProviderError]
) -> None:
    upstream = Vendor(vendor, FIRST_PART[vendor], error)
    chunks = []

    with pytest.raises(ProviderError) as exc_info:
        async for chunk in upstream.stream():
            chunks.append(chunk)

    assert type(exc_info.value) is expected
    assert vendor in str(exc_info.value)
    assert SECRET not in str(exc_info.value)
    assert text(chunks) == "Hi"
    assert upstream.body.closed


@all_vendors
async def test_stall_during_the_stream(vendor: str) -> None:
    upstream = Vendor(vendor, FIRST_PART[vendor], STALL, stream_chunk_timeout_seconds=0.01)
    chunks = []

    with pytest.raises(ProviderTimeoutError, match=f"{vendor} sent no data for 0.01 seconds"):
        async with asyncio.timeout(2):
            async for chunk in upstream.stream():
                chunks.append(chunk)

    assert text(chunks) == "Hi"
    assert upstream.body.closed


async def test_keep_alive_comments_do_not_hide_a_stall() -> None:
    class Pinging(FakeBody):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield FIRST_PART["openai"]
            while True:
                await asyncio.sleep(0.001)
                yield b": keep-alive\n\n"

    upstream = Vendor("openai", stream_chunk_timeout_seconds=0.02)
    upstream.response = httpx.Response(200, stream=Pinging())

    with pytest.raises(ProviderTimeoutError, match="sent no data"):
        async with asyncio.timeout(2):
            await collect(upstream.stream())


@all_vendors
async def test_first_event_has_the_provider_timeout(vendor: str) -> None:
    upstream = Vendor(vendor, STALL, provider_timeout_seconds=0.01)

    with pytest.raises(ProviderTimeoutError, match=f"{vendor} sent no data for 0.01 seconds"):
        async with asyncio.timeout(2):
            await anext(upstream.stream())

    assert upstream.body.closed


async def test_read_timeout_of_the_connection_does_not_limit_the_stream() -> None:
    upstream = Vendor("openai", REPLIES["openai"], provider_timeout_seconds=3)

    await collect(upstream.stream())

    assert upstream.sent_timeouts == {"connect": 3, "read": 3, "write": 3, "pool": 5}
    # The body is read after this change, with the time limit for each event instead.
    assert upstream.requests[0].extensions["timeout"]["read"] is None


@all_vendors
async def test_body_is_read_to_the_end_for_connection_reuse(vendor: str) -> None:
    upstream = Vendor(vendor, REPLIES[vendor], b"\n")

    await collect(upstream.stream())

    assert upstream.body.read_to_end
    assert upstream.body.closed
    assert not upstream.client.is_closed


@pytest.mark.parametrize("vendor", ["openai", "ollama"])
@pytest.mark.parametrize("ending", [STALL, httpx.ReadError("broken")])
async def test_reply_is_complete_although_the_connection_does_not_end(
    monkeypatch: pytest.MonkeyPatch, vendor: str, ending: Any
) -> None:
    monkeypatch.setattr(streaming, "MAX_DRAIN_SECONDS", 0.01)
    upstream = Vendor(vendor, REPLIES[vendor], ending)

    async with asyncio.timeout(2):
        chunks = await collect(upstream.stream())

    assert text(chunks) == "Hi!"
    assert upstream.body.closed


async def test_data_after_the_end_marker_is_ignored() -> None:
    late = sse(openai_chunk({"content": "late"}))

    chunks = await collect(Vendor("openai", REPLIES["openai"], late).stream())

    assert text(chunks) == "Hi!"


@all_vendors
async def test_closing_the_stream_closes_the_connection(vendor: str) -> None:
    upstream = Vendor(vendor, FIRST_PART[vendor], STALL)
    stream = upstream.stream()
    await anext(stream)
    assert not upstream.body.closed

    await stream.aclose()

    assert upstream.body.closed
    assert not upstream.client.is_closed


@all_vendors
async def test_cancelled_stream_closes_the_connection(vendor: str) -> None:
    upstream = Vendor(vendor, FIRST_PART[vendor], STALL)
    reader = asyncio.create_task(collect(upstream.stream()))
    while not upstream.requests:
        await asyncio.sleep(0)
    await asyncio.sleep(0)

    reader.cancel()
    with pytest.raises(asyncio.CancelledError):
        await reader

    assert upstream.body.closed


@all_vendors
async def test_nothing_is_sent_before_the_first_iteration(vendor: str) -> None:
    upstream = Vendor(vendor, REPLIES[vendor])

    await upstream.stream().aclose()

    assert upstream.requests == []


@pytest.mark.parametrize("finished", [True, False])
async def test_own_client_is_closed_with_the_stream(
    monkeypatch: pytest.MonkeyPatch, finished: bool
) -> None:
    client = Vendor("ollama", REPLIES["ollama"]).client
    monkeypatch.setattr(httpx, "AsyncClient", lambda **_: client)
    provider = OllamaProvider(base_url="http://ollama.test", default_model="llama3.2")

    stream = provider.stream_chat_completion(make_request())
    await anext(stream)
    assert not client.is_closed
    await (collect(stream) if finished else stream.aclose())

    assert client.is_closed


@pytest.mark.parametrize("reply", ["Hello there,  friend\n", " leading", "word", " ", ""])
async def test_mock_streams_its_reply_in_words(reply: str) -> None:
    provider = MockLLMProvider(canned_response=reply)

    chunks = await collect(provider.stream_chat_completion(make_request(model="gpt-4o")))

    assert deltas(chunks)[0] == {"role": "assistant", "content": ""}
    assert text(chunks) == reply
    *parts, usage = chunks
    assert len(parts) == 2 + max(len(reply.split()), 1 if reply else 0)
    assert finish_reasons(chunks) == [None] * (len(parts) - 1) + ["stop"]
    assert usage.choices == []
    assert len({(chunk.id, chunk.created) for chunk in chunks}) == 1
    assert {chunk.model for chunk in chunks} == {"mock-gpt-4o"}


async def test_mock_stream_matches_its_normal_reply() -> None:
    provider = MockLLMProvider()
    request = make_request(**WITH_USAGE)

    response = await provider.complete(request)
    chunks = await collect(provider.stream_chat_completion(request))

    assert text(chunks) == response.choices[0].message.content
    assert (chunks[-1].choices, chunks[-1].usage) == ([], response.usage)


async def test_mock_stream_failure() -> None:
    error = ProviderUnavailableError("down")

    with pytest.raises(ProviderUnavailableError) as exc_info:
        await anext(MockLLMProvider(fail_with=error).stream_chat_completion(make_request()))

    assert exc_info.value is error
