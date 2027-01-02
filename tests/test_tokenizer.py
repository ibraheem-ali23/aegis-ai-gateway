import math
from typing import Any

import pytest

from aegis_ai.routing import (
    TokenEstimate,
    detect_language,
    estimate_messages_tokens,
    estimate_request_tokens,
    estimate_text_tokens,
    normalize_arabic,
)
from aegis_ai.schemas import ChatCompletionRequest

WEATHER_TOOL = {"type": "function", "function": {"name": "get_weather"}}


def request_of(*messages: dict[str, Any], **fields: Any) -> ChatCompletionRequest:
    return ChatCompletionRequest.model_validate({"messages": list(messages), **fields})


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", 0),
        (" \n\t ", 0),
        ("\u00a0", 0),
        ("a", 1),
        ("a" * 4, 1),
        ("a" * 5, 2),
        ("word 123\n" * 4, 9),
        ("{}[]();=", 4),
        ("`'\"<>!", 3),
        ("م" * 18, 10),
        ("م" * 19, 11),
        ("漢" * 18, 10),
        ("ш" * 18, 10),
        ("🎉" * 9, 5),
        # The parts are added up before rounding: 0.5 + 0.5 + 1/1.8.
        ("ab!م", 2),
    ],
)
def test_text_tokens(text: str, expected: int) -> None:
    assert estimate_text_tokens(text) == expected


def test_arabic_has_more_tokens_than_english_of_the_same_length() -> None:
    arabic = "اكتب تقريرا مفصلا عن تاريخ مدينة القاهرة القديمة"
    english = "Write a detailed report on the history of old Cairo"[: len(arabic)]
    assert len(arabic) == len(english)

    assert estimate_text_tokens(arabic) >= 1.8 * estimate_text_tokens(english)


def test_code_has_more_tokens_than_prose_of_the_same_length() -> None:
    code = "if (a[i] != b[j]) { x += f(a[i], b[j]); }"
    prose = "The quick brown fox jumps over a lazy dog today"[: len(code)]

    assert estimate_text_tokens(code) > 1.3 * estimate_text_tokens(prose)


def test_unpaired_surrogates_are_counted() -> None:
    # JSON can contain them, although they are no valid text.
    assert estimate_text_tokens("\ud800" * 9) == 5


def test_request_tokens_are_split_by_origin() -> None:
    request = request_of(
        {"role": "system", "content": "a" * 400},
        {"role": "user", "content": "b" * 80, "name": "sara"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "call_1", "function": {"name": "a" * 12, "arguments": '{"a": "b"}'}},
                {"id": "call_2", "function": {"name": "a" * 12, "arguments": "{}"}},
            ],
        },
        {"role": "tool", "content": "c" * 40, "tool_call_id": "call_1"},
        {"role": "user", "content": "م" * 36},
        {"role": "assistant", "content": "d" * 20},
        tools=[WEATHER_TOOL],
    )

    estimate = estimate_request_tokens(request)

    # Every message has four more tokens than its text.
    system = 4 + 100
    first_user = 4 + 20 + 1
    # The arguments of the first call have 7 symbols, 2 letters, and 1 space: 3.5 + 0.75.
    tool_calls = 4 + (3 + 5) + (3 + 1)
    tool_result = 4 + 10
    latest_user = 4 + 20
    last_reply = 4 + 5
    # [{"type":"function","function":{"name":"get_weather"}}] has 21 symbols and 34 letters.
    tools = math.ceil(21 / 2 + 34 / 4)
    assert estimate == TokenEstimate(
        total_tokens=3
        + system
        + first_user
        + tool_calls
        + tool_result
        + latest_user
        + last_reply
        + tools,
        system_tokens=system,
        user_tokens=first_user + latest_user,
        latest_user_tokens=latest_user,
        history_tokens=first_user + tool_calls + tool_result + last_reply,
        tools_tokens=tools,
    )


def test_messages_are_estimated_without_tools() -> None:
    messages = [{"role": "system", "content": "Be brief"}, {"role": "user", "content": "مرحبا"}]
    plain = request_of(*messages)
    with_tools = request_of(*messages, tools=[WEATHER_TOOL])

    tokens = estimate_messages_tokens(plain.messages)

    assert tokens == (4 + 2) + (4 + 3) + 3
    assert estimate_request_tokens(plain).total_tokens == tokens
    estimate = estimate_request_tokens(with_tools)
    assert estimate.total_tokens == tokens + estimate.tools_tokens


def test_arabic_tool_definitions_are_counted_as_text() -> None:
    def tools_tokens(description: str) -> int:
        tool = {"type": "function", "function": {"name": "f", "description": description}}
        request = request_of({"role": "user", "content": "Hi"}, tools=[tool])
        return estimate_request_tokens(request).tools_tokens

    # An escape such as \u0645 for every letter would count 1.5 tokens per letter.
    assert tools_tokens("م" * 180) - tools_tokens("") == 100


def test_request_without_user_messages_or_tools() -> None:
    estimate = estimate_request_tokens(request_of({"role": "system", "content": "abcd"}, tools=[]))

    assert estimate == TokenEstimate(8, 5, 0, 0, 0, 0)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Hello, how are you?", "en"),
        ("السلام عليكم", "ar"),
        ("ما عاصمة مصر؟", "ar"),
        ("اعمل review للكود", "mixed"),
        ("Привет, как дела", "other"),
        ("你好", "other"),
        ("", "other"),
        ("12345 + 67", "other"),
        ("🎉👍", "other"),
        # Arabic digits and punctuation are not letters.
        ("١٢٣؟، ok", "en"),
        # One letter of five is enough, one of six is not.
        ("abcdم", "mixed"),
        ("abcdeم", "en"),
        ("مممممa", "ar"),
        # From three letters on, 15 percent are enough.
        ("a" * 17 + "م" * 3, "mixed"),
        ("a" * 18 + "م" * 3, "en"),
        ("a" * 10 + "م" * 2, "en"),
        ("م" * 17 + "a" * 3, "mixed"),
        ("م" * 18 + "a" * 3, "ar"),
        # Letters of other languages count for the total.
        ("ш" * 10 + "a" * 10, "en"),
        ("ш" * 10 + "م" * 10, "ar"),
        ("ш" * 11 + "a" * 10, "other"),
        ("ш" * 61 + "a" * 20 + "م" * 19, "mixed"),
        ("ш" * 80 + "a" * 10 + "م" * 10, "other"),
        # Presentation forms, as copied from some PDF files.
        ("ﻣﺮﺣﺒﺎ", "ar"),
    ],
)
def test_language(text: str, expected: str) -> None:
    assert detect_language(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("السَّلَامُ عَلَيْكُمْ", "السلام عليكم"),
        ("هٰذا", "هذا"),
        ("جمـــيل", "جميل"),
        ("أحمد إلى آخر ٱلمدينة", "احمد الي اخر المدينه"),
        ("مؤتمر قائم", "موتمر قايم"),
        # The same letter, written as a base letter and a separate hamza.
        ("ا\u0654حمد", "احمد"),
        ("Review الـ API", "review ال api"),
        ("  a \n\n\t b\u00a0c ", "a b c"),
        ("شكراً جزيلاً!", "شكرا جزيلا!"),
        ("", ""),
    ],
)
def test_arabic_spelling_is_unified(text: str, expected: str) -> None:
    assert normalize_arabic(text) == expected
