import json
import random
import time
from typing import Any

import pytest
from pydantic import ValidationError

from aegis_ai.core.config import Settings
from aegis_ai.main import create_app
from aegis_ai.routing import ComplexityLevel, ComplexityResult, PromptComplexityClassifier
from aegis_ai.schemas import ChatCompletionRequest

SIMPLE, MEDIUM, COMPLEX = ComplexityLevel

# Full of words that would count in a user message. It has between 150 and 250 tokens.
SYSTEM_PROMPT = (
    "You are a senior system architect who analyzes, debugs, and compares distributed systems. "
    "صمم نظام وحلل الكود. "
) * 7
WEATHER_TOOL = {"type": "function", "function": {"name": "get_weather", "parameters": {}}}
JSON_SCHEMA = {"type": "json_schema", "json_schema": {"name": "answer", "schema": {}}}
TOOL_CALL = {"id": "call_1", "function": {"name": "get_weather", "arguments": "{}"}}

SNIPPET = """```python
def total(items):
    return sum(item["price"] for item in items)
```"""
LONG_CODE = (
    "```python\n"
    + "\n".join(
        f"def load_{name}(connection, limit):\n"
        f'    rows = connection.execute("SELECT * FROM {name} LIMIT ?", (limit,))\n'
        f"    return [dict(row) for row in rows if row is not None]\n"
        for name in ("users", "orders", "payments", "refunds", "invoices", "carts")
    )
    + "```"
)
PYTHON_TRACE = """Traceback (most recent call last):
  File "app.py", line 12, in <module>
    total(None)
TypeError: 'NoneType' object is not iterable"""
JS_TRACE = """TypeError: Cannot read properties of undefined (reading 'id')
    at getUser (/srv/app/users.js:42:17)
    at processTicksAndRejections (node:internal/process/task_queues:95:5)"""


def user(content: str) -> dict[str, Any]:
    return {"role": "user", "content": content}


def system(content: str) -> dict[str, Any]:
    return {"role": "system", "content": content}


def assistant(content: str = "Sure.") -> dict[str, Any]:
    return {"role": "assistant", "content": content}


def classify(*messages: dict[str, Any] | str, **fields: Any) -> ComplexityResult:
    """Classify messages; a text is a message of the user."""
    parsed = [user(message) if isinstance(message, str) else message for message in messages]
    request = ChatCompletionRequest.model_validate({"messages": parsed, **fields})
    return PromptComplexityClassifier().classify(request)


# Instructions of the application


@pytest.mark.parametrize(("text", "language"), [("أهلاً", "ar"), ("Hi", "en")])
def test_system_prompt_does_not_leak_into_the_result(text: str, language: str) -> None:
    result = classify(system(SYSTEM_PROMPT), text)

    assert result.level is SIMPLE
    assert result.language == language
    assert set(result.signals) <= {
        "complex_system_prompt",
        "input_length_medium",
        "simple_greeting",
    }
    assert "complex_system_prompt" in result.signals


def test_system_prompt_only_counts_by_its_length() -> None:
    def score(words: int) -> tuple[float, tuple[str, ...]]:
        # Each word and the space after it have one token, and the message has four more.
        result = classify(system("abc " * words), "Blue")
        return result.score, result.signals

    assert score(145) == (0.0, ())
    assert score(146) == (0.1, ("complex_system_prompt",))
    assert score(595) == (0.25, ("input_length_medium", "complex_system_prompt"))
    assert score(596) == (0.33, ("input_length_medium", "complex_system_prompt"))


def test_assistant_messages_are_not_searched() -> None:
    result = classify("Blue", assistant(f"Design a system\n{SNIPPET}\n{PYTHON_TRACE}"), "Red")

    assert (result.score, result.signals) == (0.0, ())


# Levels


@pytest.mark.parametrize(
    "text",
    [
        "Hi",
        "Hello there!",
        "ok thanks",
        "السلام عليكم",
        "السلام عليكم ورحمة الله وبركاته",
        "أهلاً وسهلاً",
        "إزيك عامل إيه؟",
        "شكراً جزيلاً",
        "تمام",
    ],
)
def test_greetings_are_simple(text: str) -> None:
    result = classify(text)

    assert (result.level, result.score) == (SIMPLE, 0.0)
    assert result.signals == ("simple_greeting",)


@pytest.mark.parametrize(
    "text",
    [
        "What is the capital of Egypt?",
        "ما عاصمة مصر؟",
        "Translate 'good morning' to French",
        "ترجم: صباح الخير",
        "Who was Saladin?",
        "Define entropy",
        "what is API?",
        "يعني إيه API",
        "ما هو الذكاء الاصطناعي؟",
        # The words of a moderate task, but only asked for their meaning.
        "What does outline mean?",
        "يعني ايه تلخيص؟",
    ],
)
def test_factoids_and_translations_are_simple(text: str) -> None:
    result = classify(text)

    assert (result.level, result.score) == (SIMPLE, 0.0)
    assert result.signals == ("simple_factoid_or_translate",)


def test_question_with_a_single_tool_is_simple() -> None:
    result = classify("What's the weather in Cairo?", tools=[WEATHER_TOOL])

    assert (result.level, result.score) == (SIMPLE, 0.25)
    assert result.signals == ("tools_present",)


@pytest.mark.parametrize(
    "text",
    [
        "Summarize the following article",
        "Write a professional follow-up email to a client",
        "Write me a short report about solar energy",
        "Draft a reply to this customer",
        "Explain how airplanes fly",
        "Show me step by step how to bake bread",
        "Generate unit tests for my parser",
        "Extract all invoice data from this text",
        "Rewrite this paragraph",
        "Create a comparison table of phones",
        "Give me an outline for a talk",
        "Hi, write an email to my boss",
    ],
)
def test_moderate_tasks_in_english(text: str) -> None:
    result = classify(text)

    assert (result.level, result.score) == (MEDIUM, 0.35)
    assert result.signals == ("moderate_intent_en",)


@pytest.mark.parametrize(
    "text",
    [
        "لخص التقرير التالي في 5 نقاط",
        "ممكن تلخصلي المقال ده؟",
        "محتاج تلخيص للكتاب",
        "اكتب إيميل رسمي للمدير",
        "اكتب لي تقريرًا عن الطاقة الشمسية",
        "اكتبلي مقالة عن القاهرة",
        "اشرح بالتفصيل ازاي شغال محرك السيارة",
        "اشرح لي نظرية النسبية بالتفصيل",
        "اشرح خطوة بخطوة طريقة عمل الخبز",
        "اشرحلي ازاي الطيارة بتطير",
        "صيغ الرسالة دي بأسلوب رسمي",
        "استخرج الأسماء من النص",
        "اعملي جدول مذاكرة",
        "اقترح خطة للسفر",
        "أعد صياغة الفقرة دي",
        "محتاج إعادة صياغة للفقرة دي",
    ],
)
def test_moderate_tasks_in_arabic(text: str) -> None:
    result = classify(text)

    assert (result.level, result.score) == (MEDIUM, 0.35)
    assert result.signals == ("moderate_intent_ar",)


def test_json_output_of_a_moderate_task() -> None:
    result = classify(
        "Extract structured data from this invoice", response_format={"type": "json_object"}
    )

    assert (result.level, result.score) == (MEDIUM, 0.5)
    assert result.signals == ("json_object_output", "moderate_intent_en")


@pytest.mark.parametrize(
    ("text", "signals", "language"),
    [
        (
            "صمم بنية معمارية لنظام دفع إلكتروني وقارن بين Kafka و RabbitMQ",
            ("architectural_intent_ar", "comparative_intent_ar"),
            "mixed",
        ),
        (
            "Design a payment system and compare Kafka vs RabbitMQ",
            ("architectural_intent_en", "comparative_intent_en"),
            "en",
        ),
        (
            f"Debug this:\n{SNIPPET}\n{PYTHON_TRACE}",
            ("code_block", "stack_trace", "complex_intent_en"),
            "en",
        ),
        (
            f"Why does this crash? Please refactor it.\n{JS_TRACE}\nconst x = {{}};\n"
            "function getUser(id) { return users[id].id; }",
            ("code_block", "stack_trace", "complex_intent_en"),
            "en",
        ),
        (
            f"اعمل ريفيو وحلل المشكلة في الكود ده\n{LONG_CODE}",
            ("input_length_medium", "code_block", "complex_intent_ar"),
            "en",
        ),
        (
            f"اعمل ريفيو وحلل المشكلة في الكود ده\n{SNIPPET}\n{PYTHON_TRACE}",
            ("code_block", "stack_trace", "complex_intent_ar"),
            "mixed",
        ),
        (
            "Summarize this contract:\n" + "The supplier delivers the goods on time. " * 300,
            ("input_length_very_large", "moderate_intent_en"),
            "en",
        ),
        (
            "لخص العقد التالي:\n" + "يلتزم المورد بتسليم البضائع في الموعد. " * 200,
            ("input_length_very_large", "moderate_intent_ar"),
            "ar",
        ),
    ],
)
def test_complex_prompts(text: str, signals: tuple[str, ...], language: str) -> None:
    result = classify(text)

    assert result.level is COMPLEX
    assert result.signals == signals
    assert result.language == language


def test_deep_tool_call_loop_with_a_schema_is_complex() -> None:
    call = {"role": "assistant", "tool_calls": [TOOL_CALL]}
    reply = {"role": "tool", "content": "31 degrees", "tool_call_id": "call_1"}

    result = classify(
        "Plan my day",
        *(call, reply) * 3,
        tools=[WEATHER_TOOL],
        response_format=JSON_SCHEMA,
    )

    assert (result.level, result.score) == (COMPLEX, 0.9)
    assert result.signals == (
        "multi_turn_deep",
        "tools_present",
        "tool_call_loop",
        "json_schema_output",
    )


@pytest.mark.parametrize("effort", ["high", "xhigh"])
def test_high_reasoning_effort_is_complex(effort: str) -> None:
    # Not even a greeting lowers the score, because the client has asked for it.
    result = classify("Hi", reasoning_effort=effort)

    assert (result.level, result.score) == (COMPLEX, 0.7)
    assert result.signals == ("explicit_reasoning_high",)


# Scores of single signals


@pytest.mark.parametrize(
    ("fields", "score", "signals"),
    [
        ({}, 0.0, ()),
        ({"tools": []}, 0.0, ()),
        ({"tools": [WEATHER_TOOL]}, 0.25, ("tools_present",)),
        ({"response_format": {"type": "text"}}, 0.0, ()),
        ({"response_format": {"type": "json_object"}}, 0.15, ("json_object_output",)),
        ({"response_format": JSON_SCHEMA}, 0.25, ("json_schema_output",)),
        ({"reasoning_effort": "medium"}, 0.35, ("explicit_reasoning_medium",)),
        ({"reasoning_effort": "low"}, 0.0, ("explicit_reasoning_low",)),
        ({"max_tokens": 1999}, 0.0, ()),
        ({"max_tokens": 2000}, 0.15, ("large_output_budget",)),
        ({"max_completion_tokens": 2000}, 0.15, ("large_output_budget",)),
        ({"max_completion_tokens": 100, "max_tokens": 4000}, 0.0, ()),
    ],
)
def test_request_fields(fields: dict[str, Any], score: float, signals: tuple[str, ...]) -> None:
    result = classify("Blue", **fields)

    assert (result.score, result.signals) == (score, signals)


@pytest.mark.parametrize("effort", ["none", "minimal", "low"])
def test_low_reasoning_effort_lowers_the_score(effort: str) -> None:
    result = classify("Summarize this", reasoning_effort=effort)

    assert result.score == 0.25
    assert result.signals == ("explicit_reasoning_low", "moderate_intent_en")


@pytest.mark.parametrize(
    ("tokens", "score", "signals"),
    [
        (249, 0.0, ()),
        (250, 0.15, ("input_length_medium",)),
        (999, 0.15, ("input_length_medium",)),
        (1000, 0.3, ("input_length_large",)),
        (2999, 0.3, ("input_length_large",)),
        (3000, 0.45, ("input_length_very_large",)),
    ],
)
def test_input_length(tokens: int, score: float, signals: tuple[str, ...]) -> None:
    # Seven tokens belong to the format of the messages.
    result = classify("abc " * (tokens - 7))

    assert result.estimated_input_tokens == tokens
    assert (result.score, result.signals) == (score, signals)


@pytest.mark.parametrize(
    ("turns", "score", "signals"),
    [
        (3, 0.0, ()),
        (4, 0.08, ("multi_turn_moderate",)),
        (5, 0.08, ("multi_turn_moderate",)),
        (6, 0.15, ("multi_turn_deep",)),
    ],
)
def test_conversation_depth(turns: int, score: float, signals: tuple[str, ...]) -> None:
    messages = [user("Blue") if turn % 2 else assistant() for turn in range(turns)]

    # System messages are no turns.
    result = classify(system("Be brief"), *messages)

    assert (result.score, result.signals) == (score, signals)


@pytest.mark.parametrize(
    "messages",
    [
        ["Cairo", {"role": "tool", "content": "31", "tool_call_id": "call_1"}],
        ["Cairo", {"role": "assistant", "tool_calls": [TOOL_CALL]}],
    ],
)
def test_tool_calls_in_the_history(messages: list[Any]) -> None:
    result = classify(*messages)

    assert (result.score, result.signals) == (0.25, ("tool_call_loop",))


@pytest.mark.parametrize(
    "text",
    [
        "```\nx\n```",
        "why does def total(items) fail",
        "async def load(x):",
        "class Order(Base):",
        "class Order extends Model {",
        "function add(a, b) { return a + b }",
        "const f = function(a) { return a }",
        "SELECT id, name\nFROM users",
        "select * from users",
        "CREATE TABLE users (id int)",
        "create table users (id int)",
        "import { useState } from 'react'",
        "from os import path",
        "#include <stdio.h>",
    ],
)
def test_code(text: str) -> None:
    result = classify(text)

    assert (result.score, result.signals) == (0.25, ("code_block",))


@pytest.mark.parametrize(
    "text",
    [
        "Select a color from the list",
        "What class should I take?",
        "I need an important letter from you",
        "The function (see above) of a heart",
        "He is from Cairo",
        "Create table decorations",
        "My first class (of three) is over",
    ],
)
def test_prose_is_not_code(text: str) -> None:
    assert "code_block" not in classify(text).signals


@pytest.mark.parametrize(
    "text",
    [
        PYTHON_TRACE,
        'File "app.py", line 12, in run',
        JS_TRACE,
        "at com.shop.Cart.add(Cart.java:42)",
        "  at Shop.Cart.Add() in C:\\shop\\Cart.cs:line 42",
        "ValueError: bad input on line 7",
        "IllegalStateException: closed\nsee Cart.java:42",
        "عندي TypeError: x is undefined في السطر 42",
    ],
)
def test_stack_traces(text: str) -> None:
    result = classify(text)

    assert (result.score, result.signals) == (0.25, ("stack_trace",))


@pytest.mark.parametrize(
    "text", ["We meet\nat 10:30", "Error: no paper", "See line 7", "at the office"]
)
def test_prose_is_no_stack_trace(text: str) -> None:
    assert classify(text).signals == ()


@pytest.mark.parametrize(
    "text",
    [
        r"\frac{1}{2}",
        r"\sum_{i=1}^n i",
        r"\int x^2",
        "$$x^2 + 1$$",
        "$$\nx = 1\n$$",
        r"\int_0^1 x",
        r"\begin{equation} x",
        "dy/dx = 2y",
        "d²y/dx² + y = 0",
        "∀x ∃y",
        "احسب ∫ x",
    ],
)
def test_math(text: str) -> None:
    result = classify(text)

    assert (result.score, result.signals) == (0.2, ("math_or_formula",))


@pytest.mark.parametrize("text", ["It costs $$ or $$$", r"C:\integration", "and/or", "mm/dd/yyyy"])
def test_other_symbols_are_no_math(text: str) -> None:
    assert classify(text).signals == ()


@pytest.mark.parametrize(
    "text",
    [
        "1. cats\n2. dogs\n3. birds",
        "1) cats\n2) dogs\n3) birds",
        "- cats\n* dogs\n• birds",
        "١- قطط\n٢- كلاب\n٣- طيور",
        "1-قطط\n2-كلاب\n3-طيور",
        "Is it red? Is it blue? Is it big?",
        "هل هو أحمر؟ هل هو أزرق؟ هل هو كبير؟",
        "هل هو أحمر ؟ هل هو أزرق ؟ هل هو كبير ؟",
        'Is it "red"? Is it blue?! (Is it big?)',
    ],
)
def test_several_tasks(text: str) -> None:
    result = classify(text)

    assert (result.score, result.signals) == (0.15, ("multi_part_prompt",))


@pytest.mark.parametrize(
    "text",
    [
        "1. cats\n2. dogs",
        "1.5\n2.5\n3.5",
        "Is it red? Is it blue?",
        "Really? Really? Really?",
        "Really???",
        "http://x.test/?a=1 http://x.test/?b=1 http://x.test/?c=1",
        "VALUES (?, ?, ?)\nLIMIT ?",
        "{ a?: string; b?: string; c?: string }",
        "x ? 1 : y ? 2 : z ? 3 : 4",
    ],
)
def test_single_tasks(text: str) -> None:
    assert classify(text).signals == ()


# Intents


@pytest.mark.parametrize(
    "text",
    [
        "Help me with a system design",
        "Review the architecture",
        "Design us a fast data pipeline",
        "Build a distributed system",
        "Do a security audit",
        "Create a threat model",
        "Give a mathematical proof",
        "Prove that there are infinitely many primes",
        "Find the root cause",
        "Do a root-cause analysis",
        "Prepare a migration plan",
        "Help with capacity planning",
        "Is there a concurrency problem",
        "Avoid the race condition",
    ],
)
def test_architectural_intent_in_english(text: str) -> None:
    result = classify(text)

    assert (result.level, result.score) == (MEDIUM, 0.45)
    assert result.signals == ("architectural_intent_en",)


@pytest.mark.parametrize(
    "text",
    [
        "محتاج تصميم نظام للحجز",
        "تصميم الأنظمة الكبيرة",
        "راجع البنية المعمارية",
        "عايز رأيك بالمعمارية دي",
        "مراجعة أمنية للتطبيق",
        "فيه ثغرة أمنية هنا",
        "ابحث عن الثغرات الأمنية",
        "تحليل عميق للسوق",
        "إيه السبب الجذري للعطل",
        "أثبت رياضيًا صحة الكلام ده",
        "أثبت أن العدد أولي",
        "برهن على صحة النظرية",
        "خطة ترحيل للسيرفر",
        "طريقة توزيع الأحمال",
        "صمم نظامًا للدفع",
        "صمملي نظام حجز",
        "صمم لشركتنا نظام حجز",
        "وصمم بنية للمشروع",
    ],
)
def test_architectural_intent_in_arabic(text: str) -> None:
    result = classify(text)

    assert (result.level, result.score) == (MEDIUM, 0.45)
    assert result.signals == ("architectural_intent_ar",)


@pytest.mark.parametrize(
    ("text", "signal"),
    [
        ("List the trade-offs", "comparative_intent_en"),
        ("List the tradeoffs", "comparative_intent_en"),
        ("Compare and contrast cats and dogs", "comparative_intent_en"),
        ("Pros and cons of remote work", "comparative_intent_en"),
        ("Run a benchmark", "comparative_intent_en"),
        ("PostgreSQL vs MongoDB", "comparative_intent_en"),
        ("REST or GraphQL versus gRPC", "comparative_intent_en"),
        ("قارن بين القاهرة والإسكندرية", "comparative_intent_ar"),
        ("عايز مقارنة بين عربيتين", "comparative_intent_ar"),
        ("اكتب المميزات والعيوب", "comparative_intent_ar"),
        ("الفرق بين TCP و UDP", "comparative_intent_ar"),
        ("الفرق بين Kafka وRabbitMQ", "comparative_intent_ar"),
        ("عايز اعرف الفرق بين القط والكلب", "comparative_intent_ar"),
    ],
)
def test_comparative_intent(text: str, signal: str) -> None:
    result = classify(text)

    assert (result.score, result.signals) == (0.25, (signal,))


@pytest.mark.parametrize("text", ["Egypt vs Morocco, who won", "الفرق بين القط والكلب"])
def test_everyday_comparisons_do_not_count(text: str) -> None:
    assert classify(text).signals == ()


@pytest.mark.parametrize(
    "text",
    [
        "Help me debug it",
        "Refactor my module",
        "Optimize the performance",
        "Optimise this slow query",
        "I need SQL optimization",
        "Do a code review",
        "Review my Python code",
        "Fix this bug",
        "There is a memory leak",
        "Explain the deadlock",
        "Write a complete implementation",
    ],
)
def test_engineering_intent_in_english(text: str) -> None:
    result = classify(text)

    assert (result.level, result.score) == (MEDIUM, 0.35)
    assert result.signals == ("complex_intent_en",)


@pytest.mark.parametrize(
    "text",
    [
        "محتاج ديباج للمشروع",
        "اعمل ريفيو للمشروع",
        "ممكن تعمل لي ريفيو؟",
        "مراجعة كود المشروع",
        "عندي مشكلة في الكود",
        "صحح الكود ده",
        "حسّن الأداء هنا",
        "محتاج تحسين الأداء",
        "اكتب كود كامل للمشروع",
        "اكتب لي كودًا كاملًا",
        "خوارزمية الترتيب",
        "حلل الكود ده",
        "وحلل البيانات دي",
    ],
)
def test_engineering_intent_in_arabic(text: str) -> None:
    result = classify(text)

    assert (result.level, result.score) == (MEDIUM, 0.35)
    assert result.signals == ("complex_intent_ar",)


@pytest.mark.parametrize(
    "text",
    [
        # Words that only look like the ones of a task.
        "ازاي انضف الحلل؟",
        "كم مدة تحلل البلاستيك",
        "صيغة الماء الكيميائية",
        "الملخص جاهز",
        "He is an architect",
        "The debugger is open",
        "I like drafts",
    ],
)
def test_similar_words_are_not_matched(text: str) -> None:
    assert classify(text).signals == ()


def test_intent_score_is_capped() -> None:
    result = classify("Design a system, compare the options, and refactor my module")

    assert result.score == 0.7
    assert result.signals == (
        "architectural_intent_en",
        "comparative_intent_en",
        "complex_intent_en",
    )


def test_bilingual_prompts_do_not_count_twice() -> None:
    result = classify("Explain the architecture, يعني المعمارية")

    assert result.score == 0.45
    assert result.signals == ("architectural_intent_en", "architectural_intent_ar")


def test_moderate_tasks_do_not_add_to_higher_intents() -> None:
    result = classify("Summarize the root cause")

    assert (result.score, result.signals) == (0.45, ("architectural_intent_en",))


def test_only_short_questions_about_a_word_are_definitions() -> None:
    result = classify("What is the best way to summarize a long book?")

    assert (result.score, result.signals) == (0.35, ("moderate_intent_en",))


# Parts of the conversation


def test_intents_are_only_read_from_the_latest_message() -> None:
    result = classify("Design a system\n1. a\n2. b\n3. c", assistant(), "Blue")

    assert (result.score, result.signals) == (0.0, ())


def test_code_from_earlier_messages_still_counts() -> None:
    result = classify(f"{SNIPPET}\n{PYTHON_TRACE}", assistant(), "And now?")

    assert (result.score, result.signals) == (0.5, ("code_block", "stack_trace"))


def test_thanks_after_a_hard_question_is_simple() -> None:
    conversation = (f"{SNIPPET}\n{PYTHON_TRACE}", assistant())

    result = classify(*conversation * 4, "شكرا")

    assert (result.level, result.score) == (SIMPLE, 0.05)
    assert result.signals == ("input_length_medium", "multi_turn_deep", "simple_greeting")


def test_simple_signals_lower_the_score() -> None:
    # A long system prompt and a deep conversation: 0.18 + 0.15 + 0.15.
    history = (system("abc " * 596), *("Blue", assistant()) * 3)

    assert classify(*history, "Red").score == 0.48
    assert classify(*history, "Thanks").score == 0.23
    assert classify(*history, "What is red?").score == 0.33


@pytest.mark.parametrize(
    "fields",
    [{"tools": [WEATHER_TOOL]}, {"response_format": JSON_SCHEMA}, {"reasoning_effort": "high"}],
)
@pytest.mark.parametrize("text", ["Thanks", "What is red?"])
def test_demanding_requests_are_not_lowered(text: str, fields: dict[str, Any]) -> None:
    signals = classify(text, **fields).signals

    assert not {"simple_greeting", "simple_factoid_or_translate"} & set(signals)


@pytest.mark.parametrize(
    "text",
    [
        "What is a race condition?",
        "ما هي الخوارزمية؟",
        f"What is this?\n{SNIPPET}",
        "What is this?\nValueError: x, line 7",
        "What is the best way to summarize a long book?",
        "What is " + "very " * 31 + "red?",
    ],
)
def test_short_questions_are_not_always_factoids(text: str) -> None:
    assert "simple_factoid_or_translate" not in classify(text).signals


@pytest.mark.parametrize(("words", "is_greeting"), [(16, True), (17, False)])
def test_length_of_a_greeting(words: int, is_greeting: bool) -> None:
    # Each "hey " has one token, and the message has four more.
    assert (classify("hey " * words).signals == ("simple_greeting",)) is is_greeting


@pytest.mark.parametrize(("words", "is_factoid"), [(34, True), (35, False)])
def test_length_of_a_factoid(words: int, is_factoid: bool) -> None:
    # Two tokens, one for each word, and four for the message.
    text = "define a" + " abc" * words

    signals = classify(text).signals

    assert (signals == ("simple_factoid_or_translate",)) is is_factoid


def test_language_is_detected_from_all_user_messages() -> None:
    assert classify("مرحبا بك يا صديقي", assistant("x" * 99), "OK").language == "ar"


@pytest.mark.parametrize("messages", [[system("مرحبا")], [system("مرحبا"), user(" \n")]])
def test_language_without_any_user_text(messages: list[dict[str, Any]]) -> None:
    result = classify(*messages)

    assert result.language == "ar"
    assert result.level is SIMPLE


# Long and unusual input


def test_long_messages_are_searched_at_both_ends() -> None:
    filler = "abc " * 5_000

    assert "moderate_intent_en" in classify(f"Summarize this: {filler}").signals
    assert "moderate_intent_en" in classify(f"{filler} Summarize this.").signals
    assert "moderate_intent_en" not in classify(f"{filler} Summarize this. {filler}").signals


def test_every_part_of_a_long_message_counts_as_length() -> None:
    assert classify("abc " * 20_000).estimated_input_tokens == 20_007


def test_signals_never_contain_text_of_the_request() -> None:
    sentinel = "TOP_SECRET_SENTINEL_XYZ"
    tool = {"type": "function", "function": {"name": sentinel, "description": sentinel}}
    prompt = (
        f"Design a {sentinel} system, صمم نظام {sentinel}, compare {sentinel} and debug "
        f"{sentinel}:\n```{sentinel}```\nValueError: {sentinel} line 7\n"
        f"1. {sentinel}\n2. {sentinel}\n3. {sentinel}\n$${sentinel}$$"
    )

    result = classify(
        system(f"{sentinel} " * 200),
        *(prompt, assistant(sentinel)) * 3,
        {"role": "assistant", "tool_calls": [TOOL_CALL]},
        prompt,
        tools=[tool],
        response_format={"type": "json_schema", "json_schema": {"name": sentinel}},
        reasoning_effort="high",
        max_tokens=4000,
    )

    assert len(result.signals) == 16
    assert result.score == 1.0
    assert sentinel.lower() not in repr(result).lower()
    assert all(signal.isascii() and signal.islower() for signal in result.signals)


def test_any_text_can_be_classified() -> None:
    generator = random.Random(9)
    alphabet = [
        *"aZ09 \n\t.?!؟{}`$\\-_",
        "\x00",
        "م",
        "ة",
        "\u064b",
        "漢",
        "🎉",
        "\u200f",
        "\ud800",
    ]

    for _ in range(300):
        text = "".join(generator.choices(alphabet, k=generator.randint(1, 60)))
        result = classify(system(text), text, assistant(text), text)
        assert 0.0 <= result.score <= 1.0
        json.dumps([result.score, result.level, result.signals, result.language])


def milliseconds(request: ChatCompletionRequest, runs: int) -> float:
    """Return the average time of a classification."""
    classifier = PromptComplexityClassifier()
    started_at = time.perf_counter()
    for _ in range(runs):
        classifier.classify(request)
    return (time.perf_counter() - started_at) * 1000 / runs


def test_typical_prompts_are_classified_quickly() -> None:
    request = ChatCompletionRequest.model_validate(
        {
            "messages": [
                system(SYSTEM_PROMPT),
                user(f"اعمل ريفيو وحلل المشكلة في الكود ده\n{SNIPPET}\n{PYTHON_TRACE}"),
            ],
            "tools": [WEATHER_TOOL],
        }
    )

    assert milliseconds(request, runs=100) < 2


def fastest_run(pattern: str) -> float:
    """Return the milliseconds for 100,000 characters in the fastest of several runs.

    Anything else that the machine does can only make a run slower.
    """
    content = (pattern * (100_000 // len(pattern) + 1))[:100_000]
    request = ChatCompletionRequest.model_validate({"messages": [user(content)]})
    return min(milliseconds(request, runs=1) for _ in range(5))


def test_long_bilingual_prompts_are_classified_quickly() -> None:
    assert fastest_run("صمم نظام design a system compare vs ") < 50


@pytest.mark.parametrize(
    "pattern",
    [
        "اكتب ",
        "write a ",
        "SELECT ",
        "Error: ",
        "\n",
        "\n \t",
        "\nat a.b:1x",
        "a",
        "و ",
        "? ",
        "$$a$",
        "1",
    ],
)
def test_no_text_makes_the_classifier_slow(pattern: str) -> None:
    # These take up to 30 ms. A search that starts over at every character would take seconds.
    assert fastest_run(pattern) < 250


# Settings


@pytest.mark.parametrize(
    ("score", "level"),
    [(0.24, SIMPLE), (0.25, SIMPLE), (0.26, MEDIUM), (0.45, MEDIUM), (0.46, COMPLEX)],
)
def test_levels_include_their_highest_score(
    monkeypatch: pytest.MonkeyPatch, score: float, level: ComplexityLevel
) -> None:
    classifier = PromptComplexityClassifier(simple_max_score=0.25, medium_max_score=0.45)

    assert classifier._level(score) is level


def test_scores_are_compared_without_rounding_errors() -> None:
    # 0.1 + 0.2 is slightly more than 0.3.
    result = classify(system("abc " * 146), "∀x ∃y")

    assert result.signals == ("complex_system_prompt", "math_or_formula")
    assert (result.score, result.level) == (0.3, SIMPLE)


def test_application_uses_the_configured_scores(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COMPLEXITY_SIMPLE_MAX_SCORE", "0.1")
    monkeypatch.setenv("COMPLEXITY_MEDIUM_MAX_SCORE", "0.2")
    request = ChatCompletionRequest.model_validate({"messages": [user("∀x ∃y")]})

    assert create_app().state.complexity_classifier.classify(request).level is MEDIUM
    request = request.model_copy(update={"reasoning_effort": "medium"})
    assert create_app().state.complexity_classifier.classify(request).level is COMPLEX


def test_default_scores() -> None:
    settings = Settings()

    assert settings.complexity_simple_max_score == 0.30
    assert settings.complexity_medium_max_score == 0.65


@pytest.mark.parametrize(
    ("simple", "medium"),
    [
        ("0", "0.65"),
        ("-0.1", "0.65"),
        ("0.3", "1"),
        ("0.3", "1.5"),
        ("0.5", "0.5"),
        ("0.7", "0.65"),
        ("0.7", None),
        (None, "0.2"),
        ("nan", None),
        (None, "nan"),
    ],
)
def test_invalid_scores_are_rejected_without_showing_keys(
    monkeypatch: pytest.MonkeyPatch, simple: str | None, medium: str | None
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "openai-test-key")
    for name, value in (("SIMPLE", simple), ("MEDIUM", medium)):
        if value is not None:
            monkeypatch.setenv(f"COMPLEXITY_{name}_MAX_SCORE", value)

    with pytest.raises(ValidationError, match="complexity_") as exc_info:
        Settings()
    assert "test-key" not in str(exc_info.value)
