"""Estimate offline how demanding a request is, in English and Arabic.

The result never contains any text of the request: signals are fixed codes. Searches only read a
limited part of the prompt, and no pattern has nested repetitions, so that no prompt can make the
classifier slow. Only the tokens are counted over the whole request.
"""

import re
from dataclasses import dataclass
from enum import StrEnum

from aegis_ai.routing.tokenizer import (
    Language,
    TokenEstimate,
    detect_language,
    estimate_request_tokens,
    normalize_arabic,
)
from aegis_ai.schemas import ChatCompletionRequest, ChatMessage

# Longer texts are only read at their start and end, where instructions usually are.
SCAN_LIMIT = 12_000
SCAN_HEAD = 8_000
SCAN_TAIL = 4_000

INTENT_WEIGHTS = {
    "architectural_intent": 0.45,
    "comparative_intent": 0.25,
    "complex_intent": 0.35,
}
MODERATE_INTENT_WEIGHT = 0.35
# Keeps a prompt that touches several categories from being rated by its vocabulary alone.
MAX_INTENT_SCORE = 0.70

GREETING_MAX_TOKENS = 20
FACTOID_MAX_TOKENS = 40
# Questions about the meaning of a word, such as "what is a summary", are at most this long.
DEFINITION_MAX_WORDS = 6

# With one of these signals, even a short message is not a simple one.
_DEMANDING_SIGNALS = frozenset(
    {
        "tools_present",
        "tool_call_loop",
        "json_schema_output",
        "explicit_reasoning_high",
        "code_block",
        "stack_trace",
        "architectural_intent_en",
        "architectural_intent_ar",
        "complex_intent_en",
        "complex_intent_ar",
    }
)
_MODERATE_SIGNALS = frozenset({"moderate_intent_en", "moderate_intent_ar"})


class ComplexityLevel(StrEnum):
    SIMPLE = "simple"
    MEDIUM = "medium"
    COMPLEX = "complex"


@dataclass(frozen=True)
class ComplexityResult:
    level: ComplexityLevel
    # Between 0 and 1.
    score: float
    estimated_input_tokens: int
    # Codes of the rules that applied, never text from the prompt.
    signals: tuple[str, ...]
    language: Language


def _english(*phrases: str) -> re.Pattern[str]:
    return re.compile(rf"\b(?:{'|'.join(phrases)})\b")


def _arabic(*, phrases: tuple[str, ...], requests: tuple[str, ...] = ()) -> re.Pattern[str]:
    """Match phrases, and requests that start with a verb, in normalized Arabic text.

    Conjunctions, prepositions, the article, and "for me" are written as a part of the word. In
    requests, a few words may stand between the verb and its object.
    """

    def nouns(text: str) -> str:
        return text.replace(" ", "ا? (?:ال)?") + "ا?"

    # The prefixes are shared by all phrases, which keeps the search fast.
    options = [rf"[بكل]?ل?(?:ال)?(?:{'|'.join(map(nouns, phrases))})"]
    for request in requests:
        verb, _, rest = request.partition(" ")
        option = verb + r"(?:ي| ?ل(?:ي|نا))?"
        if rest:
            option += r" (?:[^.?!؟]{0,40} )??(?:ال)?" + nouns(rest)
        options.append(option)
    return re.compile(rf"(?<!\w)[وف]?(?:{'|'.join(options)})(?!\w)")


# These patterns are applied to text in lower case with single spaces, see normalize_arabic.
_ARCHITECTURAL_EN = _english(
    r"system design",
    r"architectur(?:e|es|al)",
    r"distributed systems?",
    r"design (?:me |us )?(?:an?|the|our|my) [^.?!]{0,60}?\b(?:systems?|platform|pipeline"
    r"|microservices?|infrastructure|backend|database|schema|api)",
    r"security audits?",
    r"threat model(?:s|ing)?",
    r"mathematical proofs?",
    r"prove (?:that|mathematically)",
    r"root[- ]cause",
    r"migration plans?",
    r"capacity planning",
    r"concurrency",
    r"race conditions?",
)
_ARCHITECTURAL_AR = _arabic(
    phrases=(
        "تصميم نظام",
        "تصميم انظمه",
        "معماريه",
        "مراجعه امنيه",
        "ثغره امنيه",
        "ثغرات امنيه",
        "تحليل عميق",
        "سبب جذري",
        "خطه ترحيل",
        "توزيع احمال",
        "اثبت ان",
    ),
    requests=("ت?صمم نظام", "ت?صمم بنيه", "[ات]ثبت رياضيا", "ت?برهن"),
)
_COMPARATIVE_EN = _english(
    r"trade[- ]?offs?",
    r"compare",
    r"comparison (?:of|between)",
    r"pros and cons",
    r"benchmark(?:s|ing)?",
)
_COMPARATIVE_AR = _arabic(
    phrases=("مقارنه بين", "مميزات و(?:ال)?عيوب", "مزايا و(?:ال)?عيوب"),
    requests=("ت?قارن بين",),
)
# These also appear in everyday questions, so they only count under further conditions.
_VERSUS = _english(r"vs", r"versus")
_DIFFERENCE_AR = _arabic(phrases=("فرق بين",))
_TECHNICAL_TERM = re.compile(
    r"\b(?:api|restful|graphql|grpc|https?|tcp|udp|websockets?|(?:my|no)?sql|postgres(?:ql)?"
    r"|mongo(?:db)?|redis|kafka|rabbitmq|docker|kubernetes|aws|azure|gcp|serverless|microservices?"
    r"|monolith(?:ic)?|databases?|servers?|cloud|frameworks?|python|java(?:script)?|typescript"
    r"|golang|rust|react|angular|vue|django|fastapi|flask|linux|algorithms?|architectures?"
    r"|threads?|cach(?:e|ing)|llms?|[cg]pus?)\b"
    r"|(?<!\w)(?:قاعده بيانات|قواعد بيانات|سيرفر|خادم|خوادم|برمجه|خوارزمي(?:ه|ات)|معماريه)(?!\w)"
)
_ENGINEERING_EN = _english(
    r"debug(?:ging)?",
    r"refactor(?:ing)?",
    r"optimi[sz](?:e|ing) [^.?!]{0,40}?\b(?:performance|quer(?:y|ies)|sql|code|latency)",
    r"(?:performance|sql|query) (?:optimi[sz]ation|tuning)",
    r"code review",
    r"review [^.?!]{0,30}?\b(?:code|pull request|function|script)",
    r"fix [^.?!]{0,30}?\b(?:bugs?|code|crash)",
    r"memory leaks?",
    r"deadlocks?",
    r"write [^.?!]{0,40}?\bimplementation",
)
_ENGINEERING_AR = _arabic(
    phrases=(
        "ديباج",
        "مراجعه كود",
        "مشكله في كود",
        "تحسين اداء",
        "خوارزميه",
        "خوارزميات",
    ),
    requests=("[ات]عمل ريفيو", "ت?صحح كود", "ت?حسن اداء", "[ات]كتب كود كامل", "حلل"),
)
_MODERATE_EN = _english(
    r"summari[sz](?:e|ing)",
    r"write (?:me |us )?(?:an?|the|my|our|this) [^.?!]{0,60}?\b(?:e-?mail|report|article|essay"
    r"|letter|proposal)",
    r"draft(?:ing)?",
    r"step[- ]by[- ]step",
    r"explain (?:how|in detail)",
    r"(?:generate|write|create|add) [^.?!]{0,30}?\bunit tests?",
    r"extract [^.?!]{0,40}?\b(?:structured|data|fields|entities|information)",
    r"rewrite",
    r"rephrase",
    # Without an article, it is a statement in SQL.
    r"create (?:me |us )?(?:an?|the|this) [^.?!]{0,30}?\btable",
    r"outline",
)
_MODERATE_AR = _arabic(
    phrases=("تلخيص", "اعاده صياغه"),
    requests=(
        "ت?لخص",
        "[ات]عي?د صياغه",
        "[ات]كتب ايميل",
        "[ات]كتب تقرير",
        "[ات]كتب مقال",
        "[ات]كتب مقاله",
        "[ات]شرح بالتفصيل",
        "[ات]شرح خطوه بخطوه",
        "[ات]شرح ازاي",
        "صيغ",
        "[ات]ستخرج",
        "[ات]عمل جدول",
        "[ات]قترح خطه",
    ),
)
_FACTOID = re.compile(
    r"\b(?:translate|define|capital of|what(?: is|['’]?s| does)|who (?:is|was)|when (?:is|was))\b"
    r"|(?<!\w)(?:ترجم(?:ه|لي)?|عاصمه|يعني ايه|ما ه[وي]|ما معني)(?!\w)"
)
_GREETING_WORDS = frozenset(
    "hi hello hey there good morning afternoon evening how are you thanks thank so much ok okay "
    "great cool bye "
    "اهلا وسهلا مرحبا هاي سلام السلام عليكم وعليكم ورحمه الله وبركاته صباح مساء الخير النور ازيك "
    "ازيكم عامل عاملين ايه اخبارك كيف حالك شكرا جزيلا تمام اوك اوكي".split()
)
_WORD = re.compile(r"\w+")

# These patterns are applied to the original text, because lines and capitals matter.
_CODE = re.compile(
    r"```"
    r"|\bdef \w{1,80}\("
    r"|\bclass [A-Z]\w{0,80} ?(?:[:({]|extends\b|implements\b)"
    r"|\bfunction ?\w{0,80}\([^)\n]{0,200}\) ?\{"
    r"|\bSELECT\b[^;]{1,200}?\bFROM\b"
    r"|\b[Ss]elect \* from\b"
    r"|\bCREATE TABLE\b|\bcreate table [\w.]{1,80} ?\("
    r"|^[ \t]*import [^;\n]{1,200}? from ['\"]"
    r"|^[ \t]*from [\w.]{1,100} import \w"
    r"|^[ \t]*#include ?[<\"]",
    re.MULTILINE,
)
_STACK_TRACE = re.compile(
    r"Traceback \(most recent call last\)"
    r"|^[ \t]*File \"[^\"\n]{1,300}\", line \d"
    # Frames of Java, JavaScript, and .NET, such as "at run (app.js:10:5)".
    r"|^[ \t]*at [^\n]{1,300}\.\w{1,10}:(?:line )?\d+(?::\d+)?\)?[ \t]*$",
    re.MULTILINE,
)
_ERROR_MESSAGE = re.compile(r"(?:Error|Exception):")
_LINE_REFERENCE = re.compile(r"\b[Ll]ine \d|(?:ال)?سطر \d|\.\w{1,5}:\d")
_MATH = re.compile(
    r"\\(?:frac|sum|int|prod|sqrt|lim|partial|nabla|infty|forall|exists)(?![a-zA-Z])"
    r"|\\begin\{(?:equation|align|matrix|pmatrix|bmatrix|cases)"
    r"|\$\$[^$]{0,200}?[\\^_=]"
    r"|\bd[²2]?[a-z]?/d[a-z](?![a-z])"
    r"|[∫∑∏∂∇∀∃√∴]"
)
# Arabic writers often leave out the space after the number, but 1.5 is not a list item.
_LIST_ITEM = re.compile(
    r"^[ \t]*(?:(?:\d{1,2}[.)-]|[-*•])[ \t]+\S|\d{1,2}[.)-][^\W\d_])", re.MULTILINE
)
# Other question marks are part of an address or of code, such as "LIMIT ?" or "name?: string".
_QUESTION_END = re.compile(r"(?:(?<=[\w\"”»])\?|؟)[?؟!]*(?=[\s\"”»)]|$)")


class _Tally:
    """The signals that were found, in order, and the sum of their weights."""

    def __init__(self) -> None:
        self.signals: list[str] = []
        self.score = 0.0

    def add(self, weight: float, *signals: str) -> None:
        self.signals += signals
        self.score += weight


class PromptComplexityClassifier:
    """Sorts requests into simple, medium, and complex ones with fixed rules.

    System messages count by their length only. Applications send the same long instructions with
    every request, so their words say nothing about what the user is asking for.
    """

    def __init__(self, simple_max_score: float = 0.30, medium_max_score: float = 0.65) -> None:
        self._simple_max_score = simple_max_score
        self._medium_max_score = medium_max_score

    def classify(self, request: ChatCompletionRequest) -> ComplexityResult:
        estimate = estimate_request_tokens(request)
        user_texts = [m.content for m in request.messages if m.role == "user"]
        latest = _scan_window(user_texts[-1]) if user_texts else ""
        normalized = normalize_arabic(latest)

        tally = _Tally()
        _add_length_signals(tally, estimate, request.messages)
        _add_request_signals(tally, request)
        is_greeting = _is_greeting(normalized, estimate.latest_user_tokens)
        # Code from earlier messages still matters for a follow-up question, but not for a "thanks".
        earlier = "" if is_greeting else _scan_window("\n".join(user_texts[:-1]))
        _add_structure_signals(tally, latest, earlier)
        _add_intent_signals(tally, normalized)
        _add_simple_signals(tally, normalized, estimate.latest_user_tokens, is_greeting)

        # Sums of decimal weights are not exact, so they are rounded before the comparison.
        score = round(min(max(tally.score, 0.0), 1.0), 4)
        return ComplexityResult(
            level=self._level(score),
            score=score,
            estimated_input_tokens=estimate.total_tokens,
            signals=tuple(tally.signals),
            language=_request_language(request.messages, user_texts),
        )

    def _level(self, score: float) -> ComplexityLevel:
        if score <= self._simple_max_score:
            return ComplexityLevel.SIMPLE
        if score <= self._medium_max_score:
            return ComplexityLevel.MEDIUM
        return ComplexityLevel.COMPLEX


def _scan_window(text: str) -> str:
    if len(text) <= SCAN_LIMIT:
        return text
    return f"{text[:SCAN_HEAD]}\n{text[-SCAN_TAIL:]}"


def _request_language(messages: list[ChatMessage], user_texts: list[str]) -> Language:
    text = "\n".join(user_texts)
    if not text.strip():
        text = "\n".join(message.content for message in messages)
    return detect_language(_scan_window(text))


def _add_length_signals(
    tally: _Tally, estimate: TokenEstimate, messages: list[ChatMessage]
) -> None:
    if estimate.total_tokens >= 3000:
        tally.add(0.45, "input_length_very_large")
    elif estimate.total_tokens >= 1000:
        tally.add(0.30, "input_length_large")
    elif estimate.total_tokens >= 250:
        tally.add(0.15, "input_length_medium")

    if estimate.system_tokens >= 600:
        tally.add(0.18, "complex_system_prompt")
    elif estimate.system_tokens >= 150:
        tally.add(0.10, "complex_system_prompt")

    turns = sum(message.role != "system" for message in messages)
    if turns >= 6:
        tally.add(0.15, "multi_turn_deep")
    elif turns >= 4:
        tally.add(0.08, "multi_turn_moderate")


def _add_request_signals(tally: _Tally, request: ChatCompletionRequest) -> None:
    if request.tools:
        tally.add(0.25, "tools_present")
    if any(message.role == "tool" or message.tool_calls for message in request.messages):
        tally.add(0.25, "tool_call_loop")

    output_format = (request.response_format or {}).get("type")
    if output_format == "json_schema":
        tally.add(0.25, "json_schema_output")
    elif output_format == "json_object":
        tally.add(0.15, "json_object_output")

    if request.reasoning_effort in ("high", "xhigh"):
        tally.add(0.70, "explicit_reasoning_high")
    elif request.reasoning_effort == "medium":
        tally.add(0.35, "explicit_reasoning_medium")
    elif request.reasoning_effort is not None:
        tally.add(-0.10, "explicit_reasoning_low")

    if (request.token_limit or 0) >= 2000:
        tally.add(0.15, "large_output_budget")


def _add_structure_signals(tally: _Tally, latest: str, earlier: str) -> None:
    if _CODE.search(latest) or _CODE.search(earlier):
        tally.add(0.25, "code_block")
    if _has_stack_trace(latest) or _has_stack_trace(earlier):
        tally.add(0.25, "stack_trace")
    if _MATH.search(latest):
        tally.add(0.20, "math_or_formula")
    if _has_many_parts(latest):
        tally.add(0.15, "multi_part_prompt")


def _has_stack_trace(text: str) -> bool:
    if _STACK_TRACE.search(text):
        return True
    return bool(_ERROR_MESSAGE.search(text) and _LINE_REFERENCE.search(text))


def _has_many_parts(text: str) -> bool:
    if len(_LIST_ITEM.findall(text)) >= 3:
        return True
    questions = (part.strip() for part in _QUESTION_END.split(text)[:-1])
    return len({question for question in questions if question}) >= 3


def _add_intent_signals(tally: _Tally, text: str) -> None:
    is_technical = _TECHNICAL_TERM.search(text) is not None
    word_count = text.count(" ") + 1
    arabic_text = "" if text.isascii() else text
    matches = {
        "architectural_intent_en": _ARCHITECTURAL_EN.search(text),
        "architectural_intent_ar": _ARCHITECTURAL_AR.search(arabic_text),
        "comparative_intent_en": _COMPARATIVE_EN.search(text)
        or (is_technical and _VERSUS.search(text)),
        "comparative_intent_ar": _COMPARATIVE_AR.search(arabic_text)
        or ((is_technical or word_count > 4) and _DIFFERENCE_AR.search(arabic_text)),
        "complex_intent_en": _ENGINEERING_EN.search(text),
        "complex_intent_ar": _ENGINEERING_AR.search(arabic_text),
    }
    if signals := [signal for signal, match in matches.items() if match]:
        # A category counts once, even if the prompt names it in both languages.
        categories = dict.fromkeys(signal.rpartition("_")[0] for signal in signals)
        score = sum(INTENT_WEIGHTS[category] for category in categories)
        tally.add(min(score, MAX_INTENT_SCORE), *signals)
        return

    if word_count <= DEFINITION_MAX_WORDS and _FACTOID.search(text):
        return
    moderate = {"moderate_intent_en": _MODERATE_EN, "moderate_intent_ar": _MODERATE_AR}
    if signals := [signal for signal, pattern in moderate.items() if pattern.search(text)]:
        tally.add(MODERATE_INTENT_WEIGHT, *signals)


def _is_greeting(text: str, tokens: int) -> bool:
    """Return whether the message is nothing but a greeting, a thank-you, or a confirmation."""
    if tokens > GREETING_MAX_TOKENS:
        return False
    words = _WORD.findall(text)
    return bool(words) and _GREETING_WORDS.issuperset(words)


def _add_simple_signals(tally: _Tally, text: str, tokens: int, is_greeting: bool) -> None:
    if not _DEMANDING_SIGNALS.isdisjoint(tally.signals):
        return
    if is_greeting:
        tally.add(-0.25, "simple_greeting")
    elif (
        tokens <= FACTOID_MAX_TOKENS
        and _MODERATE_SIGNALS.isdisjoint(tally.signals)
        and _FACTOID.search(text)
    ):
        tally.add(-0.15, "simple_factoid_or_translate")
