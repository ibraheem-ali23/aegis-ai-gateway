"""Token counts and language of a prompt, estimated offline from the characters alone."""

import json
import math
import string
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from aegis_ai.schemas import ChatCompletionRequest, ChatMessage

Language = Literal["en", "ar", "mixed", "other"]

# Tokenizers are built mostly from English text, so they split everything else into smaller pieces.
TEXT_CHARS_PER_TOKEN = 4.0
SYMBOL_CHARS_PER_TOKEN = 2.0
NON_ASCII_CHARS_PER_TOKEN = 1.8

# Tokens that the chat format adds around every message and in front of the reply.
TOKENS_PER_MESSAGE = 4
REPLY_PRIMING_TOKENS = 3

_SYMBOLS = string.punctuation.encode()

_ARABIC_BLOCKS = (
    range(0x0600, 0x0700),
    range(0x0750, 0x0780),
    range(0x08A0, 0x0900),
    range(0xFB50, 0xFE00),
    range(0xFE70, 0xFF00),
)
# The blocks also contain digits and punctuation.
_ARABIC_LETTERS = frozenset(
    char for block in _ARABIC_BLOCKS for char in map(chr, block) if char.isalpha()
)
_TATWEEL = 0x0640
_DIACRITICS = (*range(0x064B, 0x0660), 0x0670)
_ARABIC_SPELLING = str.maketrans("أإآٱةىؤئ", "ااااهيوي") | dict.fromkeys((_TATWEEL, *_DIACRITICS))


@dataclass(frozen=True)
class TokenEstimate:
    """Estimated input tokens of a request.

    The system messages, the latest user message, the history, and the tools do not overlap.
    Together with the tokens in front of the reply, they make up the total.
    """

    total_tokens: int
    system_tokens: int
    # All user messages, including the latest one.
    user_tokens: int
    latest_user_tokens: int
    # Everything in the conversation except for the system messages and the latest user message.
    history_tokens: int
    tools_tokens: int


def normalize_arabic(text: str) -> str:
    """Unify spellings that Arabic writers use interchangeably, so that words can be compared.

    Diacritics and elongations are removed. Latin letters become lower case, and every run of
    whitespace becomes one space.
    """
    return " ".join(text.translate(_ARABIC_SPELLING).lower().split())


def estimate_text_tokens(text: str) -> int:
    """Return about how many tokens the text has. The time grows linearly with its length."""
    if not text or text.isspace():
        return 0
    ascii_text = text.encode("ascii", "ignore")
    plain = len(ascii_text.translate(None, _SYMBOLS))
    symbols = len(ascii_text) - plain
    non_ascii = len(text) - len(ascii_text)
    return math.ceil(
        plain / TEXT_CHARS_PER_TOKEN
        + symbols / SYMBOL_CHARS_PER_TOKEN
        + non_ascii / NON_ASCII_CHARS_PER_TOKEN
    )


def estimate_messages_tokens(messages: Iterable[ChatMessage]) -> int:
    """Return about how many input tokens the messages have, without any tool definitions."""
    return sum(map(_estimate_message_tokens, messages)) + REPLY_PRIMING_TOKENS


def estimate_request_tokens(request: ChatCompletionRequest) -> TokenEstimate:
    """Return about how many input tokens the request has, and where they come from."""
    system = user = latest_user = other = 0
    for message in request.messages:
        tokens = _estimate_message_tokens(message)
        if message.role == "system":
            system += tokens
        elif message.role == "user":
            user += tokens
            latest_user = tokens
        else:
            other += tokens

    tools = 0
    if request.tools:
        definitions = json.dumps(request.tools, ensure_ascii=False, separators=(",", ":"))
        tools = estimate_text_tokens(definitions)
    return TokenEstimate(
        total_tokens=system + user + other + tools + REPLY_PRIMING_TOKENS,
        system_tokens=system,
        user_tokens=user,
        latest_user_tokens=latest_user,
        history_tokens=user - latest_user + other,
        tools_tokens=tools,
    )


def detect_language(text: str) -> Language:
    """Return the language of the text, judged by its letters.

    Latin letters without accents count as English. Digits, punctuation, and emojis do not count.
    """
    arabic = latin = total = 0
    for char, count in Counter(text).items():
        if not char.isalpha():
            continue
        total += count
        if char.isascii():
            latin += count
        elif char in _ARABIC_LETTERS:
            arabic += count
    if total == 0:
        return "other"

    minority = min(arabic, latin)
    share = minority / total
    if share >= 0.20 or (share >= 0.15 and minority >= 3):
        return "mixed"
    if arabic / total >= 0.5:
        return "ar"
    if latin / total >= 0.5:
        return "en"
    return "other"


def _estimate_message_tokens(message: ChatMessage) -> int:
    tokens = TOKENS_PER_MESSAGE + estimate_text_tokens(message.content)
    if message.name:
        tokens += estimate_text_tokens(message.name)
    for call in message.tool_calls or ():
        tokens += estimate_text_tokens(call.function.name)
        tokens += estimate_text_tokens(call.function.arguments)
    return tokens
