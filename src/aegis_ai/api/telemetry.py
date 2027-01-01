from typing import Any

from aegis_ai.schemas import Usage


def usage_context(usage: Usage | None) -> dict[str, Any]:
    """Return what to log about the tokens of a completion, which is nothing if they are unknown."""
    if usage is None:
        return {}
    return {
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens,
        "cached_tokens": usage.cached_tokens,
    }
