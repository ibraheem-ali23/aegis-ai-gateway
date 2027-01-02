from typing import Any

from aegis_ai.pricing import CostBreakdown
from aegis_ai.routing import ComplexityResult
from aegis_ai.schemas import Usage


def complexity_context(result: ComplexityResult) -> dict[str, Any]:
    """Return what to log about the complexity of a request. None of it is text from the prompt."""
    return {
        "complexity": result.level.value,
        "complexity_score": result.score,
        "complexity_language": result.language,
        "complexity_signals": list(result.signals),
        "estimated_input_tokens": result.estimated_input_tokens,
    }


def completion_context(usage: Usage | None, cost: CostBreakdown | None) -> dict[str, Any]:
    """Return what to log about the tokens and the cost of a completion, as far as it is known."""
    context: dict[str, Any] = {}
    if usage is not None:
        context = {
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
            "total_tokens": usage.total_tokens,
            "cached_tokens": usage.cached_tokens,
        }
    context["cost_known"] = cost is not None
    if cost is not None:
        # A number, so that log tools can add it up. It is rounded, so nothing gets lost here.
        context["cost_usd"] = float(cost.total_cost_usd)
    return context
