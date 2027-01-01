from typing import Any

from aegis_ai.pricing import CostBreakdown
from aegis_ai.schemas import Usage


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
