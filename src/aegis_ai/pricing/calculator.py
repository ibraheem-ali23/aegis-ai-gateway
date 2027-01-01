from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal

from aegis_ai.pricing.catalog import PricingCatalog
from aegis_ai.schemas import Usage

TOKENS_PER_RATE = Decimal(1_000_000)
TOTAL_PRECISION = Decimal("0.00000001")


@dataclass(frozen=True, slots=True)
class CostBreakdown:
    """Cost of a completion in USD. The parts are exact, and their sum is rounded to 8 decimals."""

    # The part of the prompt that was not cached.
    input_cost_usd: Decimal
    cached_input_cost_usd: Decimal
    output_cost_usd: Decimal
    total_cost_usd: Decimal
    long_context_applied: bool
    pricing_model: str


def calculate_cost(
    catalog: PricingCatalog, provider: str, model: str, usage: Usage | None
) -> CostBreakdown | None:
    """Return the cost of a completion, or None if its tokens or its price are unknown."""
    pricing = catalog.lookup(provider, model)
    if usage is None or pricing is None:
        return None

    cached_tokens = min(usage.cached_tokens, usage.prompt_tokens)
    threshold = pricing.long_context_threshold
    long_context = threshold is not None and usage.prompt_tokens > threshold
    input_factor = output_factor = Decimal(1)
    if long_context:
        input_factor = pricing.long_context_input_multiplier or input_factor
        output_factor = pricing.long_context_output_multiplier or output_factor

    uncached = _cost(usage.prompt_tokens - cached_tokens, pricing.input_per_1m * input_factor)
    cached = _cost(cached_tokens, pricing.cached_rate * input_factor)
    output = _cost(usage.completion_tokens, pricing.output_per_1m * output_factor)
    return CostBreakdown(
        input_cost_usd=uncached,
        cached_input_cost_usd=cached,
        output_cost_usd=output,
        total_cost_usd=(uncached + cached + output).quantize(TOTAL_PRECISION, ROUND_HALF_UP),
        long_context_applied=long_context,
        pricing_model=pricing.model,
    )


def estimate_max_cost(
    catalog: PricingCatalog,
    provider: str,
    model: str,
    *,
    prompt_tokens: int,
    max_completion_tokens: int,
) -> Decimal | None:
    """Return what a request costs if nothing is cached and the reply is as long as allowed.

    This is meant for checking a budget before the request is sent.
    """
    usage = Usage.from_counts(prompt_tokens, max_completion_tokens)
    cost = calculate_cost(catalog, provider, model, usage)
    return cost.total_cost_usd if cost else None


def format_usd(amount: Decimal) -> str:
    """Return an amount with six to eight decimals and never in scientific notation."""
    text = f"{amount:.8f}"
    return text[:-2] + text[-2:].rstrip("0")


def _cost(tokens: int, rate: Decimal) -> Decimal:
    return tokens * rate / TOKENS_PER_RATE
