import json
from decimal import Decimal
from typing import Any

import pytest
from pydantic import ValidationError

from aegis_ai import main
from aegis_ai.core.config import Settings
from aegis_ai.pricing import (
    DEFAULT_PRICING,
    ModelPricing,
    PricingCatalog,
    calculate_cost,
    estimate_max_cost,
    format_usd,
    parse_pricing_overrides,
)
from aegis_ai.schemas import PromptTokensDetails, Usage

CATALOG = PricingCatalog()
MILLION = 1_000_000


def cost_of(
    provider: str, model: str, prompt: int, completion: int, cached: int = 0, **overrides: Any
) -> Any:
    catalog = PricingCatalog.from_json(json.dumps(overrides)) if overrides else CATALOG
    return calculate_cost(catalog, provider, model, Usage.from_counts(prompt, completion, cached))


@pytest.mark.parametrize(
    ("provider", "model", "input_rate", "cached_rate", "output_rate", "long_context"),
    [
        ("openai", "gpt-6-luna", "0.10", "0.01", "0.50", 272_000),
        ("openai", "gpt-6.1-terra", "1.00", "0.05", "5.00", 272_000),
        ("openai", "gpt-6.2-sol", "2.00", "0.10", "10.00", 272_000),
        ("openai", "gpt-6.3-astra", "8.00", "0.40", "40.00", 272_000),
        ("openai", "gpt-5.4", "2.50", "0.25", "15.00", 272_000),
        ("openai", "gpt-5.4-mini", "0.75", "0.075", "4.50", None),
        ("openai", "gpt-4o", "2.50", "1.25", "10.00", None),
        ("openai", "gpt-4o-mini", "0.15", "0.075", "0.60", None),
        ("gemini", "gemini-3.5-flash-lite", "0.30", "0.03", "2.50", None),
        ("gemini", "gemini-3.6-flash", "1.50", "0.15", "7.50", None),
        ("gemini", "gemini-3.8-flash", "1.50", "0.15", "7.50", None),
        ("gemini", "gemini-4-hydrogen", "1.50", "0.075", "7.50", None),
        ("gemini", "gemini-4-neon", "3.00", "0.15", "15.00", None),
        ("gemini", "gemini-4-carbon", "4.00", "0.20", "20.00", None),
        ("gemini", "gemini-3.1-pro-preview", "2.00", "0.20", "12.00", 200_000),
        ("gemini", "gemini-2.5-flash-lite", "0.10", "0.01", "0.40", None),
        ("gemini", "gemini-2.5-flash", "0.30", "0.03", "2.50", None),
        ("gemini", "gemini-2.5-pro", "1.25", "0.125", "10.00", 200_000),
    ],
)
def test_default_prices(
    provider: str,
    model: str,
    input_rate: str,
    cached_rate: str,
    output_rate: str,
    long_context: int | None,
) -> None:
    pricing = CATALOG.lookup(provider, model)

    assert pricing == ModelPricing(
        provider=provider,
        model=model,
        input_per_1m=Decimal(input_rate),
        cached_input_per_1m=Decimal(cached_rate),
        output_per_1m=Decimal(output_rate),
        long_context_threshold=long_context,
        long_context_input_multiplier=Decimal(2) if long_context else None,
        long_context_output_multiplier=Decimal("1.5") if long_context else None,
        effective_date="2027-01-01",
    )
    assert pricing.is_free_local is False


def test_every_default_price_is_checked_above() -> None:
    assert len(DEFAULT_PRICING) == len(CATALOG.entries()) == 18 + 2


@pytest.mark.parametrize(
    ("provider", "model", "tokens", "expected"),
    [
        # Tokens are prompt, cached part of it, and completion. Costs are in the same order.
        ("openai", "gpt-6-luna", (1000, 400, 200), ("0.00006", "0.000004", "0.0001", "0.000164")),
        ("openai", "gpt-6.2-sol", (1000, 0, 200), ("0.002", "0", "0.002", "0.004")),
        (
            "gemini",
            "gemini-3.6-flash",
            (123, 23, 45),
            ("0.00015", "0.00000345", "0.0003375", "0.00049095"),
        ),
        ("gemini", "gemini-4-neon", (7, 7, 1), ("0", "0.00000105", "0.000015", "0.00001605")),
        ("ollama", "llama3.2", (5000, 0, 5000), ("0", "0", "0", "0")),
        ("mock", "mock-gpt-4o", (5000, 0, 5000), ("0", "0", "0", "0")),
        ("openai", "gpt-6-luna", (0, 0, 0), ("0", "0", "0", "0")),
    ],
)
def test_exact_costs(
    provider: str,
    model: str,
    tokens: tuple[int, int, int],
    expected: tuple[str, str, str, str],
) -> None:
    prompt, cached, completion = tokens

    cost = cost_of(provider, model, prompt, completion, cached)

    parts = (cost.input_cost_usd, cost.cached_input_cost_usd, cost.output_cost_usd)
    assert parts == tuple(Decimal(part) for part in expected[:3])
    assert cost.total_cost_usd == sum(parts) == Decimal(expected[3])
    assert all(isinstance(part, Decimal) for part in (*parts, cost.total_cost_usd))
    assert cost.pricing_model == model
    assert cost.long_context_applied is False


def test_cached_tokens_are_not_counted_twice() -> None:
    cost = cost_of("openai", "gpt-6.2-sol", MILLION // 10, 0, cached=MILLION // 10)

    assert cost.input_cost_usd == 0
    assert cost.total_cost_usd == Decimal("0.01")


def test_more_cached_than_prompt_tokens_cannot_lower_the_cost() -> None:
    usage = Usage(
        prompt_tokens=100,
        completion_tokens=0,
        total_tokens=100,
        prompt_tokens_details=PromptTokensDetails(cached_tokens=5000),
    )

    cost = calculate_cost(CATALOG, "openai", "gpt-6-luna", usage)

    assert (cost.input_cost_usd, cost.cached_input_cost_usd) == (0, Decimal("0.000001"))


@pytest.mark.parametrize(
    ("provider", "model", "threshold"),
    [
        ("openai", "gpt-6-luna", 272_000),
        ("openai", "gpt-6.3-astra", 272_000),
        ("gemini", "gemini-3.1-pro-preview", 200_000),
        ("gemini", "gemini-2.5-pro", 200_000),
    ],
)
def test_long_prompts_cost_more_only_above_the_threshold(
    provider: str, model: str, threshold: int
) -> None:
    rates = CATALOG.lookup(provider, model)

    at_limit = cost_of(provider, model, threshold, 1000, cached=100_000)
    above = cost_of(provider, model, threshold + 1, 1000, cached=100_000)

    assert at_limit.long_context_applied is False
    assert at_limit.input_cost_usd == (threshold - 100_000) * rates.input_per_1m / MILLION
    assert at_limit.cached_input_cost_usd == rates.cached_input_per_1m / 10
    assert at_limit.output_cost_usd == rates.output_per_1m / 1000
    # The surcharge applies to the whole request and not only to the tokens above the threshold.
    assert above.long_context_applied is True
    assert above.input_cost_usd == 2 * (threshold + 1 - 100_000) * rates.input_per_1m / MILLION
    assert above.cached_input_cost_usd == 2 * at_limit.cached_input_cost_usd
    assert above.output_cost_usd == Decimal("1.5") * at_limit.output_cost_usd


def test_long_prompts_cost_the_same_without_a_threshold() -> None:
    cost = cost_of("gemini", "gemini-3.6-flash", 900_000, 0)

    assert cost.long_context_applied is False
    assert cost.total_cost_usd == Decimal("1.35")


@pytest.mark.parametrize(
    ("cached", "total"),
    [(1, "0.00000008"), (2, "0.00000015"), (3, "0.00000023")],
)
def test_total_is_rounded_to_eight_decimals(cached: int, total: str) -> None:
    cost = cost_of("openai", "gpt-4o-mini", cached, 0, cached=cached)

    assert cost.cached_input_cost_usd == cached * Decimal("0.000000075")
    assert format_usd(cost.total_cost_usd) == total


@pytest.mark.parametrize(
    ("provider", "model", "expected"),
    [
        ("openai", "gpt-6-luna-2026-10-01", "gpt-6-luna"),
        ("openai", "gpt-4o-mini-2024-07-18", "gpt-4o-mini"),
        ("openai", "openai/gpt-6.2-sol", "gpt-6.2-sol"),
        ("openai", "openai/gpt-6.2-sol-2026-11-05", "gpt-6.2-sol"),
        ("gemini", "models/gemini-3.6-flash", "gemini-3.6-flash"),
        ("ollama", "llama3.2:latest", "llama3.2:latest"),
        ("mock", "anything", "anything"),
    ],
)
def test_model_names_are_normalized(provider: str, model: str, expected: str) -> None:
    assert CATALOG.lookup(provider, model).model == expected
    assert cost_of(provider, model, 1, 1).pricing_model == expected


@pytest.mark.parametrize("provider", ["ollama", "mock"])
def test_local_models_are_free(provider: str) -> None:
    pricing = CATALOG.lookup(provider, "some-model:7b-q4_K_M")

    assert pricing.is_free_local is True
    assert (pricing.input_per_1m, pricing.cached_rate, pricing.output_per_1m) == (0, 0, 0)


@pytest.mark.parametrize(
    ("provider", "model"),
    [
        ("openai", "my-deployment"),
        # Similar names have prices of their own.
        ("openai", "gpt-6-luna-pro"),
        ("openai", "gpt-6-luna-2026-10"),
        ("openai", "ft:gpt-6-luna:acme::1"),
        ("openai", "gemini-3.6-flash"),
        ("openai", ""),
        ("gemini", "gemini-9-ultra"),
        ("acme", "gpt-6-luna"),
    ],
)
def test_unknown_models_have_no_cost_instead_of_zero(provider: str, model: str) -> None:
    assert CATALOG.lookup(provider, model) is None
    assert cost_of(provider, model, 1000, 1000) is None
    assert (
        estimate_max_cost(CATALOG, provider, model, prompt_tokens=1, max_completion_tokens=1)
        is None
    )


@pytest.mark.parametrize("provider", ["openai", "ollama"])
def test_unknown_usage_has_no_cost(provider: str) -> None:
    assert calculate_cost(CATALOG, provider, "gpt-6-luna", None) is None


def test_estimate_assumes_the_longest_reply_and_no_cache() -> None:
    def estimate(prompt_tokens: int) -> Decimal | None:
        return estimate_max_cost(
            CATALOG,
            "openai",
            "gpt-6-luna",
            prompt_tokens=prompt_tokens,
            max_completion_tokens=10_000,
        )

    assert estimate(100_000) == Decimal("0.015")
    assert estimate(300_000) == Decimal("0.0675")


@pytest.mark.parametrize(
    ("amount", "expected"),
    [
        ("0", "0.000000"),
        ("0E-8", "0.000000"),
        ("0.000045", "0.000045"),
        ("4.5E-5", "0.000045"),
        ("0.0000045", "0.0000045"),
        ("1E-8", "0.00000001"),
        ("0.1", "0.100000"),
        ("12", "12.000000"),
        ("1234.5678", "1234.567800"),
    ],
)
def test_amounts_are_never_in_scientific_notation(amount: str, expected: str) -> None:
    assert format_usd(Decimal(amount)) == expected


def test_entries_are_sorted_and_can_be_filtered() -> None:
    names = [(entry.provider, entry.model) for entry in CATALOG.entries()]

    assert names == sorted(names)
    assert {provider for provider, _ in names} == {"gemini", "mock", "ollama", "openai"}
    assert [(e.provider, e.model) for e in CATALOG.entries("ollama")] == [("ollama", "*")]
    assert CATALOG.entries("acme") == []


def test_override_replaces_the_whole_entry() -> None:
    catalog = PricingCatalog.from_json(
        '{"gpt-6-luna": {"input_per_1m": 0.08, "output_per_1m": "0.4"}}'
    )

    pricing = catalog.lookup("openai", "gpt-6-luna-2026-10-01")
    # A detour through floating point would make the price 0.08000000000000000166...
    assert str(pricing.input_per_1m) == "0.08"
    assert pricing.output_per_1m == Decimal("0.4")
    assert pricing.cached_rate == Decimal("0.08")
    assert pricing.long_context_threshold is None
    assert len(catalog.entries()) == len(CATALOG.entries())
    assert CATALOG.lookup("openai", "gpt-6-luna").input_per_1m == Decimal("0.10")


def test_override_with_all_fields() -> None:
    cost = cost_of(
        "openai",
        "gpt-6-luna",
        101,
        10,
        cached=1,
        **{
            "gpt-6-luna": {
                "provider": "openai",
                "input_per_1m": 1,
                "cached_input_per_1m": 0.5,
                "output_per_1m": 2,
                "long_context_threshold": 100,
                "long_context_input_multiplier": 3,
                "effective_date": "2027-02-01",
            }
        },
    )

    assert cost.long_context_applied is True
    assert cost.input_cost_usd == Decimal("0.0003")
    assert cost.cached_input_cost_usd == Decimal("0.0000015")
    # Without a multiplier, the price of the output does not change.
    assert cost.output_cost_usd == Decimal("0.00002")


PRICES = {"input_per_1m": 1, "output_per_1m": 2}


@pytest.mark.parametrize(
    ("name", "fields", "provider", "model"),
    [
        ("my-deployment", {}, "openai", "my-deployment"),
        ("openai/my-deployment", {}, "openai", "openai/my-deployment"),
        ("gemini-9-ultra", {}, "gemini", "models/gemini-9-ultra"),
        ("models/gemini-9-ultra", {}, "gemini", "gemini-9-ultra"),
        ("gemini-3.6-flash", {"provider": "openai"}, "openai", "gemini-3.6-flash"),
        # A snapshot can have a price of its own.
        ("gpt-6-luna-2026-10-01", {}, "openai", "gpt-6-luna-2026-10-01"),
        # The price of a local model covers all of its tags, unless a tag has one.
        ("llama3.2", {"provider": "ollama"}, "ollama", "llama3.2:3b-q4"),
        ("llama3.2:3b", {"provider": "ollama"}, "ollama", "llama3.2:3b"),
        ("*", {}, "openai", "any-other-model"),
        ("*", {"provider": "ollama"}, "ollama", "any-other-model"),
    ],
)
def test_added_prices(name: str, fields: dict[str, str], provider: str, model: str) -> None:
    catalog = PricingCatalog.from_json(json.dumps({name: {**PRICES, **fields}}))

    assert catalog.lookup(provider, model).input_per_1m == 1


def test_price_of_a_snapshot_does_not_change_the_model() -> None:
    catalog = PricingCatalog.from_json(json.dumps({"gpt-6-luna-2026-10-01": PRICES}))

    assert catalog.lookup("openai", "gpt-6-luna") == CATALOG.lookup("openai", "gpt-6-luna")


@pytest.mark.parametrize("text", [None, "", "{}"])
def test_no_overrides(text: str | None) -> None:
    assert PricingCatalog.from_json(text).entries() == CATALOG.entries()


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("{not json", "must be valid JSON"),
        ("[]", "must be a JSON object that maps"),
        ('"gpt-6-luna"', "must be a JSON object that maps"),
        ('{"m": 1}', "m: must be a JSON object with prices"),
        ('{"m": {"input_per_1m": 1}}', "m: output_per_1m: Field required"),
        ('{"m": {"input_per_1m": -1, "output_per_1m": 1}}', "m: input_per_1m: Input should be gr"),
        ('{"m": {"input_per_1m": 1, "output_per_1m": -0.1}}', "m: output_per_1m: Input should be"),
        (
            '{"m": {"input_per_1m": 1, "output_per_1m": 1, "cached_input_per_1m": -1}}',
            "m: cached_input_per_1m: Input should be greater than or equal to 0",
        ),
        ('{"m": {"input_per_1m": "cheap", "output_per_1m": 1}}', "m: input_per_1m: Input should"),
        ('{"m": {"input_per_1m": NaN, "output_per_1m": 1}}', "m: input_per_1m: Input should be"),
        ('{"m": {"input_per_1m": Infinity, "output_per_1m": 1}}', "m: input_per_1m: Input shou"),
        ('{"m": {"input_per_1m": 1, "output_per_1m": 1, "cached": 1}}', "m: cached: Extra inputs"),
        ('{"m": {"provider": "opnai", "input_per_1m": 1, "output_per_1m": 1}}', "m: provider: In"),
        ('{"": {"input_per_1m": 1, "output_per_1m": 1}}', ": model: String should have at least"),
        (
            '{"m": {"input_per_1m": 1, "output_per_1m": 1, "long_context_threshold": 0}}',
            "m: long_context_threshold: Input should be greater than 0",
        ),
        (
            '{"m": {"input_per_1m": 1, "output_per_1m": 1, "long_context_input_multiplier": 0}}',
            "m: long_context_input_multiplier: Input should be greater than 0",
        ),
        (
            '{"m": {"input_per_1m": 1, "output_per_1m": 1, "effective_date": "soon"}}',
            "m: effective_date: String should match pattern",
        ),
    ],
)
def test_invalid_overrides_are_rejected_at_startup(
    monkeypatch: pytest.MonkeyPatch, text: str, message: str
) -> None:
    with pytest.raises(ValueError) as parse_error:
        parse_pricing_overrides(text)
    assert str(parse_error.value).startswith(message)

    monkeypatch.setenv("PRICING_OVERRIDES_JSON", text)
    with pytest.raises(ValidationError) as startup_error:
        main.create_app()
    assert [error["loc"] for error in startup_error.value.errors()] == [("pricing_overrides_json",)]
    assert message in str(startup_error.value)


def test_application_uses_the_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PRICING_OVERRIDES_JSON", json.dumps({"my-deployment": PRICES}))

    catalog = main.create_app().state.pricing_catalog

    assert catalog.lookup("openai", "my-deployment").output_per_1m == 2
    assert catalog.lookup("openai", "gpt-6-luna") == CATALOG.lookup("openai", "gpt-6-luna")


def test_overrides_are_read_from_an_env_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    env_file = tmp_path / ".env"
    monkeypatch.setitem(Settings.model_config, "env_file", env_file)

    env_file.write_text("PRICING_OVERRIDES_JSON=\n", encoding="utf-8")
    assert Settings().pricing_overrides_json is None

    text = json.dumps({"my-deployment": PRICES})
    env_file.write_text(f"PRICING_OVERRIDES_JSON={text}\n", encoding="utf-8")
    assert Settings().pricing_overrides_json == text
