import pytest

from aegis_ai.providers import is_portable_model, resolve_model

DEFAULTS = {
    "mock": "mock-gpt-4o-mini",
    "openai": "gpt-6-luna",
    "gemini": "gemini-3.6-flash",
    "ollama": "llama3.2",
}


@pytest.mark.parametrize(
    ("provider", "model"),
    [
        ("mock", "mock-gpt-4o"),
        ("openai", "gpt-6-luna"),
        ("openai", "gpt-6-luna-2026-10-01"),
        ("openai", "gpt-6.1-terra"),
        ("openai", "o3-mini"),
        ("openai", "ft:gpt-4o-mini:acme::abc123"),
        ("gemini", "gemini-3.6-flash"),
        ("gemini", "gemini-4-carbon"),
        ("ollama", "llama3.2"),
        ("ollama", "llama3.2:3b"),
        ("ollama", "gpt-oss:20b"),
    ],
)
def test_own_models_are_kept(provider: str, model: str) -> None:
    assert resolve_model(provider, model, "unused-default") == model


@pytest.mark.parametrize(
    ("provider", "requested", "expected"),
    [
        ("openai", "gemini-3.6-flash", "gpt-6-luna"),
        ("openai", "gemini-4-carbon", "gpt-6.2-sol"),
        ("openai", "llama3.2", "gpt-6-luna"),
        ("openai", "gpt-oss:20b", "gpt-6-luna"),
        ("gemini", "gpt-6-luna", "gemini-3.6-flash"),
        ("gemini", "gpt-6.2-sol", "gemini-4-carbon"),
        ("gemini", "gpt-6.2-sol-2026-11-05", "gemini-4-carbon"),
        ("gemini", "llama3.2", "gemini-3.6-flash"),
        ("ollama", "gpt-6-luna", "llama3.2"),
        ("ollama", "gpt-6.2-sol", "llama3.2"),
        ("ollama", "gemini-3.6-flash", "llama3.2"),
        ("mock", "gpt-6-luna", "mock-gpt-4o-mini"),
        ("mock", "gpt-6.2-sol", "mock-gpt-4o"),
    ],
)
def test_models_of_other_vendors_are_translated(
    provider: str, requested: str, expected: str
) -> None:
    assert resolve_model(provider, requested, DEFAULTS[provider]) == expected


@pytest.mark.parametrize("provider", DEFAULTS)
@pytest.mark.parametrize("requested", [None, "", "auto", "default"])
def test_unspecified_model_uses_provider_default(provider: str, requested: str | None) -> None:
    assert resolve_model(provider, requested, "configured-default") == "configured-default"


@pytest.mark.parametrize(
    ("provider", "fast", "flagship"),
    [
        ("mock", "mock-gpt-4o-mini", "mock-gpt-4o"),
        ("openai", "gpt-6-luna", "gpt-6.2-sol"),
        ("gemini", "gemini-3.6-flash", "gemini-4-carbon"),
        ("ollama", "llama3.2", "llama3.2"),
    ],
)
def test_tier_aliases(provider: str, fast: str, flagship: str) -> None:
    assert resolve_model(provider, "fast", DEFAULTS[provider]) == fast
    assert resolve_model(provider, "flagship", DEFAULTS[provider]) == flagship


FAST = {**DEFAULTS}
FLAGSHIP = {
    "mock": "mock-gpt-4o",
    "openai": "gpt-6.2-sol",
    "gemini": "gemini-4-carbon",
    "ollama": "llama3.2",
}


@pytest.mark.parametrize("provider", DEFAULTS)
@pytest.mark.parametrize(
    ("requested", "expected"),
    [
        ("gemini-2.0-flash", FAST),
        ("gpt-4o-mini", FAST),
        ("gpt-4o-mini-2024-07-18", FAST),
        ("gpt-4.1-mini", FAST),
        ("gpt-4o", FLAGSHIP),
        ("gpt-4o-2024-08-06", FLAGSHIP),
        ("gpt-4.1", FLAGSHIP),
        ("gpt-4.1-2025-04-14", FLAGSHIP),
    ],
)
def test_retired_model_is_replaced(provider: str, requested: str, expected: dict[str, str]) -> None:
    assert resolve_model(provider, requested, DEFAULTS[provider]) == expected[provider]


@pytest.mark.parametrize("model", ["gpt-5.4", "gpt-4o-audio-preview", "gpt-6-luna-2026-10"])
def test_other_vendor_model_without_tier_uses_default(model: str) -> None:
    assert resolve_model("gemini", model, "my-default") == "my-default"


def test_unrecognized_model_passes_through() -> None:
    assert resolve_model("openai", "my-deployment", "gpt-6-luna") == "my-deployment"


@pytest.mark.parametrize("requested", [None, "auto", "fast", "flagship", "gpt-4o"])
def test_unknown_provider_uses_its_default(requested: str | None) -> None:
    assert resolve_model("acme", requested, "acme-1") == "acme-1"


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        (None, True),
        ("auto", True),
        ("flagship", True),
        ("gpt-4o", True),
        ("gemini-2.0-flash", True),
        ("llama3.2", True),
        ("my-custom-model", False),
    ],
)
def test_portable_models(model: str | None, expected: bool) -> None:
    assert is_portable_model(model) is expected
