import pytest

from aegis_ai.providers import is_portable_model, resolve_model

DEFAULTS = {
    "mock": "mock-gpt-4o-mini",
    "openai": "gpt-4o-mini",
    "gemini": "gemini-3.6-flash",
    "ollama": "llama3.2",
}


@pytest.mark.parametrize(
    ("provider", "model"),
    [
        ("mock", "mock-gpt-4o"),
        ("openai", "gpt-4o-mini"),
        ("openai", "gpt-4o"),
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
        ("openai", "gemini-3.6-flash", "gpt-4o-mini"),
        ("openai", "gemini-4-carbon", "gpt-4o"),
        ("openai", "llama3.2", "gpt-4o-mini"),
        ("openai", "gpt-oss:20b", "gpt-4o-mini"),
        ("gemini", "gpt-4o-mini", "gemini-3.6-flash"),
        ("gemini", "gpt-4o", "gemini-4-carbon"),
        ("gemini", "llama3.2", "gemini-3.6-flash"),
        ("ollama", "gpt-4o-mini", "llama3.2"),
        ("ollama", "gpt-4o", "llama3.2"),
        ("ollama", "gemini-3.6-flash", "llama3.2"),
        ("mock", "gpt-4o-mini", "mock-gpt-4o-mini"),
        ("mock", "gpt-4o", "mock-gpt-4o"),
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
        ("openai", "gpt-4o-mini", "gpt-4o"),
        ("gemini", "gemini-3.6-flash", "gemini-4-carbon"),
        ("ollama", "llama3.2", "llama3.2"),
    ],
)
def test_tier_aliases(provider: str, fast: str, flagship: str) -> None:
    assert resolve_model(provider, "fast", DEFAULTS[provider]) == fast
    assert resolve_model(provider, "flagship", DEFAULTS[provider]) == flagship


@pytest.mark.parametrize(
    ("provider", "expected"),
    [
        ("gemini", "gemini-3.6-flash"),
        ("openai", "gpt-4o-mini"),
        ("ollama", "llama3.2"),
        ("mock", "mock-gpt-4o-mini"),
    ],
)
def test_retired_model_is_replaced(provider: str, expected: str) -> None:
    assert resolve_model(provider, "gemini-2.0-flash", DEFAULTS[provider]) == expected


def test_other_vendor_model_without_tier_uses_default() -> None:
    assert resolve_model("gemini", "gpt-4o-2024-08-06", "my-default") == "my-default"


def test_unrecognized_model_passes_through() -> None:
    assert resolve_model("openai", "my-deployment", "gpt-4o-mini") == "my-deployment"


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
