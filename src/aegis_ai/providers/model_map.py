from aegis_ai.core.model_names import strip_snapshot_date

AUTO_ALIASES = frozenset({"auto", "default"})
TIER_ALIASES = frozenset({"fast", "flagship"})

# Ollama has no entry because only the models pulled on the host exist there, so every tier
# resolves to its configured default.
TIER_MODELS: dict[str, dict[str, str]] = {
    "mock": {"fast": "mock-gpt-4o-mini", "flagship": "mock-gpt-4o"},
    "openai": {"fast": "gpt-6-luna", "flagship": "gpt-6.2-sol"},
    "gemini": {"fast": "gemini-3.6-flash", "flagship": "gemini-4-carbon"},
}

# Models that the vendor has shut down or is about to, mapped to a current one of the same tier. The
# names also stand for their dated snapshots.
RETIRED_MODELS = {
    "gemini-2.0-flash": "gemini-3.6-flash",
    "gpt-4o-mini": "gpt-6-luna",
    "gpt-4.1-mini": "gpt-6-luna",
    "gpt-4o": "gpt-6.2-sol",
    "gpt-4.1": "gpt-6.2-sol",
}

# Checked in order: open-weight names such as gpt-oss must match before the cloud prefixes.
VENDOR_PREFIXES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("mock", ("mock-",)),
    ("ollama", ("gpt-oss", "llama", "mistral", "mixtral", "qwen", "phi", "gemma", "deepseek")),
    ("openai", ("gpt-", "chatgpt-", "o1", "o3", "o4", "ft:")),
    ("gemini", ("gemini-",)),
)

_TIER_BY_MODEL = {model: tier for models in TIER_MODELS.values() for tier, model in models.items()}


def _vendor_of(model: str) -> str | None:
    for vendor, prefixes in VENDOR_PREFIXES:
        if model.startswith(prefixes):
            return vendor
    return None


def is_portable_model(model: str | None) -> bool:
    """Return whether every provider can translate a model name instead of passing it through."""
    return not model or model in AUTO_ALIASES | TIER_ALIASES or _vendor_of(model) is not None


def resolve_model(provider_name: str, requested_model: str | None, provider_default: str) -> str:
    """Return the model ID that a provider should serve for a requested model name.

    Tier aliases and models of other vendors resolve to the provider's model of the same tier, or
    to its default when there is none. Retired models are replaced. Unrecognized names pass through,
    so custom deployments work.
    """
    if not requested_model or requested_model in AUTO_ALIASES:
        return provider_default

    model = RETIRED_MODELS.get(strip_snapshot_date(requested_model), requested_model)
    tier_models = TIER_MODELS.get(provider_name, {})
    if model in TIER_ALIASES:
        return tier_models.get(model, provider_default)
    if _vendor_of(model) in (None, provider_name):
        return model
    return tier_models.get(_TIER_BY_MODEL.get(strip_snapshot_date(model), ""), provider_default)
