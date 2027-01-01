import json
from collections.abc import Iterator
from decimal import Decimal
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from aegis_ai.core.model_names import strip_snapshot_date

EFFECTIVE_DATE = "2027-01-01"
# Stands for all models of a provider that have no price of their own.
ANY_MODEL = "*"
MODEL_PREFIXES = ("models/", "openai/")

Rate = Annotated[Decimal, Field(ge=0)]
Multiplier = Annotated[Decimal, Field(gt=0)]


class ModelPricing(BaseModel):
    """Prices of a model in USD per one million tokens."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    provider: Literal["openai", "gemini", "ollama", "mock"]
    model: str = Field(min_length=1)
    input_per_1m: Rate
    output_per_1m: Rate
    # Cached tokens cost as much as the rest of the prompt if this is not set.
    cached_input_per_1m: Rate | None = None
    # A prompt with more tokens than this raises the prices of the whole request.
    long_context_threshold: int | None = Field(default=None, gt=0)
    long_context_input_multiplier: Multiplier | None = None
    long_context_output_multiplier: Multiplier | None = None
    is_free_local: bool = False
    effective_date: str = Field(default=EFFECTIVE_DATE, pattern=r"^\d{4}-\d{2}-\d{2}$")

    @property
    def cached_rate(self) -> Decimal:
        if self.cached_input_per_1m is None:
            return self.input_per_1m
        return self.cached_input_per_1m


def _cloud(
    provider: Literal["openai", "gemini"],
    model: str,
    input_rate: str,
    cached_rate: str,
    output_rate: str,
    long_context_threshold: int | None = None,
) -> ModelPricing:
    """Create an entry. All vendors charge the same surcharge for long prompts."""
    surcharge: dict[str, Any] = {}
    if long_context_threshold is not None:
        surcharge = {
            "long_context_threshold": long_context_threshold,
            "long_context_input_multiplier": Decimal("2.0"),
            "long_context_output_multiplier": Decimal("1.5"),
        }
    return ModelPricing(
        provider=provider,
        model=model,
        input_per_1m=Decimal(input_rate),
        cached_input_per_1m=Decimal(cached_rate),
        output_per_1m=Decimal(output_rate),
        **surcharge,
    )


def _free(provider: Literal["ollama", "mock"]) -> ModelPricing:
    return ModelPricing(
        provider=provider,
        model=ANY_MODEL,
        input_per_1m=Decimal(0),
        output_per_1m=Decimal(0),
        is_free_local=True,
    )


# The columns are input, cached input, and output, and the prompt length that raises the prices.
DEFAULT_PRICING = (
    _cloud("openai", "gpt-6-luna", "0.10", "0.01", "0.50", 272_000),
    _cloud("openai", "gpt-6.1-terra", "1.00", "0.05", "5.00", 272_000),
    _cloud("openai", "gpt-6.2-sol", "2.00", "0.10", "10.00", 272_000),
    _cloud("openai", "gpt-6.3-astra", "8.00", "0.40", "40.00", 272_000),
    _cloud("openai", "gpt-5.4", "2.50", "0.25", "15.00", 272_000),
    _cloud("openai", "gpt-5.4-mini", "0.75", "0.075", "4.50"),
    _cloud("openai", "gpt-4o", "2.50", "1.25", "10.00"),
    _cloud("openai", "gpt-4o-mini", "0.15", "0.075", "0.60"),
    _cloud("gemini", "gemini-4-carbon", "4.00", "0.20", "20.00"),
    _cloud("gemini", "gemini-4-neon", "3.00", "0.15", "15.00"),
    _cloud("gemini", "gemini-4-hydrogen", "1.50", "0.075", "7.50"),
    _cloud("gemini", "gemini-3.8-flash", "1.50", "0.15", "7.50"),
    _cloud("gemini", "gemini-3.6-flash", "1.50", "0.15", "7.50"),
    _cloud("gemini", "gemini-3.5-flash-lite", "0.30", "0.03", "2.50"),
    _cloud("gemini", "gemini-3.1-pro-preview", "2.00", "0.20", "12.00", 200_000),
    _cloud("gemini", "gemini-2.5-pro", "1.25", "0.125", "10.00", 200_000),
    _cloud("gemini", "gemini-2.5-flash", "0.30", "0.03", "2.50"),
    _cloud("gemini", "gemini-2.5-flash-lite", "0.10", "0.01", "0.40"),
    _free("ollama"),
    _free("mock"),
)


class PricingCatalog:
    """Finds the price of a model by the name that the provider reports."""

    def __init__(self, overrides: list[ModelPricing] | None = None) -> None:
        self._entries = {
            (entry.provider, entry.model): entry for entry in (*DEFAULT_PRICING, *(overrides or []))
        }

    @classmethod
    def from_json(cls, overrides: str | None) -> Self:
        """Create the catalog with the overrides from the settings, if there are any."""
        return cls(parse_pricing_overrides(overrides) if overrides else None)

    def lookup(self, provider: str, model: str) -> ModelPricing | None:
        """Return the price of a model, or None if it is not known.

        The exact name comes first, then the name without the date of a snapshot or the tag of an
        Ollama model. Local models without an entry are free.
        """
        for name in _names(provider, model):
            if entry := self._entries.get((provider, name)):
                return entry
        if entry := self._entries.get((provider, ANY_MODEL)):
            return entry.model_copy(update={"model": _strip_prefix(model)})
        return None

    def entries(self, provider: str | None = None) -> list[ModelPricing]:
        """Return the prices of all providers, or of one, sorted by provider and model."""
        return [
            entry
            for (name, _), entry in sorted(self._entries.items())
            if provider is None or name == provider
        ]


def parse_pricing_overrides(text: str) -> list[ModelPricing]:
    """Read prices from a JSON object that maps model names to the fields of ModelPricing.

    Each of them replaces the whole entry of its model. The provider may be left out: it is that of
    the built-in entry, or else gemini for Gemini models and openai for all others, because that
    adapter also serves custom models.
    """
    try:
        # Decimals are read as they are written, without a detour through floating point.
        document = json.loads(text, parse_float=Decimal)
    except ValueError as error:
        raise ValueError(f"must be valid JSON: {error}") from None
    if not isinstance(document, dict):
        raise ValueError("must be a JSON object that maps model names to prices")

    overrides = []
    for name, fields in document.items():
        if not isinstance(fields, dict):
            raise ValueError(f"{name}: must be a JSON object with prices")
        model = _strip_prefix(name)
        try:
            overrides.append(
                ModelPricing(**{"provider": _default_provider(model), **fields, "model": model})
            )
        except ValidationError as error:
            first = error.errors()[0]
            field = ".".join(str(part) for part in first["loc"])
            raise ValueError(f"{name}: {field}: {first['msg']}") from None
    return overrides


def _default_provider(model: str) -> str:
    for entry in DEFAULT_PRICING:
        if entry.model == model != ANY_MODEL:
            return entry.provider
    return "gemini" if model.startswith("gemini-") else "openai"


def _names(provider: str, model: str) -> Iterator[str]:
    name = _strip_prefix(model)
    yield name
    yield strip_snapshot_date(name)
    if provider == "ollama":
        yield name.partition(":")[0]


def _strip_prefix(model: str) -> str:
    for prefix in MODEL_PREFIXES:
        model = model.removeprefix(prefix)
    return model
