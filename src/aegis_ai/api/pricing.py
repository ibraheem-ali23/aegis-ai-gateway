from decimal import Decimal
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, PlainSerializer

from aegis_ai.api.errors import ERROR_RESPONSES
from aegis_ai.pricing import EFFECTIVE_DATE, ModelPricing, PricingCatalog

# Sent as text, because JSON numbers are usually read as floating point.
DecimalText = Annotated[
    Decimal, PlainSerializer(lambda value: f"{value:f}", return_type=str, when_used="json")
]

router = APIRouter(prefix="/v1", responses=ERROR_RESPONSES)


class ModelPricingResponse(BaseModel):
    provider: str
    # "*" stands for all models of the provider that are not listed.
    model: str
    input_per_1m: DecimalText
    cached_input_per_1m: DecimalText
    output_per_1m: DecimalText
    long_context_threshold: int | None
    long_context_input_multiplier: DecimalText | None
    long_context_output_multiplier: DecimalText | None
    is_free_local: bool
    effective_date: str


class PricingResponse(BaseModel):
    currency: Literal["USD"] = "USD"
    unit: Literal["per_1m_tokens"] = "per_1m_tokens"
    effective_date: str
    count: int
    models: list[ModelPricingResponse]


def get_pricing_catalog(request: Request) -> PricingCatalog:
    """Return the pricing catalog of the application."""
    return request.app.state.pricing_catalog


PricingDep = Annotated[PricingCatalog, Depends(get_pricing_catalog)]


@router.get("/pricing")
def list_prices(catalog: PricingDep, provider: str | None = None) -> PricingResponse:
    """List the prices that the gateway uses to calculate costs, optionally of one provider."""
    models = [_describe(entry) for entry in catalog.entries(provider and provider.lower())]
    return PricingResponse(effective_date=EFFECTIVE_DATE, count=len(models), models=models)


def _describe(entry: ModelPricing) -> ModelPricingResponse:
    return ModelPricingResponse(
        **{**entry.model_dump(), "cached_input_per_1m": entry.cached_rate},
    )
