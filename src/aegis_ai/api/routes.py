from functools import lru_cache
from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException, Response, status
from pydantic import BaseModel

from aegis_ai.core.config import Settings, get_settings
from aegis_ai.providers import (
    ProviderError,
    ProviderNotFoundError,
    ProviderRegistry,
    ProviderTimeoutError,
    build_provider_registry,
)
from aegis_ai.schemas import ChatCompletionRequest, ChatCompletionResponse

PROVIDER_HEADER = "X-Aegis-Provider"

router = APIRouter(prefix="/v1")


class ProvidersResponse(BaseModel):
    default_provider: str
    providers: list[str]


@lru_cache
def get_provider_registry() -> ProviderRegistry:
    """Return the process-wide provider registry."""
    return build_provider_registry(get_settings())


SettingsDep = Annotated[Settings, Depends(get_settings)]
RegistryDep = Annotated[ProviderRegistry, Depends(get_provider_registry)]


def _to_http_exception(error: ProviderError) -> HTTPException:
    if isinstance(error, ProviderNotFoundError):
        status_code = status.HTTP_404_NOT_FOUND
    elif isinstance(error, ProviderTimeoutError):
        status_code = status.HTTP_504_GATEWAY_TIMEOUT
    else:
        status_code = status.HTTP_502_BAD_GATEWAY
    # Without a message, the detail falls back to the standard phrase for the status code.
    return HTTPException(status_code=status_code, detail=str(error) or None)


@router.post("/chat/completions", response_model_exclude_none=True)
async def create_chat_completion(
    request: ChatCompletionRequest,
    response: Response,
    settings: SettingsDep,
    registry: RegistryDep,
    provider_name: Annotated[str | None, Header(alias=PROVIDER_HEADER)] = None,
) -> ChatCompletionResponse:
    """Serve an OpenAI-compatible chat completion.

    The X-Aegis-Provider request header selects a registered provider; without it, the default
    provider serves the request.
    """
    if request.stream:
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail="Streaming is not yet implemented",
        )

    resolved = request.model_copy(update={"model": request.model or settings.default_model})
    try:
        provider = (
            registry.get(provider_name)
            if provider_name
            else registry.get_default(settings.default_provider)
        )
        completion = await provider.complete(resolved)
    except ProviderError as error:
        raise _to_http_exception(error) from error

    response.headers[PROVIDER_HEADER] = provider.name
    return completion


@router.get("/providers")
def list_providers(settings: SettingsDep, registry: RegistryDep) -> ProvidersResponse:
    """List the registered providers and the one used by default."""
    return ProvidersResponse(
        default_provider=settings.default_provider,
        providers=registry.list_names(),
    )
