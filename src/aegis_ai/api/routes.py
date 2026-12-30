import math
from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException, Request, Response, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from aegis_ai.api.provider_health import ProvidersHealthResponse, report_provider_health
from aegis_ai.api.streaming import ChatStreamResponse
from aegis_ai.core.config import Settings, get_settings
from aegis_ai.providers import (
    GatewayOverloadedError,
    ProviderError,
    ProviderNotFoundError,
    ProviderRegistry,
    ProviderTimeoutError,
)
from aegis_ai.resilience import (
    CircuitBreakerOpenError,
    CircuitBreakerRegistry,
    ExecutionResult,
    ResilientExecutor,
    StreamExecutionResult,
    build_executor,
)
from aegis_ai.schemas import ChatCompletionRequest, ChatCompletionResponse

PROVIDER_HEADER = "X-Aegis-Provider"
FALLBACK_HEADER = "X-Aegis-Fallback-Used"

router = APIRouter(prefix="/v1")


class ProvidersResponse(BaseModel):
    default_provider: str
    providers: list[str]


def get_provider_registry(request: Request) -> ProviderRegistry:
    """Return the provider registry of the application."""
    return request.app.state.provider_registry


def get_circuit_breakers(request: Request) -> CircuitBreakerRegistry:
    """Return the circuit breakers of the application."""
    return request.app.state.circuit_breakers


SettingsDep = Annotated[Settings, Depends(get_settings)]
RegistryDep = Annotated[ProviderRegistry, Depends(get_provider_registry)]
BreakersDep = Annotated[CircuitBreakerRegistry, Depends(get_circuit_breakers)]


def get_executor(
    settings: SettingsDep, registry: RegistryDep, breakers: BreakersDep
) -> ResilientExecutor:
    """Return the executor that serves completions with retries and fallback."""
    return build_executor(settings, registry, breakers)


ExecutorDep = Annotated[ResilientExecutor, Depends(get_executor)]


def _to_http_exception(error: ProviderError | GatewayOverloadedError) -> HTTPException:
    headers = None
    if isinstance(error, ProviderNotFoundError):
        status_code = status.HTTP_404_NOT_FOUND
    elif isinstance(error, ProviderTimeoutError):
        status_code = status.HTTP_504_GATEWAY_TIMEOUT
    elif isinstance(error, CircuitBreakerOpenError | GatewayOverloadedError):
        status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        headers = {"Retry-After": str(max(1, math.ceil(error.retry_after)))}
    else:
        status_code = status.HTTP_502_BAD_GATEWAY
    # Without a message, the detail falls back to the standard phrase for the status code.
    return HTTPException(status_code=status_code, detail=str(error) or None, headers=headers)


def _routing_headers(result: ExecutionResult | StreamExecutionResult) -> dict[str, str]:
    return {
        PROVIDER_HEADER: result.provider_name,
        FALLBACK_HEADER: "true" if result.fallback_used else "false",
    }


@router.post(
    "/chat/completions",
    response_model=ChatCompletionResponse,
    response_model_exclude_none=True,
    responses={
        200: {
            "description": "The completion, or its chunks as server-sent events",
            "content": {"text/event-stream": {}},
        }
    },
)
async def create_chat_completion(
    request: ChatCompletionRequest,
    response: Response,
    settings: SettingsDep,
    executor: ExecutorDep,
    provider_name: Annotated[str | None, Header(alias=PROVIDER_HEADER)] = None,
) -> ChatCompletionResponse | StreamingResponse:
    """Serve an OpenAI-compatible chat completion, as a stream if the request asks for one.

    The X-Aegis-Provider request header pins the request to a registered provider. Without it, the
    default provider serves the request and the fallback providers take over if it fails.
    """
    resolved = request.model_copy(update={"model": request.model or settings.default_model})
    try:
        if resolved.stream:
            # This waits for the first chunk, so that earlier errors still get their HTTP status.
            streamed = await executor.execute_stream(resolved, provider_name)
            return ChatStreamResponse(streamed.stream, _routing_headers(streamed))
        result = await executor.execute(resolved, provider_name)
    except (ProviderError, GatewayOverloadedError) as error:
        raise _to_http_exception(error) from error

    response.headers.update(_routing_headers(result))
    return result.response


@router.get("/providers")
def list_providers(settings: SettingsDep, registry: RegistryDep) -> ProvidersResponse:
    """List the registered providers and the one used by default."""
    return ProvidersResponse(
        default_provider=settings.default_provider,
        providers=registry.list_names(),
    )


# Unset fields are left out, so the probe results only appear when they were requested.
@router.get("/providers/health", response_model_exclude_unset=True)
async def get_provider_health(
    settings: SettingsDep, registry: RegistryDep, breakers: BreakersDep, probe: bool = False
) -> ProvidersHealthResponse:
    """Report the circuit state of every provider.

    By default this does not contact the providers. With probe=true, each one is called to check
    whether it responds right now.
    """
    return await report_provider_health(settings, registry, breakers, probe=probe)
