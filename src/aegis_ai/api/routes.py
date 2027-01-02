from functools import partial
from typing import Annotated

from fastapi import APIRouter, Depends, Header, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from aegis_ai.api.errors import ERROR_RESPONSES
from aegis_ai.api.middleware import elapsed_ms
from aegis_ai.api.pricing import PricingDep
from aegis_ai.api.provider_health import ProvidersHealthResponse, report_provider_health
from aegis_ai.api.streaming import ChatStreamResponse
from aegis_ai.api.telemetry import completion_context, complexity_context
from aegis_ai.core.config import Settings, get_settings
from aegis_ai.pricing import calculate_cost, format_usd
from aegis_ai.providers import ProviderRegistry
from aegis_ai.resilience import (
    CircuitBreakerRegistry,
    ExecutionResult,
    ResilientExecutor,
    StreamExecutionResult,
    build_executor,
)
from aegis_ai.routing import PromptComplexityClassifier
from aegis_ai.schemas import ChatCompletionRequest, ChatCompletionResponse

PROVIDER_HEADER = "X-Aegis-Provider"
FALLBACK_HEADER = "X-Aegis-Fallback-Used"
COST_HEADER = "X-Aegis-Cost-USD"
COMPLEXITY_HEADER = "X-Aegis-Complexity"

router = APIRouter(prefix="/v1", responses=ERROR_RESPONSES)


class ProvidersResponse(BaseModel):
    default_provider: str
    providers: list[str]


def get_provider_registry(request: Request) -> ProviderRegistry:
    """Return the provider registry of the application."""
    return request.app.state.provider_registry


def get_circuit_breakers(request: Request) -> CircuitBreakerRegistry:
    """Return the circuit breakers of the application."""
    return request.app.state.circuit_breakers


def get_complexity_classifier(request: Request) -> PromptComplexityClassifier:
    """Return the complexity classifier of the application."""
    return request.app.state.complexity_classifier


SettingsDep = Annotated[Settings, Depends(get_settings)]
RegistryDep = Annotated[ProviderRegistry, Depends(get_provider_registry)]
BreakersDep = Annotated[CircuitBreakerRegistry, Depends(get_circuit_breakers)]
ClassifierDep = Annotated[PromptComplexityClassifier, Depends(get_complexity_classifier)]


def get_executor(
    settings: SettingsDep, registry: RegistryDep, breakers: BreakersDep
) -> ResilientExecutor:
    """Return the executor that serves completions with retries and fallback."""
    return build_executor(settings, registry, breakers)


ExecutorDep = Annotated[ResilientExecutor, Depends(get_executor)]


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
    http_request: Request,
    response: Response,
    settings: SettingsDep,
    executor: ExecutorDep,
    catalog: PricingDep,
    classifier: ClassifierDep,
    provider_name: Annotated[str | None, Header(alias=PROVIDER_HEADER)] = None,
) -> ChatCompletionResponse | StreamingResponse:
    """Serve an OpenAI-compatible chat completion, as a stream if the request asks for one.

    The X-Aegis-Provider request header pins the request to a registered provider. Without it, the
    default provider serves the request and the fallback providers take over if it fails.

    The X-Aegis-Cost-USD response header has the cost, if it is known. The cost of a stream is only
    known at its end, so it is logged instead.

    The X-Aegis-Complexity response header tells how demanding the request is. This is only an
    observation: it does not change which provider or model serves the request.
    """
    resolved = request.model_copy(update={"model": request.model or settings.default_model})
    log_context = http_request.state.log_context
    log_context.update(model=resolved.model, stream=resolved.stream)
    complexity_headers: dict[str, str] = {}
    if settings.complexity_classifier_enabled:
        # Classified before any provider is called, so that failed requests are logged with it too.
        complexity = classifier.classify(resolved)
        log_context.update(complexity_context(complexity))
        complexity_headers[COMPLEXITY_HEADER] = complexity.level.value

    if resolved.stream:
        # This waits for the first chunk, so that earlier errors still get their HTTP status.
        streamed = await executor.execute_stream(resolved, provider_name, log_context)
        log_context["ttft_ms"] = elapsed_ms(http_request.state.started_at)
        return ChatStreamResponse(
            streamed.stream,
            {**_routing_headers(streamed), **complexity_headers},
            log_context,
            include_usage=resolved.wants_stream_usage,
            calculate_cost=partial(calculate_cost, catalog, streamed.provider_name),
        )

    result = await executor.execute(resolved, provider_name, log_context)
    model, usage = result.response.model, result.response.usage
    cost = calculate_cost(catalog, result.provider_name, model, usage)
    log_context.update(completion_context(usage, cost), model=model)
    response.headers.update({**_routing_headers(result), **complexity_headers})
    if cost is not None:
        response.headers[COST_HEADER] = format_usd(cost.total_cost_usd)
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
