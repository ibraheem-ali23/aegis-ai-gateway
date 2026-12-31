from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI
from pydantic import BaseModel

from aegis_ai import __version__
from aegis_ai.api.errors import register_error_handlers
from aegis_ai.api.routes import router
from aegis_ai.core.config import Settings, get_settings
from aegis_ai.core.logging import configure_logging
from aegis_ai.providers import build_provider_registry, create_http_client
from aegis_ai.resilience import build_circuit_breakers


class HealthResponse(BaseModel):
    status: str
    service: str
    env: str
    version: str


def health(settings: Annotated[Settings, Depends(get_settings)]) -> HealthResponse:
    """Report service liveness and build information."""
    return HealthResponse(
        status="ok",
        service=settings.app_name,
        env=settings.app_env,
        version=__version__,
    )


def create_app() -> FastAPI:
    """Create the application with its own circuit breakers, HTTP client, and providers.

    All of them live as long as the application, because circuit state and open connections have to
    persist across requests. The client belongs to the event loop of the server, so it is created
    with the providers on startup and closed on shutdown.
    """
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_format)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        client = create_http_client(settings)
        try:
            app.state.http_client = client
            app.state.provider_registry = build_provider_registry(settings, client=client)
            yield
        finally:
            await client.aclose()

    app = FastAPI(title=settings.app_name, version=__version__, lifespan=lifespan)
    app.state.circuit_breakers = build_circuit_breakers(settings)
    register_error_handlers(app)
    app.include_router(router)
    app.add_api_route("/health", health, methods=["GET"])
    return app


app = create_app()
