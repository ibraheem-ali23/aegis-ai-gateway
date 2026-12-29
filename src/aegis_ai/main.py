from typing import Annotated

from fastapi import Depends, FastAPI
from pydantic import BaseModel

from aegis_ai import __version__
from aegis_ai.api.routes import router
from aegis_ai.core.config import Settings, get_settings
from aegis_ai.providers import build_provider_registry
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
    """Create the application with its own providers and circuit breakers.

    Both live as long as the application, because circuit state has to persist across requests.
    """
    settings = get_settings()
    app = FastAPI(title=settings.app_name, version=__version__)
    app.state.provider_registry = build_provider_registry(settings)
    app.state.circuit_breakers = build_circuit_breakers(settings)
    app.include_router(router)
    app.add_api_route("/health", health, methods=["GET"])
    return app


app = create_app()
