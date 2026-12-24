from typing import Annotated

from fastapi import Depends, FastAPI
from pydantic import BaseModel

from aegis_ai import __version__
from aegis_ai.api.routes import router
from aegis_ai.core.config import Settings, get_settings


class HealthResponse(BaseModel):
    status: str
    service: str
    env: str
    version: str


app = FastAPI(title=get_settings().app_name, version=__version__)
app.include_router(router)


@app.get("/health")
def health(settings: Annotated[Settings, Depends(get_settings)]) -> HealthResponse:
    """Report service liveness and build information."""
    return HealthResponse(
        status="ok",
        service=settings.app_name,
        env=settings.app_env,
        version=__version__,
    )
