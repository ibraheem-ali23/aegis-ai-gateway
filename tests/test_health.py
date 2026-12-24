from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from aegis_ai import __version__
from aegis_ai.core.config import Settings, get_settings
from aegis_ai.main import app


@pytest.fixture
def client() -> Iterator[TestClient]:
    # Fixed settings keep the assertions independent of the local environment and .env file.
    app.dependency_overrides[get_settings] = lambda: Settings(
        app_name="aegis-test", app_env="testing"
    )
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def test_health_returns_exact_payload(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/json"
    assert response.json() == {
        "status": "ok",
        "service": "aegis-test",
        "env": "testing",
        "version": __version__,
    }


def test_health_schema_is_published(client: TestClient) -> None:
    schema = client.get("/openapi.json").json()

    health = schema["components"]["schemas"]["HealthResponse"]
    assert set(health["required"]) == {"status", "service", "env", "version"}
    assert all(field["type"] == "string" for field in health["properties"].values())
