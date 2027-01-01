from pathlib import Path

import pytest
from pydantic import ValidationError

from aegis_ai.core.config import Settings

ENV_EXAMPLE = Path(__file__).parent.parent / ".env.example"


def test_privacy_and_provider_defaults() -> None:
    settings = Settings()

    assert settings.log_prompts is False
    assert settings.default_provider == "mock"
    assert settings.openai_api_key is None
    assert settings.gemini_api_key is None
    assert settings.ollama_base_url is None


def test_default_models() -> None:
    settings = Settings()

    assert settings.openai_default_model == "gpt-6-luna"
    assert settings.gemini_default_model == "gemini-3.6-flash"
    assert settings.ollama_default_model == "llama3.2"


def test_env_example_matches_defaults() -> None:
    lines = ENV_EXAMPLE.read_text(encoding="utf-8").splitlines()
    names = {line.split("=")[0] for line in lines if line and not line.startswith("#")}

    assert names == {field.upper() for field in Settings.model_fields}
    assert Settings(_env_file=ENV_EXAMPLE) == Settings()


def test_settings_read_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOG_PROMPTS", "true")
    monkeypatch.setenv("PROVIDER_TIMEOUT_SECONDS", "5")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434")

    settings = Settings()

    assert settings.log_prompts is True
    assert settings.provider_timeout_seconds == 5.0
    assert settings.ollama_base_url == "http://localhost:11434"


def test_connection_defaults() -> None:
    settings = Settings()

    assert settings.provider_timeout_seconds == 30.0
    assert settings.stream_chunk_timeout_seconds == 30.0
    assert settings.http_max_connections == 100
    assert settings.http_max_keepalive_connections == 20
    assert settings.http_pool_timeout_seconds == 5.0


def test_resilience_defaults() -> None:
    settings = Settings()

    assert settings.retry_max_attempts == 3
    assert settings.retry_base_delay_seconds == 0.5
    assert settings.retry_max_delay_seconds == 8.0
    assert settings.retry_jitter is True
    assert settings.request_total_deadline_seconds == 45.0
    assert settings.fallback_provider_names == ["openai", "gemini", "ollama"]


def test_circuit_breaker_defaults() -> None:
    settings = Settings()

    assert settings.circuit_breaker_failure_threshold == 5
    assert settings.circuit_breaker_recovery_timeout_seconds == 30.0
    assert settings.circuit_breaker_max_cooldown_seconds == 300.0
    assert settings.circuit_breaker_half_open_max_calls == 1
    assert settings.circuit_breaker_success_threshold == 1


def test_local_prompts_stay_local_by_default() -> None:
    assert Settings().allow_cloud_fallback_from_local is False


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("provider_timeout_seconds", 0),
        ("stream_chunk_timeout_seconds", 0),
        ("http_max_connections", 0),
        ("http_max_connections", 19),
        ("http_max_keepalive_connections", -1),
        ("http_max_keepalive_connections", 101),
        ("http_pool_timeout_seconds", 0),
        ("retry_max_attempts", 0),
        ("retry_base_delay_seconds", -0.1),
        ("retry_max_delay_seconds", -0.1),
        ("request_total_deadline_seconds", 0),
        ("circuit_breaker_failure_threshold", 0),
        ("circuit_breaker_recovery_timeout_seconds", 0),
        ("circuit_breaker_max_cooldown_seconds", 29.9),
        ("circuit_breaker_half_open_max_calls", 0),
        ("circuit_breaker_success_threshold", 0),
    ],
)
def test_out_of_range_values_are_rejected(field: str, value: float) -> None:
    with pytest.raises(ValidationError):
        Settings(**{field: value})


def test_all_connections_may_be_kept_open() -> None:
    settings = Settings(http_max_connections=5, http_max_keepalive_connections=5)

    assert settings.http_max_keepalive_connections == 5


def test_maximum_cooldown_covers_the_recovery_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "openai-test-key")
    monkeypatch.setenv("CIRCUIT_BREAKER_RECOVERY_TIMEOUT_SECONDS", "600")

    # The default maximum is too low for this recovery timeout.
    with pytest.raises(ValidationError, match="must not be lower than") as exc_info:
        Settings()
    assert "test-key" not in str(exc_info.value)

    monkeypatch.setenv("CIRCUIT_BREAKER_MAX_COOLDOWN_SECONDS", "600")
    assert Settings().circuit_breaker_max_cooldown_seconds == 600.0


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("gemini", ["gemini"]),
        (" Gemini , OPENAI,, ", ["gemini", "openai"]),
        ("none", ["none"]),
        (",", []),
    ],
)
def test_fallback_providers_are_normalized(
    monkeypatch: pytest.MonkeyPatch, value: str, expected: list[str]
) -> None:
    monkeypatch.setenv("FALLBACK_PROVIDERS", value)

    assert Settings().fallback_provider_names == expected


def test_api_keys_are_hidden_from_repr() -> None:
    settings = Settings(openai_api_key="openai-test-key", gemini_api_key="gemini-test-key")

    assert "test-key" not in repr(settings)
    assert "test-key" not in str(settings)


def test_logging_defaults() -> None:
    assert (Settings().log_level, Settings().log_format) == ("INFO", "json")


@pytest.mark.parametrize("value", ["debug", " Warning ", "CRITICAL"])
def test_log_level_is_normalized(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("LOG_LEVEL", value)

    assert Settings().log_level == value.strip().upper()


@pytest.mark.parametrize(("name", "value"), [("LOG_LEVEL", "verbose"), ("LOG_FORMAT", "xml")])
def test_unknown_logging_options_are_rejected(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)

    with pytest.raises(ValidationError, match=name.lower()):
        Settings()
