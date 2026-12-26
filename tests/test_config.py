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


def test_timeout_must_be_positive() -> None:
    with pytest.raises(ValidationError):
        Settings(provider_timeout_seconds=0)


def test_api_keys_are_hidden_from_repr() -> None:
    settings = Settings(openai_api_key="openai-test-key", gemini_api_key="gemini-test-key")

    assert "test-key" not in repr(settings)
    assert "test-key" not in str(settings)
