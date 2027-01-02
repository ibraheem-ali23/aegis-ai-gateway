from functools import lru_cache
from typing import Literal

from pydantic import Field, ValidationInfo, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from aegis_ai.pricing.catalog import parse_pricing_overrides

LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")


class Settings(BaseSettings):
    """Application settings, read from environment variables and an optional .env file."""

    # Empty variables count as unset, so a copied .env.example keeps the defaults below.
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", env_ignore_empty=True)

    app_name: str = "aegis-ai-gateway"
    app_env: str = "development"
    log_level: str = "INFO"
    log_format: Literal["json", "text"] = "json"
    log_prompts: bool = False

    default_provider: str = "mock"
    default_model: str = "auto"
    provider_timeout_seconds: float = Field(default=30.0, gt=0)
    # Longest pause between two parts of a streamed reply, after its first part has arrived.
    stream_chunk_timeout_seconds: float = Field(default=30.0, gt=0)

    # Limits of the connection pool that all providers share.
    http_max_connections: int = Field(default=100, ge=1)
    http_max_keepalive_connections: int = Field(default=20, ge=0)
    http_pool_timeout_seconds: float = Field(default=5.0, gt=0)

    # Attempts per provider, including the first one.
    retry_max_attempts: int = Field(default=3, ge=1)
    retry_base_delay_seconds: float = Field(default=0.5, ge=0)
    retry_max_delay_seconds: float = Field(default=8.0, ge=0)
    retry_jitter: bool = True
    # Covers every attempt, wait, and fallback of a request, but only the start of a streamed reply.
    request_total_deadline_seconds: float = Field(default=45.0, gt=0)
    fallback_providers: str = "openai,gemini,ollama"
    # Off by default, so that an outage of a local provider does not send prompts to a vendor.
    allow_cloud_fallback_from_local: bool = False

    # Consecutive failed requests, not attempts, that open the circuit of a provider.
    circuit_breaker_failure_threshold: int = Field(default=5, ge=1)
    circuit_breaker_recovery_timeout_seconds: float = Field(default=30.0, gt=0)
    # Limits the cooldown when a provider asks for a longer one with Retry-After.
    circuit_breaker_max_cooldown_seconds: float = 300.0
    circuit_breaker_half_open_max_calls: int = Field(default=1, ge=1)
    circuit_breaker_success_threshold: int = Field(default=1, ge=1)

    # API keys are left out of repr so they cannot leak through logs or tracebacks.
    openai_api_key: str | None = Field(default=None, repr=False)
    openai_base_url: str = "https://api.openai.com/v1"
    openai_default_model: str = "gpt-6-luna"

    gemini_api_key: str | None = Field(default=None, repr=False)
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    gemini_default_model: str = "gemini-3.6-flash"

    ollama_base_url: str | None = None
    ollama_default_model: str = "llama3.2"

    # Only reports how demanding a request is. It has no influence on which model serves it.
    complexity_classifier_enabled: bool = True
    # Highest complexity scores of simple and of medium requests, on a scale from 0 to 1.
    complexity_simple_max_score: float = Field(default=0.30, gt=0, lt=1)
    complexity_medium_max_score: float = Field(default=0.65, gt=0, lt=1)

    # JSON object of model names and their prices, which replace or extend the built-in ones.
    pricing_overrides_json: str | None = None

    @field_validator("log_level")
    @classmethod
    def _normalize_log_level(cls, value: str) -> str:
        level = value.strip().upper()
        if level not in LOG_LEVELS:
            raise ValueError(f"must be one of {', '.join(LOG_LEVELS)}")
        return level

    # Limits that depend on each other are checked by field validators. A model validator would put
    # all settings, including the API keys, into its error message.
    @field_validator("http_max_keepalive_connections")
    @classmethod
    def _fit_connection_limit(cls, value: int, info: ValidationInfo) -> int:
        max_connections = info.data.get("http_max_connections")
        if max_connections is not None and value > max_connections:
            raise ValueError("must not be higher than HTTP_MAX_CONNECTIONS")
        return value

    @field_validator("circuit_breaker_max_cooldown_seconds")
    @classmethod
    def _cover_recovery_timeout(cls, value: float, info: ValidationInfo) -> float:
        recovery_timeout = info.data.get("circuit_breaker_recovery_timeout_seconds")
        if recovery_timeout is not None and value < recovery_timeout:
            raise ValueError("must not be lower than CIRCUIT_BREAKER_RECOVERY_TIMEOUT_SECONDS")
        return value

    @field_validator("complexity_medium_max_score")
    @classmethod
    def _exceed_simple_score(cls, value: float, info: ValidationInfo) -> float:
        simple_max_score = info.data.get("complexity_simple_max_score")
        if simple_max_score is not None and value <= simple_max_score:
            raise ValueError("must be higher than COMPLEXITY_SIMPLE_MAX_SCORE")
        return value

    @field_validator("pricing_overrides_json")
    @classmethod
    def _check_pricing_overrides(cls, value: str | None) -> str | None:
        if value is not None:
            parse_pricing_overrides(value)
        return value

    @property
    def fallback_provider_names(self) -> list[str]:
        """Return the fallback providers in order, as normalized names."""
        names = (name.strip().lower() for name in self.fallback_providers.split(","))
        return [name for name in names if name]


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings instance."""
    return Settings()
