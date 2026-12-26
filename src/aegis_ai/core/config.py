from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings, read from environment variables and an optional .env file."""

    # Empty variables count as unset, so a copied .env.example keeps the defaults below.
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", env_ignore_empty=True)

    app_name: str = "aegis-ai-gateway"
    app_env: str = "development"
    log_level: str = "INFO"
    log_prompts: bool = False

    default_provider: str = "mock"
    default_model: str = "auto"
    provider_timeout_seconds: float = Field(default=30.0, gt=0)

    # API keys are left out of repr so they cannot leak through logs or tracebacks.
    openai_api_key: str | None = Field(default=None, repr=False)
    openai_base_url: str = "https://api.openai.com/v1"
    openai_default_model: str = "gpt-4o-mini"

    gemini_api_key: str | None = Field(default=None, repr=False)
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    gemini_default_model: str = "gemini-3.6-flash"

    ollama_base_url: str | None = None
    ollama_default_model: str = "llama3.2"


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings instance."""
    return Settings()
