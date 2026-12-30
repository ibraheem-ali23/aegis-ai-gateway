from typing import Any

import httpx

from aegis_ai.core.config import Settings
from aegis_ai.providers.base import BaseLLMProvider, ProviderNotFoundError
from aegis_ai.providers.gemini import GeminiProvider
from aegis_ai.providers.mock import MockLLMProvider
from aegis_ai.providers.ollama import OllamaProvider
from aegis_ai.providers.openai import OpenAIProvider


class ProviderRegistry:
    """Providers available to the gateway, keyed by name and kept in registration order."""

    def __init__(self) -> None:
        self._providers: dict[str, BaseLLMProvider] = {}

    def register(self, provider: BaseLLMProvider) -> None:
        """Add a provider, replacing any existing one with the same name."""
        self._providers[provider.name] = provider

    def get(self, name: str) -> BaseLLMProvider:
        """Return the named provider or raise ProviderNotFoundError."""
        try:
            return self._providers[name]
        except KeyError:
            raise ProviderNotFoundError(f"Provider '{name}' is not registered") from None

    def list_names(self) -> list[str]:
        return list(self._providers)

    def get_default(self, default_name: str) -> BaseLLMProvider:
        """Return the provider configured as the default."""
        return self.get(default_name)


def build_provider_registry(
    settings: Settings, *, client: httpx.AsyncClient | None = None
) -> ProviderRegistry:
    """Register the mock provider and every real provider that is configured.

    The providers share the given client but do not close it. Without one, they open a new client
    for each call.
    """
    options: dict[str, Any] = {
        "timeout": settings.provider_timeout_seconds,
        "stream_chunk_timeout": settings.stream_chunk_timeout_seconds,
        "client": client,
    }
    registry = ProviderRegistry()
    registry.register(MockLLMProvider())
    if settings.openai_api_key:
        registry.register(
            OpenAIProvider(
                api_key=settings.openai_api_key,
                base_url=settings.openai_base_url,
                default_model=settings.openai_default_model,
                **options,
            )
        )
    if settings.gemini_api_key:
        registry.register(
            GeminiProvider(
                api_key=settings.gemini_api_key,
                base_url=settings.gemini_base_url,
                default_model=settings.gemini_default_model,
                **options,
            )
        )
    if settings.ollama_base_url:
        registry.register(
            OllamaProvider(
                base_url=settings.ollama_base_url,
                default_model=settings.ollama_default_model,
                **options,
            )
        )
    return registry
