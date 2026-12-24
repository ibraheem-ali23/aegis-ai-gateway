from aegis_ai.providers.base import BaseLLMProvider, ProviderNotFoundError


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
