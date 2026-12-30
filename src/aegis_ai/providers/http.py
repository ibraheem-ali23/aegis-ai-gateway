import json
import math
import ssl
import time
from abc import abstractmethod
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from functools import lru_cache
from http.cookiejar import CookieJar, DefaultCookiePolicy
from typing import Any
from uuid import uuid4

import httpx

from aegis_ai.core.config import Settings
from aegis_ai.providers.base import (
    BaseLLMProvider,
    GatewayOverloadedError,
    ProviderError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from aegis_ai.providers.model_map import resolve_model
from aegis_ai.schemas import (
    ChatChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    ResponseMessage,
    ToolCall,
    UsageInfo,
)


@lru_cache
def get_ssl_context() -> ssl.SSLContext:
    """Return the process-wide TLS configuration.

    Loading the CA certificates is slow and blocks the event loop, so it must not happen per call.
    """
    return httpx.create_ssl_context()


def create_http_client(settings: Settings) -> httpx.AsyncClient:
    """Create the client that all providers share, so that they can reuse connections."""
    return httpx.AsyncClient(
        limits=httpx.Limits(
            max_connections=settings.http_max_connections,
            max_keepalive_connections=settings.http_max_keepalive_connections,
        ),
        timeout=httpx.Timeout(
            settings.provider_timeout_seconds, pool=settings.http_pool_timeout_seconds
        ),
        verify=get_ssl_context(),
        # Requests of different users share this client, so no cookies are kept between them.
        cookies=CookieJar(DefaultCookiePolicy(allowed_domains=[])),
    )


class HTTPLLMProvider(BaseLLMProvider):
    """Base for providers reached over HTTP.

    Subclasses translate payloads; this class owns transport and error mapping. Error messages end
    up in client responses, so they never include URLs, credentials, or upstream response bodies.
    """

    health_path: str

    def __init__(
        self,
        *,
        base_url: str,
        default_model: str,
        timeout: float = 30.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.default_model = default_model
        self.timeout = timeout
        self._client = client
        # Loaded here rather than on the first call, which would block all other requests.
        self._ssl_context = get_ssl_context()

    @abstractmethod
    def _build_request(
        self, request: ChatCompletionRequest, model: str
    ) -> tuple[str, dict[str, Any]]:
        """Return the upstream path and JSON payload for a chat request."""

    @abstractmethod
    def _parse_response(self, body: dict[str, Any], model: str) -> ChatCompletionResponse:
        """Translate an upstream JSON body into the gateway schema."""

    def _headers(self) -> dict[str, str]:
        return {}

    async def complete(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        model = resolve_model(self.name, request.model, self.default_model)
        path, payload = self._build_request(request, model)

        response = await self._send("POST", path, payload)
        self._raise_for_status(response)
        try:
            return self._parse_response(response.json(), model)
        except (AttributeError, IndexError, KeyError, TypeError, ValueError) as error:
            raise ProviderError(f"{self.name} returned a malformed response") from error

    async def health_check(self) -> bool:
        try:
            response = await self._send("GET", self.health_path)
        except (ProviderError, GatewayOverloadedError):
            return False
        return response.is_success

    @asynccontextmanager
    async def _http_client(self) -> AsyncIterator[httpx.AsyncClient]:
        if self._client is not None:
            yield self._client
        else:
            async with httpx.AsyncClient(verify=self._ssl_context) as client:
                yield client

    async def _send(
        self, method: str, path: str, payload: dict[str, Any] | None = None
    ) -> httpx.Response:
        with self._map_transport_errors():
            async with self._http_client() as client:
                return await client.request(
                    method,
                    f"{self.base_url}{path}",
                    json=payload,
                    headers=self._headers(),
                    timeout=self._timeouts(client),
                )

    def _timeouts(self, client: httpx.AsyncClient) -> httpx.Timeout:
        # Waiting for a free connection is limited by the client that owns the pool.
        return httpx.Timeout(self.timeout, pool=client.timeout.pool)

    @contextmanager
    def _map_transport_errors(self) -> Iterator[None]:
        try:
            yield
        except httpx.PoolTimeout as error:
            # This is a TimeoutException too, but the provider was never contacted.
            raise GatewayOverloadedError(
                "The gateway has no free connection to a provider", retry_after=1.0
            ) from error
        except httpx.TimeoutException as error:
            raise ProviderTimeoutError(
                f"{self.name} did not respond within {self.timeout:g} seconds"
            ) from error
        except httpx.RequestError as error:
            raise ProviderUnavailableError(f"{self.name} could not be reached") from error
        except httpx.InvalidURL as error:
            raise ProviderError(f"{self.name} has an invalid base URL") from error

    def _raise_for_status(self, response: httpx.Response) -> None:
        if response.is_success:
            return
        message = f"{self.name} returned HTTP {response.status_code}"
        if response.status_code in (
            httpx.codes.TOO_MANY_REQUESTS,
            httpx.codes.SERVICE_UNAVAILABLE,
        ):
            retry_after = parse_retry_after(response.headers.get("Retry-After"))
            raise ProviderUnavailableError(message, retry_after=retry_after)
        if response.is_server_error:
            raise ProviderUnavailableError(message)
        raise ProviderError(message)

    def _decode_arguments(self, tool_call: ToolCall) -> dict[str, Any]:
        """Decode tool call arguments for APIs that expect an object instead of a JSON string."""
        try:
            arguments = json.loads(tool_call.function.arguments or "{}")
        except ValueError:
            arguments = None
        if not isinstance(arguments, dict):
            raise ProviderError(f"{self.name} requires tool call arguments to be a JSON object")
        return arguments

    def _single_choice_response(
        self,
        *,
        model: str,
        content: str,
        tool_calls: list[ToolCall],
        finish_reason: str,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> ChatCompletionResponse:
        """Build a response for APIs that return one reply and no OpenAI-style envelope."""
        return ChatCompletionResponse(
            id=new_id("chatcmpl-"),
            created=int(time.time()),
            model=model,
            provider=self.name,
            choices=[
                ChatChoice(
                    message=ResponseMessage(content=content, tool_calls=tool_calls or None),
                    finish_reason="tool_calls" if tool_calls else finish_reason,
                )
            ],
            usage=UsageInfo(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            ),
        )


def parse_retry_after(value: str | None, now: datetime | None = None) -> float | None:
    """Return the seconds a Retry-After header asks to wait, or None if it is missing or invalid."""
    if not value:
        return None
    try:
        seconds = float(value)
    except ValueError:
        try:
            retry_at = parsedate_to_datetime(value)
        except (ValueError, OverflowError):
            return None
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=UTC)
        seconds = (retry_at - (now or datetime.now(UTC))).total_seconds()
    return seconds if 0 <= seconds < math.inf else None


def new_id(prefix: str) -> str:
    return f"{prefix}{uuid4().hex}"


def encode_arguments(arguments: Any) -> str:
    """Encode tool call arguments as the JSON string used by the OpenAI format."""
    return arguments if isinstance(arguments, str) else json.dumps(arguments, ensure_ascii=False)


def tool_names_by_id(messages: list[ChatMessage]) -> dict[str, str]:
    """Map tool call IDs to function names, for APIs that match tool results by name."""
    return {
        call.id: call.function.name for message in messages for call in message.tool_calls or []
    }


def requested_json_schema(response_format: dict[str, Any]) -> dict[str, Any] | None:
    """Return the schema of a json_schema response format, if it has one."""
    definition = response_format.get("json_schema")
    return definition.get("schema") if isinstance(definition, dict) else None
