import logging
import math
from collections.abc import Mapping
from http import HTTPStatus
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException

from aegis_ai.core.logging import get_request_id, redact
from aegis_ai.providers import (
    GatewayOverloadedError,
    ProviderError,
    ProviderNotFoundError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from aegis_ai.resilience import CircuitBreakerOpenError

logger = logging.getLogger(__name__)


class ErrorDetail(BaseModel):
    message: str
    type: str
    # The request field that caused the error.
    param: str | None = None
    code: str
    request_id: str | None = Field(default_factory=get_request_id)


class ErrorResponse(BaseModel):
    """Body of every failed request, in the format that OpenAI clients expect."""

    error: ErrorDetail


# Describes the error format in the API documentation of every route.
ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    "default": {"model": ErrorResponse, "description": "The request failed"}
}


# Status, type, and code of each error. A subclass has to come before its base class.
_GATEWAY_ERRORS: list[tuple[type[Exception], int, str, str]] = [
    (ProviderNotFoundError, 404, "not_found_error", "provider_not_found"),
    (CircuitBreakerOpenError, 503, "service_unavailable_error", "circuit_breaker_open"),
    (GatewayOverloadedError, 503, "service_unavailable_error", "gateway_overloaded"),
    (ProviderTimeoutError, 504, "timeout_error", "provider_timeout"),
    (ProviderUnavailableError, 502, "api_error", "provider_unavailable"),
    (ProviderError, 502, "api_error", "provider_error"),
]
_HTTP_CODES = {
    400: "bad_request",
    404: "not_found",
    405: "method_not_allowed",
    413: "content_too_large",
}


def describe_error(error: Exception) -> tuple[int, ErrorDetail]:
    """Return the HTTP status and the error object for a request that could not be served.

    The messages of gateway errors are meant for clients. Any other exception may quote the request
    or reveal internals, so its message is withheld.
    """
    for error_class, status, error_type, code in _GATEWAY_ERRORS:
        if isinstance(error, error_class):
            message = redact(str(error)) or HTTPStatus(status).phrase
            return status, ErrorDetail(message=message, type=error_type, code=code)
    return 500, ErrorDetail(
        message="Internal server error", type="server_error", code="internal_server_error"
    )


def error_context(detail: ErrorDetail) -> dict[str, str]:
    """Return what to log about an error, including the message, which is written for clients."""
    return {"error_code": detail.code, "error_message": detail.message}


def log_unexpected_error(error: Exception) -> None:
    """Record an exception that points to a bug in the gateway."""
    logger.error("unhandled_exception", exc_info=error)


def register_error_handlers(app: FastAPI) -> None:
    """Make the application answer every failed request with an ErrorResponse."""
    app.add_exception_handler(RequestValidationError, _handle_validation_error)
    app.add_exception_handler(HTTPException, _handle_http_exception)
    app.add_exception_handler(ProviderError, _handle_gateway_error)
    app.add_exception_handler(GatewayOverloadedError, _handle_gateway_error)
    app.add_exception_handler(Exception, _handle_unexpected_error)


async def _handle_validation_error(request: Request, error: RequestValidationError) -> JSONResponse:
    # Only the location and the message may be used. The rest quotes the rejected input, which can
    # be the prompt.
    first = error.errors()[0]
    # The location starts with the part of the request, such as "body". For invalid JSON, it goes
    # on with a position in the text instead of a field.
    fields = [] if first["type"] == "json_invalid" else first["loc"][1:]
    param = ".".join(str(field) for field in fields) or None
    reason = first["msg"].removeprefix("Value error, ")
    detail = ErrorDetail(
        message=redact(f"{param or 'request body'}: {reason}"),
        type="invalid_request_error",
        param=param,
        code="validation_error",
    )
    return _respond(request, 422, detail)


async def _handle_http_exception(request: Request, error: HTTPException) -> JSONResponse:
    status = error.status_code
    if status == 404:
        error_type = "not_found_error"
    elif status >= 500:
        error_type = "server_error"
    else:
        error_type = "invalid_request_error"
    detail = ErrorDetail(
        message=redact(str(error.detail)),
        type=error_type,
        code=_HTTP_CODES.get(status, f"http_{status}"),
    )
    return _respond(request, status, detail, error.headers)


async def _handle_gateway_error(
    request: Request, error: ProviderError | GatewayOverloadedError
) -> JSONResponse:
    status, detail = describe_error(error)
    retry_after: float | None = getattr(error, "retry_after", None)
    if retry_after is None:
        return _respond(request, status, detail)
    headers = {"Retry-After": str(max(1, math.ceil(retry_after)))}
    return _respond(request, status, detail, headers)


async def _handle_unexpected_error(request: Request, error: Exception) -> JSONResponse:
    log_unexpected_error(error)
    return _respond(request, *describe_error(error))


def _respond(
    request: Request, status: int, detail: ErrorDetail, headers: Mapping[str, str] | None = None
) -> JSONResponse:
    request.state.log_context.update(error_context(detail))
    return JSONResponse(ErrorResponse(error=detail).model_dump(), status, headers)
