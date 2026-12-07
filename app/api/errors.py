"""The only place where exceptions become HTTP answers: `{code, message, detail?}` (ApiErrorResponse)."""

import logging
import traceback

from fastapi import FastAPI, Request
from fastapi.exception_handlers import http_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from app.core.metrics import Telemetry
from app.domain.errors import InternalError, InvalidRequestError, ModelUnavailableError, ServiceError

LOG = logging.getLogger("ml_service.api")
RETRY_AFTER_SECONDS = "5"
MAX_DETAIL_ENTRIES = 50


def validation_detail(errors) -> str:
    """Position, field and reason of each failure. The input and the context are never used: they quote the request."""
    entries = []
    for error in errors[:MAX_DETAIL_ENTRIES]:
        location = [part for part in error.get("loc", ()) if part != "body"]
        if error.get("type") == "extra_forbidden" and location:
            # The name of an unknown field is also text chosen by the caller.
            location[-1] = "<unknown field>"
        if error.get("type") == "json_invalid":
            location = []
        path = ""
        for part in location:
            path += f"[{part}]" if isinstance(part, int) else f".{part}" if path else str(part)
        reason = error.get("msg", "invalid value").removeprefix("Value error, ")
        entries.append(f"{path or 'body'}: {reason}")
    return "; ".join(entries)


def error_response(error: ServiceError) -> JSONResponse:
    content = {"code": error.code, "message": error.message}
    if error.detail:
        content["detail"] = error.detail
    headers = {"Retry-After": RETRY_AFTER_SECONDS} if isinstance(error, ModelUnavailableError) else None
    return JSONResponse(status_code=error.status_code, content=content, headers=headers)


def unexpected_error_response(error: Exception, telemetry: Telemetry) -> JSONResponse:
    """Logs the type and the frames, never the message of the exception: it may quote the customer's text."""
    LOG.error(
        "unexpected failure",
        extra={"fields": {"errorType": type(error).__name__, "frames": traceback.format_tb(error.__traceback__)}},
    )
    telemetry.error(InternalError.code)
    return error_response(InternalError())


def rejected(error: ServiceError, telemetry: Telemetry) -> JSONResponse:
    telemetry.error(error.code)
    LOG.info("request rejected", extra={"fields": {"code": error.code}})
    return error_response(error)


def register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(ServiceError)
    async def handle_service_error(request: Request, error: ServiceError) -> JSONResponse:
        return rejected(error, request.app.state.telemetry)

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(request: Request, error: RequestValidationError) -> JSONResponse:
        return rejected(InvalidRequestError(validation_detail(error.errors())), request.app.state.telemetry)

    @app.exception_handler(HTTPException)
    async def handle_http_error(request: Request, error: HTTPException):
        # FastAPI answers 400 on its own when the body cannot even be decoded.
        if error.status_code == 400:
            return rejected(InvalidRequestError("body: could not be read"), request.app.state.telemetry)
        return await http_exception_handler(request, error)
