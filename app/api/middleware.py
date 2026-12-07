"""Correlation of each request and containment of unexpected failures."""

import time
import uuid

from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.api.errors import unexpected_error_response
from app.core.logging import accepted_request_id, request_id, trace_id, trace_id_of
from app.core.metrics import Telemetry

REQUEST_ID_HEADER = "X-Request-Id"
MEASURED_PATH = "/v1/intent"


class RequestContextMiddleware:
    """Pure ASGI, so an unexpected error is answered here and never re-raised to the server, which would log it whole."""

    def __init__(self, app: ASGIApp, telemetry: Telemetry):
        self.app = app
        self.telemetry = telemetry

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        current = accepted_request_id(headers.get(REQUEST_ID_HEADER)) or uuid.uuid4().hex
        request_token = request_id.set(current)
        trace_token = trace_id.set(trace_id_of(headers.get("traceparent")))
        status: int | None = None
        began = time.perf_counter()

        async def send_with_id(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                MutableHeaders(scope=message)[REQUEST_ID_HEADER] = current
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        except Exception as error:
            response = unexpected_error_response(error, self.telemetry)
            if status is None:
                await response(scope, receive, send_with_id)
        finally:
            if scope["path"] == MEASURED_PATH and status is not None:
                self.telemetry.request_finished(status, time.perf_counter() - began)
            request_id.reset(request_token)
            trace_id.reset(trace_token)
