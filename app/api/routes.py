"""HTTP routes. No logic here: they build the command and call the use case."""

from fastapi import APIRouter, Depends, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST

from app.api.schemas import (
    ErrorResponse,
    IntentResponse,
    LiveResponse,
    ReadyResponse,
    ReloadResponse,
    build_request_model,
)
from app.api.security import require_admin
from app.core.config import Settings
from app.domain.models import CustomerMessage


def errors(*statuses: int) -> dict:
    return {status: {"model": ErrorResponse} for status in statuses}


def build_router(settings: Settings) -> APIRouter:
    router = APIRouter()
    intent_request = build_request_model(settings.max_text_length, settings.max_batch_size)

    # `async` on purpose: inference runs on the event loop. It takes ~3 ms per message (about 110 ms for the largest
    # batch allowed), and handing it to the thread pool made ten concurrent requests fight for the GIL: p95 went
    # from ~35 ms to over 50 ms (specs/LAB-120, research R6). Loading a model stays in the thread pool.
    @router.post("/v1/intent", response_model=IntentResponse, responses=errors(413, 422, 500, 503))
    async def classify_intent(body: intent_request, request: Request) -> IntentResponse:
        messages = [CustomerMessage(message.text, message.language) for message in body.messages]
        return IntentResponse.of(request.app.state.classify(messages))

    @router.post(
        "/admin/reload",
        response_model=ReloadResponse,
        responses=errors(401, 403, 500, 502),
        dependencies=[Depends(require_admin)],
    )
    def reload_model(request: Request) -> ReloadResponse:
        return ReloadResponse.of(request.app.state.models.reload())

    @router.get("/health/live", response_model=LiveResponse)
    def live() -> LiveResponse:
        return LiveResponse()

    @router.get(
        "/health/ready",
        response_model=ReadyResponse,
        response_model_exclude_none=True,
        responses={503: {"model": ReadyResponse}},
    )
    def ready(request: Request, response: Response) -> ReadyResponse:
        models = request.app.state.models
        model = models.current()
        if model is None:
            response.status_code = 503
            return ReadyResponse(status="DOWN", reason=models.reason)
        return ReadyResponse(status="UP", model_version=model.version)

    @router.get("/metrics", include_in_schema=False)
    def metrics(request: Request) -> Response:
        return Response(request.app.state.telemetry.render(), media_type=CONTENT_TYPE_LATEST)

    return router
