"""ShopLab Helpdesk ml-service: serves the registered intent classifier. It stores nothing (specs/LAB-120)."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.errors import register_error_handlers, rejected
from app.api.middleware import RequestContextMiddleware
from app.api.routes import build_router
from app.application.classify import ClassifyMessages
from app.application.model_manager import ModelManager
from app.application.ports import ModelLoader
from app.core.config import Settings, get_settings
from app.core.limits import BodyLimitMiddleware
from app.core.logging import configure_logging
from app.core.metrics import Telemetry
from app.domain.errors import PayloadTooLargeError
from app.infrastructure.mlflow_loader import MlflowModelLoader


def create_app(settings: Settings | None = None, loader: ModelLoader | None = None) -> FastAPI:
    configure_logging()
    settings = settings or get_settings()
    loader = loader or MlflowModelLoader.connected_to(settings.tracking_uri, settings.model_name, settings.model_alias)
    telemetry = Telemetry()
    models = ModelManager(loader, telemetry, retry_max_seconds=settings.load_retry_max_seconds)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        # In the background: the service is alive (and answers "not ready") while the first model is loading.
        models.start()
        yield
        models.stop()

    app = FastAPI(title="ShopLab Helpdesk ML Service", version="1.0.0", lifespan=lifespan)
    app.state.settings = settings
    app.state.models = models
    app.state.classify = ClassifyMessages(models, telemetry)
    app.state.telemetry = telemetry
    register_error_handlers(app)
    app.include_router(build_router(settings))
    # The last one added is the outermost: every answer, also a 413, carries the request id.
    app.add_middleware(
        BodyLimitMiddleware,
        max_bytes=settings.max_body_bytes,
        reject=lambda: rejected(PayloadTooLargeError(), telemetry),
    )
    app.add_middleware(RequestContextMiddleware, telemetry=telemetry)
    return app


app = create_app()
