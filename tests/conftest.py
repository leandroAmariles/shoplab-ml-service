"""Deterministic fake model and loader. Nothing here imports MLflow."""

import re
import threading

import pytest

from app.application.ports import LoadedModel
from app.core.config import Settings
from app.domain.errors import ModelLoadError
from app.domain.models import INTENTS, IntentPrediction, UnavailableReason

KEYWORDS = {"pedido": "pedido", "devol": "politica", "producto": "producto", "atendente": "escalado", "hola": "charla"}
# Fixtures of the loader tests, registered here for every test module.
from tests.loader_support import disk_loader, registry  # noqa: E402, F401

ADMIN_TOKEN = "test-admin-token"


def fake_mask(text: str) -> str:
    text = re.sub(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", "[EMAIL]", text)
    return re.sub(r"\d{8,}", "[PHONE]", text)


def prediction_for(text: str, chosen: str | None = None) -> IntentPrediction:
    chosen = chosen or next((intent for word, intent in KEYWORDS.items() if word in text.lower()), "producto")
    return IntentPrediction(chosen, {intent: 0.8 if intent == chosen else 0.05 for intent in INTENTS})


class FakeModel:
    """Records what it receives. `chosen` forces the intent, to tell versions apart."""

    def __init__(self, version: str, chosen: str | None = None):
        self.version = version
        self.chosen = chosen
        self.seen: list[list[str]] = []
        self.failure: Exception | None = None
        self.on_predict = lambda: None
        self.loaded = LoadedModel(version=version, mask=fake_mask, predict=self.predict)

    def predict(self, texts):
        self.seen.append(list(texts))
        self.on_predict()
        if self.failure:
            raise self.failure
        return [prediction_for(text, self.chosen) for text in texts]


class FakeLoader:
    """`version` is the champion; `reason` makes the registry or the load fail."""

    def __init__(self, version: str = "1"):
        self.version = version
        self.reason: UnavailableReason | None = None
        self.attempts = 0
        self.models: dict[str, FakeModel] = {}
        self.gate = threading.Event()
        self.gate.set()

    def champion_version(self) -> str:
        self.attempts += 1
        if self.reason in (UnavailableReason.REGISTRY_UNAVAILABLE, UnavailableReason.NO_CHAMPION):
            raise ModelLoadError(self.reason, "FakeError")
        return self.version

    def load(self, version: str) -> LoadedModel:
        self.gate.wait(timeout=5)
        if self.reason:
            raise ModelLoadError(self.reason, "FakeError")
        return self.models.setdefault(version, FakeModel(version)).loaded


@pytest.fixture
def settings() -> Settings:
    return Settings(admin_token=ADMIN_TOKEN, load_retry_max_seconds=0.05)


@pytest.fixture
def loader() -> FakeLoader:
    return FakeLoader()


def build_app(settings, loader, loaded: bool = True):
    from app.main import create_app

    app = create_app(settings, loader)
    if loaded:
        assert app.state.models.load("startup")
    return app


@pytest.fixture
def client(settings, loader):
    """A service with version 1 loaded. The lifespan is not run, so nothing happens in the background."""
    from fastapi.testclient import TestClient

    return TestClient(build_app(settings, loader))
