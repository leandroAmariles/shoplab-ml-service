import time

import pytest
from fastapi.testclient import TestClient

from app.domain.models import UnavailableReason
from tests.conftest import build_app


def test_live_is_up_whatever_happens_to_the_model(settings, loader):
    loader.reason = UnavailableReason.REGISTRY_UNAVAILABLE
    client = TestClient(build_app(settings, loader, loaded=False))

    response = client.get("/health/live")

    assert (response.status_code, response.json()) == (200, {"status": "UP"})


def test_ready_reports_the_version(client):
    response = client.get("/health/ready")

    assert (response.status_code, response.json()) == (200, {"status": "UP", "modelVersion": "1"})


@pytest.mark.parametrize("reason", list(UnavailableReason)[1:])
def test_not_ready_gives_only_the_reason_and_cannot_classify(settings, loader, reason):
    loader.reason = reason
    app = build_app(settings, loader, loaded=False)
    app.state.models.load("startup")
    client = TestClient(app)

    response = client.get("/health/ready")

    assert (response.status_code, response.json()) == (503, {"status": "DOWN", "reason": reason})
    assert client.post("/v1/intent", json={"messages": [{"text": "hola"}]}).status_code == 503


def test_the_lifespan_loads_the_model_on_its_own(settings, loader):
    with TestClient(build_app(settings, loader, loaded=False)) as client:
        deadline = time.monotonic() + 2
        while client.get("/health/ready").status_code != 200 and time.monotonic() < deadline:
            time.sleep(0.01)

        assert client.get("/health/ready").json()["modelVersion"] == "1"
