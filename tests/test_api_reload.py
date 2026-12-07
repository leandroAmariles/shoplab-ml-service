import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.domain.models import UnavailableReason
from tests.conftest import ADMIN_TOKEN, FakeModel, build_app

AUTHORIZED = {"Authorization": f"Bearer {ADMIN_TOKEN}"}


def classify(client):
    return client.post("/v1/intent", json={"messages": [{"text": "hola"}]})


def reload(client, headers=None):
    return client.post("/admin/reload", headers=AUTHORIZED if headers is None else headers)


def test_it_moves_to_the_new_champion(client, loader):
    loader.version = "2"

    response = reload(client)

    assert response.status_code == 200
    assert response.json() == {"previousVersion": "1", "currentVersion": "2", "changed": True}
    assert classify(client).json()["modelVersion"] == "2"


def test_the_same_champion_is_not_a_change(client):
    assert reload(client).json() == {"previousVersion": "1", "currentVersion": "1", "changed": False}


def test_it_can_go_back_to_an_earlier_version(client, loader):
    loader.version = "2"
    reload(client)
    loader.version = "1"

    assert reload(client).json() == {"previousVersion": "2", "currentVersion": "1", "changed": True}


def test_the_first_load_through_reload_has_no_previous_version(settings, loader):
    client = TestClient(build_app(settings, loader, loaded=False))

    assert reload(client).json() == {"previousVersion": None, "currentVersion": "1", "changed": True}


@pytest.mark.parametrize("reason", list(UnavailableReason)[1:])
def test_a_failed_reload_keeps_the_model(client, loader, reason):
    loader.version, loader.reason = "2", reason

    response = reload(client)

    assert response.status_code == 502
    assert response.json() == {"code": "SLHD_ML_00006", "message": "Model reload failed", "detail": reason}
    assert classify(client).json()["modelVersion"] == "1"
    assert client.get("/health/ready").status_code == 200


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": "Bearer wrong"},
        {"Authorization": ADMIN_TOKEN},
        {"Authorization": f"Basic {ADMIN_TOKEN}"},
        {"Authorization": "Bearer "},
        {"Authorization": "Bearer contraseña".encode("latin-1")},
    ],
    ids=["missing", "wrong", "no-scheme", "basic", "empty", "non-ascii"],
)
def test_without_the_credential_nothing_changes(client, loader, headers):
    loader.version = "2"

    response = reload(client, headers)

    assert response.status_code == 401
    assert response.json()["code"] == "SLHD_ML_00003"
    assert classify(client).json()["modelVersion"] == "1"


def test_without_a_configured_credential_reload_is_disabled(loader):
    client = TestClient(build_app(Settings(admin_token=None), loader))
    loader.version = "2"

    response = reload(client)

    assert response.status_code == 403
    assert response.json() == {"code": "SLHD_ML_00004", "message": "Model reload is disabled"}
    assert classify(client).json()["modelVersion"] == "1"


def test_simultaneous_reloads_run_one_at_a_time(client, loader):
    running, overlaps, guard = [], [], threading.Lock()
    original = loader.load

    def slow_load(version):
        with guard:
            overlaps.append(len(running))
            running.append(version)
        threading.Event().wait(0.02)
        with guard:
            running.pop()
        return original(version)

    loader.load = slow_load
    loader.version = "2"

    with ThreadPoolExecutor(4) as pool:
        statuses = list(pool.map(lambda _: reload(client).status_code, range(4)))

    assert statuses == [200] * 4
    assert overlaps == [0] * 4


def test_classifications_during_a_reload_neither_fail_nor_mix_versions(client, loader):
    loader.models["2"] = FakeModel("2", chosen="escalado")
    loader.version = "2"
    loader.gate.clear()
    body = {"messages": [{"text": "hola"}, {"text": "mi pedido"}]}

    with ThreadPoolExecutor(1) as pool:
        pending = pool.submit(reload, client)
        during = [client.post("/v1/intent", json=body) for _ in range(5)]
        loader.gate.set()
        assert pending.result().status_code == 200
    after = client.post("/v1/intent", json=body)

    assert [r.status_code for r in during] == [200] * 5
    assert {r.json()["modelVersion"] for r in during} == {"1"}
    assert {result["intent"] for result in after.json()["results"]} == {"escalado"}
    assert after.json()["modelVersion"] == "2"
