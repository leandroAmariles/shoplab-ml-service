import pytest
from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families

from app.domain.models import UnavailableReason
from tests.conftest import ADMIN_TOKEN, build_app

AUTHORIZED = {"Authorization": f"Bearer {ADMIN_TOKEN}"}


def samples(client) -> dict:
    response = client.get("/metrics")
    assert response.status_code == 200
    return {
        (sample.name, tuple(sorted(sample.labels.items()))): sample.value
        for family in text_string_to_metric_families(response.text)
        for sample in family.samples
    }


def value(client, name, **labels):
    return samples(client).get((name, tuple(sorted(labels.items()))), 0)


def classify(client, *texts):
    return client.post("/v1/intent", json={"messages": [{"text": text} for text in texts]})


def test_predictions_and_confidence_by_class_and_version(client):
    classify(client, "mi pedido", "mi pedido", "hola")

    pedido = {"intent": "pedido", "model_version": "1"}
    charla = {"intent": "charla", "model_version": "1"}
    assert value(client, "ml_intent_predictions_total", **pedido) == 2
    assert value(client, "ml_intent_predictions_total", **charla) == 1
    assert value(client, "ml_intent_confidence_count", **pedido) == 2
    assert value(client, "ml_intent_confidence_sum", **pedido) == pytest.approx(1.6)


def test_latency_has_the_50_ms_bucket_and_splits_by_outcome(client, loader):
    classify(client, "hola")
    classify(client, " ")
    loader.models["1"].failure = RuntimeError()
    classify(client, "hola")

    for outcome in ("ok", "rejected", "failed"):
        assert value(client, "ml_intent_request_duration_seconds_count", outcome=outcome) == 1
    assert ("ml_intent_request_duration_seconds_bucket", (("le", "0.05"), ("outcome", "ok"))) in samples(client)


def test_errors_by_code_and_rejected_requests_are_not_predictions(client, loader):
    classify(client, " ")
    client.post("/v1/intent", content=b" " * 1048577)
    client.post("/admin/reload")
    loader.models["1"].failure = RuntimeError()
    classify(client, "hola")

    for code in ("SLHD_ML_00001", "SLHD_ML_00002", "SLHD_ML_00003", "SLHD_ML_00007"):
        assert value(client, "ml_service_errors_total", code=code) == 1
    assert not [name for name, _ in samples(client) if name == "ml_intent_predictions_total"]


def test_model_info_marks_only_the_active_version(client, loader):
    loader.version = "2"
    client.post("/admin/reload", headers=AUTHORIZED)

    active = [labels for name, labels in samples(client) if name == "ml_model_info"]

    assert active == [(("model_version", "2"),)]


def test_loads_are_counted_by_trigger_and_outcome(client, loader):
    loader.reason = UnavailableReason.NO_CHAMPION
    client.post("/admin/reload", headers=AUTHORIZED)

    assert value(client, "ml_model_loads_total", trigger="startup", outcome="ok") == 1
    assert value(client, "ml_model_loads_total", trigger="reload", outcome="failed") == 1


def test_without_a_model_there_is_no_model_info(settings, loader):
    client = TestClient(build_app(settings, loader, loaded=False))

    assert not [name for name, _ in samples(client) if name == "ml_model_info"]
