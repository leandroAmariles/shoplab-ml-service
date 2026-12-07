from fastapi.testclient import TestClient

from app.domain.models import INTENTS
from tests.conftest import build_app


def test_the_answer_has_the_shape_of_the_contract(client):
    response = client.post(
        "/v1/intent",
        json={"messages": [{"text": "¿dónde está mi pedido?", "language": "es"}, {"text": "quero um atendente"}]},
    )

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"modelVersion", "results"}
    assert body["modelVersion"] == "1"
    assert [result["intent"] for result in body["results"]] == ["pedido", "escalado"]
    for result in body["results"]:
        assert set(result) == {"intent", "probabilities"}
        assert set(result["probabilities"]) == set(INTENTS)


def test_without_a_model_it_answers_503_with_retry_after(settings, loader):
    client = TestClient(build_app(settings, loader, loaded=False))

    response = client.post("/v1/intent", json={"messages": [{"text": "hola"}]})

    assert response.status_code == 503
    assert response.json() == {"code": "SLHD_ML_00005", "message": "No model is loaded"}
    assert response.headers["Retry-After"] == "5"


def test_the_request_id_is_returned_or_generated(client):
    body = {"messages": [{"text": "hola"}]}

    assert client.post("/v1/intent", json=body, headers={"X-Request-Id": "abc-1"}).headers["X-Request-Id"] == "abc-1"
    assert len(client.post("/v1/intent", json=body).headers["X-Request-Id"]) == 32


def test_an_unexpected_failure_is_a_500_without_internal_details(client, loader):
    loader.models["1"].failure = RuntimeError("boom with secret internals")

    response = client.post("/v1/intent", json={"messages": [{"text": "hola"}]})

    assert response.status_code == 500
    assert response.json() == {"code": "SLHD_ML_00007", "message": "Unexpected error"}
