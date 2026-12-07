"""FR-007 and FR-020: no text of a message, personal datum or secret leaves the request."""

import io
import json
import logging

import pytest

from app.core.logging import JsonFormatter
from tests.conftest import ADMIN_TOKEN

PERSONAL = ["persona@example.com", "11987654321", "123.456.789-09", "0123456789abcdef0123456789abcdef"]
MARKER = "zafiro"
TEXT = f"{MARKER} " + " ".join(PERSONAL)


@pytest.fixture
def logs(client):
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    logging.getLogger().addHandler(handler)
    yield stream
    logging.getLogger().removeHandler(handler)


def assert_clean(*outputs: str):
    for output in outputs:
        for secret in (*PERSONAL, MARKER, ADMIN_TOKEN, "[EMAIL]"):
            assert secret not in output


def lines(logs) -> list[dict]:
    return [json.loads(line) for line in logs.getvalue().splitlines()]


def test_a_classification_logs_its_facts_and_not_its_text(client, logs):
    response = client.post(
        "/v1/intent",
        json={"messages": [{"text": TEXT}, {"text": "hola"}]},
        headers={"X-Request-Id": "req-7", "traceparent": "00-" + "a" * 32 + "-" + "b" * 16 + "-01"},
    )

    assert response.status_code == 200
    [line] = [entry for entry in lines(logs) if entry["message"] == "classified"]
    assert (line["modelVersion"], line["batchSize"]) == ("1", 2)
    assert line["durationMs"] >= 0
    assert (line["requestId"], line["traceId"]) == ("req-7", "a" * 32)
    assert_clean(logs.getvalue(), response.text, client.get("/metrics").text)


def test_a_failure_of_the_model_that_quotes_the_text_is_not_logged(client, loader, logs):
    loader.models["1"].failure = ValueError(f"cannot vectorize {TEXT}")

    response = client.post("/v1/intent", json={"messages": [{"text": TEXT}]})

    assert response.status_code == 500
    [line] = [entry for entry in lines(logs) if entry["message"] == "unexpected failure"]
    assert line["errorType"] == "ValueError"
    assert_clean(logs.getvalue(), response.text, client.get("/metrics").text)


def test_validation_errors_and_bad_credentials_leave_nothing_either(client, logs):
    responses = [
        client.post("/v1/intent", json={"messages": [{"text": TEXT, "language": "en"}]}),
        client.post("/v1/intent", json={"messages": [{"text": TEXT, TEXT: 1}]}),
        client.post("/v1/intent", content=TEXT.encode(), headers={"Content-Type": "application/json"}),
        client.post("/admin/reload", headers={"Authorization": f"Bearer {ADMIN_TOKEN}x"}),
    ]

    assert [r.status_code for r in responses] == [422, 422, 422, 401]
    assert_clean(logs.getvalue(), client.get("/metrics").text, *[r.text for r in responses])


def test_loads_are_logged_with_their_trigger_and_outcome(client, logs):
    client.post("/admin/reload", headers={"Authorization": f"Bearer {ADMIN_TOKEN}"})

    [line] = [entry for entry in lines(logs) if entry["message"] == "model loaded"]
    assert (line["trigger"], line["outcome"], line["modelVersion"]) == ("reload", "ok", "1")
    assert_clean(logs.getvalue())
