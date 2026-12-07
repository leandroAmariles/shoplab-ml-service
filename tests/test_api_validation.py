"""Boundaries of FR-008 and the errors of FR-009 and FR-010."""

import json

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from tests.conftest import build_app


def post(client, *messages):
    return client.post("/v1/intent", json={"messages": list(messages)})


def post_raw(client, content: bytes):
    return client.post("/v1/intent", content=content, headers={"Content-Type": "application/json"})


def assert_invalid(response, *fragments):
    assert response.status_code == 422
    body = response.json()
    assert body["code"] == "SLHD_ML_00001"
    assert body["message"] == "Invalid request"
    for fragment in fragments:
        assert fragment in body["detail"]


@pytest.mark.parametrize(("length", "status"), [(1, 200), (4000, 200), (4001, 422)])
def test_text_length_boundary(client, length, status):
    assert post(client, {"text": "a" * length}).status_code == status


@pytest.mark.parametrize(("size", "status"), [(1, 200), (32, 200), (33, 422)])
def test_batch_size_boundary(client, size, status):
    response = post(client, *[{"text": "hola"}] * size)

    assert response.status_code == status
    if status == 200:
        assert len(response.json()["results"]) == size


def test_the_limits_are_configurable(loader):
    client = TestClient(build_app(Settings(max_text_length=5, max_batch_size=1), loader))

    assert post(client, {"text": "abcde"}).status_code == 200
    assert_invalid(post(client, {"text": "abcdef"}), "messages[0].text")
    assert_invalid(post(client, {"text": "a"}, {"text": "b"}), "messages")


@pytest.mark.parametrize("body", [{}, {"messages": []}, {"messages": None}, {"messages": "hola"}])
def test_a_request_without_messages_is_rejected(client, body):
    assert_invalid(client.post("/v1/intent", json=body), "messages")


@pytest.mark.parametrize("text", ["", "   ", "\n\t ", "\u0000\u0007"])
def test_a_blank_text_is_rejected(client, text):
    assert_invalid(post(client, {"text": text}), "messages[0].text", "must not be blank")


@pytest.mark.parametrize("language", ["es", "pt", None])
def test_accepted_languages(client, language):
    message = {"text": "hola"} | ({"language": language} if language else {})

    assert post(client, message).status_code == 200


@pytest.mark.parametrize("language", ["en", "ES", 1])
def test_other_languages_are_rejected_naming_the_accepted_ones(client, language):
    assert_invalid(post(client, {"text": "hola", "language": language}), "messages[0].language", "'es' or 'pt'")


@pytest.mark.parametrize("text", [7, None, ["hola"]])
def test_a_wrong_type_is_rejected(client, text):
    assert_invalid(post(client, {"text": text}), "messages[0].text")


def test_one_bad_message_rejects_the_whole_batch_naming_each_position(client, loader):
    response = post(client, {"text": "hola"}, {"text": " "}, {"text": "hola", "language": "en"})

    assert_invalid(response, "messages[1].text", "messages[2].language")
    assert "results" not in response.json()
    assert loader.models["1"].seen == []


def test_unknown_fields_are_rejected_without_repeating_their_name(client):
    secret = "persona@example.com"

    for response in (
        client.post("/v1/intent", json={"messages": [{"text": "hola"}], secret: 1}),
        post(client, {"text": "hola", secret: "x"}),
    ):
        assert_invalid(response, "<unknown field>")
        assert secret not in response.text


@pytest.mark.parametrize(
    "content",
    [b"{not json persona@example.com", b"", b'"persona@example.com"', b'{"messages":[{"text":"\xff\xfe"}]}'],
    ids=["malformed", "empty", "not-an-object", "not-utf8"],
)
def test_a_malformed_body_is_a_typed_error_that_does_not_echo_it(client, content):
    response = post_raw(client, content)

    assert_invalid(response)
    assert "persona" not in response.text


def test_a_lone_surrogate_is_not_an_internal_error(client):
    assert post_raw(client, b'{"messages":[{"text":"hola \\ud800"}]}').status_code in (200, 422)


def test_the_rejected_text_never_comes_back(client):
    response = post(client, {"text": "persona@example.com " * 300, "language": "en"})

    assert_invalid(response)
    assert "persona" not in response.text


@pytest.mark.parametrize("text", ["???!!!", "🙂🙂", "...", "[EMAIL]"])
def test_signs_and_emojis_are_classified(client, text):
    assert post(client, {"text": text}).status_code == 200


def padded_body(size: int) -> bytes:
    body = json.dumps({"messages": [{"text": "hola"}]}).encode()
    return body + b" " * (size - len(body))


def test_body_size_boundary(client):
    assert post_raw(client, padded_body(1048576)).status_code == 200

    response = post_raw(client, padded_body(1048577))

    assert response.status_code == 413
    assert response.json() == {"code": "SLHD_ML_00002", "message": "Request body too large"}
    assert response.headers["X-Request-Id"]


def test_an_oversized_body_without_content_length_is_rejected_too(client, loader):
    def chunks():
        for _ in range(17):
            yield b" " * 65536

    response = client.post("/v1/intent", content=chunks(), headers={"Content-Type": "application/json"})

    assert response.status_code == 413
    assert loader.models["1"].seen == []
