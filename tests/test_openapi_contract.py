"""openapi.json is the published contract (specs/LAB-120, FR-011): the service must match it."""

import json
from pathlib import Path

from app.domain.errors import ERROR_CODES
from app.openapi_export import CONTRACT, render

REGENERATE = "uv run python -m app.openapi_export"


def contract() -> dict:
    return json.loads(Path(CONTRACT).read_text(encoding="utf-8"))


def resolve(schema: dict) -> dict:
    return contract()["components"]["schemas"][schema["$ref"].rsplit("/", 1)[-1]]


def test_the_versioned_contract_matches_the_service():
    assert Path(CONTRACT).read_text(encoding="utf-8") == render(), f"openapi.json is stale: run `{REGENERATE}`"


def test_it_publishes_the_routes_of_the_contract_and_not_the_metrics():
    assert set(contract()["paths"]) == {"/v1/intent", "/admin/reload", "/health/live", "/health/ready"}


def test_every_error_answer_uses_the_error_schema():
    expected = {"/v1/intent": {"413", "422", "500", "503"}, "/admin/reload": {"401", "403", "500", "502"}}
    for path, statuses in expected.items():
        responses = contract()["paths"][path]["post"]["responses"]
        assert set(responses) == statuses | {"200"}
        for status in statuses:
            assert responses[status]["content"]["application/json"]["schema"]["$ref"].endswith("/ErrorResponse")


def test_the_error_codes_of_the_contract_are_the_ones_of_the_service():
    assert contract()["components"]["schemas"]["ErrorResponse"]["properties"]["code"]["enum"] == list(ERROR_CODES)


def test_the_limits_are_declared():
    body = contract()["paths"]["/v1/intent"]["post"]["requestBody"]["content"]["application/json"]["schema"]
    request = resolve(body)
    messages = request["properties"]["messages"]
    message = resolve(messages["items"])

    assert (messages["minItems"], messages["maxItems"]) == (1, 32)
    assert message["properties"]["text"]["maxLength"] == 4000
    assert request["additionalProperties"] is False
    assert message["additionalProperties"] is False
