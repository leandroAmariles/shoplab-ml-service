import json
import logging

from app.core.logging import JsonFormatter, accepted_request_id, request_id, trace_id, trace_id_of

TRACEPARENT = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"


def entry_of(**extra) -> dict:
    record = logging.LogRecord("test", logging.INFO, __file__, 1, "classified %s", ("ok",), None)
    for key, value in extra.items():
        setattr(record, key, value)
    return json.loads(JsonFormatter().format(record))


def test_a_log_line_is_json_with_the_correlation_ids():
    first = request_id.set("req-1")
    second = trace_id.set(trace_id_of(TRACEPARENT))
    try:
        entry = entry_of(fields={"batchSize": 2})
    finally:
        request_id.reset(first)
        trace_id.reset(second)

    assert entry["message"] == "classified ok"
    assert entry["requestId"] == "req-1"
    assert entry["traceId"] == "4bf92f3577b34da6a3ce929d0e0e4736"
    assert entry["batchSize"] == 2


def test_without_a_trace_there_is_no_trace_id():
    assert "traceId" not in entry_of()
    assert trace_id_of("not-a-traceparent") is None
    assert trace_id_of(None) is None


def test_only_identifier_like_request_ids_are_accepted():
    assert accepted_request_id("abc-123") == "abc-123"
    assert accepted_request_id("free text from someone") is None
    assert accepted_request_id("x" * 129) is None
    assert accepted_request_id(None) is None
