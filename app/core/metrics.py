"""Prometheus metrics and the log lines of the application. No label takes a value chosen by the caller."""

import logging
from collections.abc import Sequence

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

from app.domain.models import IntentPrediction

LOG = logging.getLogger("ml_service")

_LATENCY_BUCKETS = (0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5)
_CONFIDENCE_BUCKETS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0)


class Telemetry:
    """The Observer of the application, plus what the HTTP layer measures. One registry per application."""

    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.duration = Histogram(
            "ml_intent_request_duration_seconds",
            "Time spent answering POST /v1/intent",
            ["outcome"],
            buckets=_LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.predictions = Counter(
            "ml_intent_predictions", "Predictions by intent", ["intent", "model_version"], registry=self.registry
        )
        # The mean confidence is _sum / _count.
        self.confidence = Histogram(
            "ml_intent_confidence",
            "Probability of the chosen intent",
            ["intent", "model_version"],
            buckets=_CONFIDENCE_BUCKETS,
            registry=self.registry,
        )
        self.errors = Counter("ml_service_errors", "Error answers by code", ["code"], registry=self.registry)
        self.model_info = Gauge("ml_model_info", "1 on the active version", ["model_version"], registry=self.registry)
        self.loads = Counter("ml_model_loads", "Loads of the model", ["trigger", "outcome"], registry=self.registry)

    def request_finished(self, status_code: int, seconds: float) -> None:
        outcome = "ok" if status_code < 400 else "rejected" if status_code < 500 else "failed"
        self.duration.labels(outcome=outcome).observe(seconds)

    def error(self, code: str) -> None:
        self.errors.labels(code=code).inc()

    def classified(self, model_version: str, predictions: Sequence[IntentPrediction], seconds: float) -> None:
        for prediction in predictions:
            labels = {"intent": prediction.intent, "model_version": model_version}
            self.predictions.labels(**labels).inc()
            self.confidence.labels(**labels).observe(prediction.confidence)
        fields = {"modelVersion": model_version, "batchSize": len(predictions), "durationMs": round(seconds * 1000, 3)}
        LOG.info("classified", extra={"fields": fields})

    def model_loaded(self, trigger: str, version: str) -> None:
        self.model_info.clear()
        self.model_info.labels(model_version=version).set(1)
        self.loads.labels(trigger=trigger, outcome="ok").inc()
        LOG.info("model loaded", extra={"fields": {"trigger": trigger, "outcome": "ok", "modelVersion": version}})

    def model_load_failed(self, trigger: str, reason: str, cause: str) -> None:
        self.loads.labels(trigger=trigger, outcome="failed").inc()
        fields = {"trigger": trigger, "outcome": "failed", "reason": str(reason), "cause": cause}
        LOG.warning("model load failed", extra={"fields": fields})

    def render(self) -> bytes:
        return generate_latest(self.registry)
