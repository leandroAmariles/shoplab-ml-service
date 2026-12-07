"""Use case: classify a batch of messages with the model that is active when the request starts."""

import time
from collections.abc import Sequence
from dataclasses import dataclass

from app.application.ports import ModelProvider, NullObserver, Observer
from app.domain.errors import InternalError, ModelUnavailableError
from app.domain.models import CustomerMessage, IntentPrediction


@dataclass(frozen=True)
class Classification:
    model_version: str
    predictions: list[IntentPrediction]


class ClassifyMessages:
    def __init__(self, models: ModelProvider, observer: Observer | None = None):
        self._models = models
        self._observer = observer or NullObserver()

    def __call__(self, messages: Sequence[CustomerMessage]) -> Classification:
        started = time.perf_counter()
        # Read once: a reload in the middle of the request must not mix two versions.
        model = self._models.current()
        if model is None:
            raise ModelUnavailableError()
        # Masked with the masking of this very version, as the dataset it learnt from was.
        predictions = model.predict([model.mask(message.text) for message in messages])
        if len(predictions) != len(messages):
            raise InternalError()
        self._observer.classified(model.version, predictions, time.perf_counter() - started)
        return Classification(model.version, predictions)
