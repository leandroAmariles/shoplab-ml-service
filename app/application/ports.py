"""Ports of the application layer. MLflow only appears behind ModelLoader (infrastructure)."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Protocol

from app.domain.models import IntentPrediction


@dataclass(frozen=True)
class LoadedModel:
    """One registered version in memory. `mask` and `predict` travel together: they come from the same version."""

    version: str
    mask: Callable[[str], str]
    predict: Callable[[Sequence[str]], list[IntentPrediction]]
    loaded_at: datetime = field(default_factory=lambda: datetime.now(UTC))


class ModelLoader(Protocol):
    """Both methods raise ModelLoadError with the reason."""

    def champion_version(self) -> str: ...

    def load(self, version: str) -> LoadedModel: ...


class ModelProvider(Protocol):
    def current(self) -> LoadedModel | None: ...


class Observer(Protocol):
    """What the application reports. It never receives the text of a message."""

    def classified(self, model_version: str, predictions: Sequence[IntentPrediction], seconds: float) -> None: ...

    def model_loaded(self, trigger: str, version: str) -> None: ...

    def model_load_failed(self, trigger: str, reason: str, cause: str) -> None: ...


class NullObserver:
    def classified(self, model_version: str, predictions: Sequence[IntentPrediction], seconds: float) -> None:
        pass

    def model_loaded(self, trigger: str, version: str) -> None:
        pass

    def model_load_failed(self, trigger: str, reason: str, cause: str) -> None:
        pass
