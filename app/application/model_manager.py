"""Owner of the active model (data-model.md, ModelState).

Without a model: alive, not ready, retrying. Once a model is loaded it is only replaced, never dropped.
"""

import threading
from collections.abc import Callable
from dataclasses import dataclass

from app.application.ports import LoadedModel, ModelLoader, NullObserver, Observer
from app.domain.errors import ModelLoadError, ReloadFailedError
from app.domain.models import UnavailableReason

FIRST_RETRY_SECONDS = 2.0


@dataclass(frozen=True)
class ReloadResult:
    previous_version: str | None
    current_version: str

    @property
    def changed(self) -> bool:
        return self.previous_version != self.current_version


class ModelManager:
    def __init__(self, loader: ModelLoader, observer: Observer | None = None, retry_max_seconds: float = 60):
        self._loader = loader
        self._observer = observer or NullObserver()
        self._retry_max_seconds = retry_max_seconds
        self._model: LoadedModel | None = None
        self._reason: UnavailableReason | None = UnavailableReason.LOADING
        # Serializes loads. Classifications never take it: they only read the reference.
        self._lock = threading.Lock()
        self._stopped = threading.Event()
        self._thread: threading.Thread | None = None

    def current(self) -> LoadedModel | None:
        return self._model

    @property
    def reason(self) -> UnavailableReason | None:
        """Why there is no model; None once there is one."""
        return self._reason

    def load(self, trigger: str) -> bool:
        with self._lock:
            return self._load(trigger) is None

    def reload(self) -> ReloadResult:
        """Loads the current champion again; on any failure the active model stays."""
        with self._lock:
            previous = self._model.version if self._model else None
            failure = self._load("reload")
            if failure:
                raise ReloadFailedError(failure.reason)
            return ReloadResult(previous, self._model.version)

    def run_initial_load(self, wait: Callable[[float], bool]) -> None:
        """Retries until there is a model. `wait` sleeps and returns True when the service is stopping."""
        delay = FIRST_RETRY_SECONDS
        while True:
            with self._lock:
                if self._model is not None or self._load("startup") is None:
                    return
            if wait(min(delay, self._retry_max_seconds)):
                return
            delay = min(delay * 2, self._retry_max_seconds)

    def start(self) -> None:
        self._stopped.clear()
        self._thread = threading.Thread(
            target=self.run_initial_load, args=(self._stopped.wait,), name="model-load", daemon=True
        )
        self._thread.start()

    def join(self, timeout: float) -> None:
        if self._thread:
            self._thread.join(timeout)

    def stop(self) -> None:
        self._stopped.set()
        self.join(timeout=1)

    def _load(self, trigger: str) -> ModelLoadError | None:
        """Must hold the lock. Returns the failure instead of raising it; the previous model is kept."""
        try:
            model = self._loader.load(self._loader.champion_version())
        except Exception as error:
            failure = (
                error
                if isinstance(error, ModelLoadError)
                else ModelLoadError(UnavailableReason.INCOMPATIBLE_MODEL, type(error).__name__)
            )
            if self._model is None:
                self._reason = failure.reason
            self._observer.model_load_failed(trigger, failure.reason, failure.cause)
            return failure
        self._model = model
        self._reason = None
        self._observer.model_loaded(trigger, model.version)
        return None
