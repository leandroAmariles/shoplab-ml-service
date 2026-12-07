"""ModelLoader backed by the MLflow model registry (research R2 and R5). The only module that imports MLflow."""

import importlib
import os
import shutil
import sys
import tempfile
import uuid
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

# Bounded calls to the registry: neither the start-up nor a reload may hang on it. Read by MLflow on each request.
os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "5")
os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "2")
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
# A log line MLflow prints on import, addressed to coding assistants: noise in the logs of a service.
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow  # noqa: E402
import pandas as pd  # noqa: E402
from mlflow import MlflowClient  # noqa: E402
from mlflow.exceptions import MlflowException  # noqa: E402

from app.application.ports import LoadedModel  # noqa: E402
from app.domain.errors import ModelLoadError  # noqa: E402
from app.domain.models import INTENTS, IntentPrediction, UnavailableReason  # noqa: E402

INPUT_COLUMNS = ["text"]
OUTPUT_COLUMNS = ["intent", *(f"proba_{intent}" for intent in INTENTS)]
MASKING_MODULE = "intent_dataset.masking"
# The packages a registered version brings in its `code/` folder.
PACKAGED_ROOTS = ("intent", "intent_dataset")
_NO_ALIAS_CODES = {"RESOURCE_DOES_NOT_EXIST", "INVALID_PARAMETER_VALUE"}


def _packaged_modules() -> dict:
    return {name: module for name, module in sys.modules.items() if name.split(".")[0] in PACKAGED_ROOTS}


@contextmanager
def _isolated_code(work_dir: Path) -> Iterator[None]:
    """Lets the next version import its own packaged code (research R3).

    MLflow only prepends `code/` to `sys.path`: modules already imported would be reused. They are forgotten here, and
    restored if the load fails. The model in service keeps its own references to them, so it keeps working meanwhile.
    """
    modules, path = _packaged_modules(), list(sys.path)
    for name in modules:
        del sys.modules[name]
    sys.path[:] = [entry for entry in sys.path if not (entry and Path(entry).is_relative_to(work_dir))]
    importlib.invalidate_caches()
    try:
        yield
    except BaseException:
        for name in _packaged_modules():
            del sys.modules[name]
        sys.modules.update(modules)
        sys.path[:] = path
        raise


class MlflowModelLoader:
    def __init__(
        self,
        model_name: str,
        alias: str,
        client,
        download: Callable[[str, Path], Path],
        work_dir: Path | None = None,
    ):
        self._name = model_name
        self._alias = alias
        self._client = client
        self._download = download
        # At least three levels below the root: the packaged code computes paths from its own location.
        self._work_dir = work_dir or Path(tempfile.gettempdir()) / f"ml-service-{uuid.uuid4().hex}"
        self._active: Path | None = None

    @classmethod
    def connected_to(cls, tracking_uri: str, model_name: str, alias: str) -> "MlflowModelLoader":
        def download(version: str, destination: Path) -> Path:
            return Path(
                mlflow.artifacts.download_artifacts(
                    f"models:/{model_name}/{version}",
                    dst_path=str(destination),
                    tracking_uri=tracking_uri,
                    registry_uri=tracking_uri,
                )
            )

        return cls(model_name, alias, MlflowClient(tracking_uri, registry_uri=tracking_uri), download)

    def champion_version(self) -> str:
        try:
            return str(self._client.get_model_version_by_alias(self._name, self._alias).version)
        except MlflowException as error:
            missing = error.error_code in _NO_ALIAS_CODES
            reason = UnavailableReason.NO_CHAMPION if missing else UnavailableReason.REGISTRY_UNAVAILABLE
            raise ModelLoadError(reason, error.error_code) from None
        except Exception as error:
            raise ModelLoadError(UnavailableReason.REGISTRY_UNAVAILABLE, type(error).__name__) from None

    def load(self, version: str) -> LoadedModel:
        # By number, not by alias: the alias may move between the two calls and we would report the wrong version.
        destination = self._work_dir / "models" / f"v{version}-{uuid.uuid4().hex[:8]}"
        destination.mkdir(parents=True)
        try:
            model = self._download_and_activate(version, destination)
        except ModelLoadError:
            shutil.rmtree(destination, ignore_errors=True)
            raise
        # The replaced version is already in memory: its files are no longer needed.
        if self._active:
            shutil.rmtree(self._active, ignore_errors=True)
        self._active = destination
        return model

    def _download_and_activate(self, version: str, destination: Path) -> LoadedModel:
        try:
            local = self._download(version, destination)
        except Exception as error:
            raise ModelLoadError(UnavailableReason.REGISTRY_UNAVAILABLE, type(error).__name__) from None
        try:
            with _isolated_code(self._work_dir):
                return self._activate(version, local)
        except Exception as error:
            cause = f"{type(error).__name__}: {str(error)[:300]}"
            raise ModelLoadError(UnavailableReason.INCOMPATIBLE_MODEL, cause) from error

    def _activate(self, version: str, local: Path) -> LoadedModel:
        model = mlflow.pyfunc.load_model(str(local))
        signature = model.metadata.signature
        if signature is None or [c.name for c in signature.inputs.inputs] != INPUT_COLUMNS:
            raise ValueError("unexpected input signature")
        if [c.name for c in signature.outputs.inputs] != OUTPUT_COLUMNS:
            raise ValueError("unexpected output signature")

        masking = importlib.import_module(MASKING_MODULE)
        if not Path(masking.__file__).resolve().is_relative_to(local.resolve()):
            raise ImportError("the masking does not come from this version")
        mask = masking.mask_text

        def predict(texts: Sequence[str]) -> list[IntentPrediction]:
            rows = model.predict(pd.DataFrame({"text": list(texts)})).to_dict("records")
            return [
                IntentPrediction(str(row["intent"]), {intent: float(row[f"proba_{intent}"]) for intent in INTENTS})
                for row in rows
            ]

        # A classification of the input example: IntentPrediction rejects invalid classes or probabilities.
        example = model.input_example
        if example is None or not predict([mask(str(text)) for text in example["text"]]):
            raise ValueError("the version cannot classify its input example")
        return LoadedModel(version=version, mask=mask, predict=predict)
