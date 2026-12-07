import sys

import pytest
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import INTERNAL_ERROR, RESOURCE_DOES_NOT_EXIST

from app.domain.errors import ModelLoadError
from app.domain.models import UnavailableReason
from tests.model_factory import OUTPUT_COLUMNS, save_model


def reason_of(action) -> UnavailableReason:
    with pytest.raises(ModelLoadError) as raised:
        action()
    return raised.value.reason


def test_it_loads_the_version_with_its_own_masking(disk_loader, registry, tmp_path):
    registry.models["3"] = save_model(tmp_path / "v3", placeholder="[CORREO]")
    registry.champion = "3"

    version = disk_loader.champion_version()
    model = disk_loader.load(version)

    assert (version, model.version) == ("3", "3")
    assert model.mask("a persona@example.com") == "a [CORREO]"
    assert [p.intent for p in model.predict(["uno", "dos"])] == ["pedido", "pedido"]
    assert str(tmp_path / "work") in sys.modules["intent_dataset.masking"].__file__


@pytest.mark.parametrize(
    "options",
    [
        {"input_column": "message"},
        {"output_columns": OUTPUT_COLUMNS[:-1]},
        {"with_masking": False},
        {"high": 0.9},  # the probabilities add up to 1.1
    ],
    ids=["input", "output", "masking", "probabilities"],
)
def test_a_version_that_breaks_the_contract_is_incompatible(disk_loader, registry, tmp_path, options):
    registry.models["1"] = save_model(tmp_path / "bad", **options)

    assert reason_of(lambda: disk_loader.load("1")) == UnavailableReason.INCOMPATIBLE_MODEL


def test_a_missing_alias_is_no_champion(disk_loader, registry):
    registry.alias_error = MlflowException("alias not found", error_code=RESOURCE_DOES_NOT_EXIST)

    assert reason_of(disk_loader.champion_version) == UnavailableReason.NO_CHAMPION


@pytest.mark.parametrize(
    "error", [MlflowException("boom", error_code=INTERNAL_ERROR), ConnectionError("refused")], ids=["mlflow", "network"]
)
def test_an_unreachable_registry_is_reported_as_such(disk_loader, registry, error):
    registry.alias_error = error
    registry.download_error = error

    assert reason_of(disk_loader.champion_version) == UnavailableReason.REGISTRY_UNAVAILABLE
    assert reason_of(lambda: disk_loader.load("1")) == UnavailableReason.REGISTRY_UNAVAILABLE


def test_the_cause_never_quotes_the_address_of_the_registry(disk_loader, registry):
    registry.alias_error = ConnectionError("http://user:secret@mlflow:5000 refused")

    with pytest.raises(ModelLoadError) as raised:
        disk_loader.champion_version()

    assert "secret" not in str(raised.value)
