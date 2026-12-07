"""Each version runs its own packaged code (research R3)."""

import sys

import pytest

from app.domain.errors import ModelLoadError
from tests.model_factory import save_model

TEXT = "a persona@example.com"


@pytest.fixture
def two_versions(registry, tmp_path):
    registry.models["1"] = save_model(tmp_path / "v1", chosen="pedido", placeholder="[UNO]")
    registry.models["2"] = save_model(tmp_path / "v2", chosen="charla", placeholder="[DOS]")


def code_paths(tmp_path) -> list[str]:
    return [entry for entry in sys.path if entry.startswith(str(tmp_path / "work"))]


def test_the_second_version_uses_its_code_and_the_first_keeps_working(disk_loader, two_versions, tmp_path):
    first = disk_loader.load("1")
    second = disk_loader.load("2")

    assert (first.mask(TEXT), second.mask(TEXT)) == ("a [UNO]", "a [DOS]")
    assert [p.intent for p in second.predict(["x"])] == ["charla"]
    assert [p.intent for p in first.predict(["x"])] == ["pedido"]
    assert len(code_paths(tmp_path)) == 1


def test_the_files_of_the_replaced_version_are_deleted(disk_loader, two_versions, tmp_path):
    disk_loader.load("1")
    disk_loader.load("2")

    assert [path.name[:2] for path in (tmp_path / "work" / "models").iterdir()] == ["v2"]


def test_a_failed_load_restores_the_code_of_the_active_version(disk_loader, registry, two_versions, tmp_path):
    first = disk_loader.load("1")
    modules = {name: module for name, module in sys.modules.items() if name.startswith("intent")}
    path = list(sys.path)
    registry.models["3"] = save_model(tmp_path / "v3", with_masking=False)

    with pytest.raises(ModelLoadError):
        disk_loader.load("3")

    assert {name: module for name, module in sys.modules.items() if name.startswith("intent")} == modules
    assert sys.path == path
    assert first.mask(TEXT) == "a [UNO]"
    assert [path.name[:2] for path in (tmp_path / "work" / "models").iterdir()] == ["v1"]
