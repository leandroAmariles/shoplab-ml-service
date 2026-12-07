"""A loader wired to models on disk instead of a registry server."""

import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.infrastructure.mlflow_loader import MlflowModelLoader
from tests.model_factory import forget_packages


class DiskRegistry:
    def __init__(self):
        self.models: dict[str, Path] = {}
        self.champion: str | None = None
        self.alias_error: Exception | None = None
        self.download_error: Exception | None = None

    def get_model_version_by_alias(self, name: str, alias: str):
        if self.alias_error:
            raise self.alias_error
        return SimpleNamespace(version=self.champion)

    def download(self, version: str, destination: Path) -> Path:
        if self.download_error:
            raise self.download_error
        return Path(shutil.copytree(self.models[version], destination / "model"))


@pytest.fixture
def registry() -> DiskRegistry:
    return DiskRegistry()


@pytest.fixture
def disk_loader(registry, tmp_path):
    path_before = list(sys.path)
    yield MlflowModelLoader("intent-classifier", "champion", registry, registry.download, tmp_path / "work")
    sys.path[:] = path_before
    forget_packages()
