"""Writes openapi.json, the contract of the service, with the default limits: `uv run python -m app.openapi_export`."""

import json
from pathlib import Path

from app.core.config import Settings
from app.main import create_app

CONTRACT = Path(__file__).resolve().parents[1] / "openapi.json"


class _NoLoader:
    """The schema does not need a model; nothing is loaded without the lifespan."""

    def champion_version(self):
        raise NotImplementedError

    def load(self, version):
        raise NotImplementedError


def render() -> str:
    # model_construct: the documented defaults, whatever the environment of whoever exports it.
    schema = create_app(Settings.model_construct(), _NoLoader()).openapi()
    return json.dumps(schema, indent=2, ensure_ascii=False) + "\n"


if __name__ == "__main__":
    CONTRACT.write_text(render(), encoding="utf-8", newline="\n")
