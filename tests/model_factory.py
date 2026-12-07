"""Tiny pyfunc models saved to disk, packaged like the real one: code travels in `code/` and is pickled by reference."""

import importlib
import sys
import textwrap
from pathlib import Path

import mlflow
import pandas as pd
from mlflow.models import ModelSignature
from mlflow.types import ColSpec, Schema

from app.domain.models import INTENTS

PACKAGES = ("intent", "intent_dataset")
OUTPUT_COLUMNS = ["intent", *(f"proba_{intent}" for intent in INTENTS)]

_MASKING = """
import re

def mask_text(text):
    return re.sub(r"[\\w.+-]+@[\\w-]+(?:\\.[\\w-]+)+", "{placeholder}", text)
"""

_MODEL = """
import mlflow
import pandas as pd

INTENTS = {intents!r}


class Model(mlflow.pyfunc.PythonModel):
    def predict(self, context, model_input: pd.DataFrame, params=None):
        texts = list(model_input["text"])
        rows = []
        for text in texts:
            row = {{"intent": "{chosen}"}}
            for intent in INTENTS:
                row["proba_" + intent] = {high} if intent == "{chosen}" else 0.05
            rows.append(row)
        return pd.DataFrame(rows)
"""


def forget_packages() -> None:
    for name in [n for n in sys.modules if n.split(".")[0] in PACKAGES]:
        del sys.modules[name]


def save_model(
    root: Path,
    *,
    chosen: str = "pedido",
    placeholder: str = "[EMAIL]",
    high: float = 0.8,
    with_masking: bool = True,
    output_columns: list[str] | None = None,
    input_column: str = "text",
) -> Path:
    """Saves a model under `root/model` and leaves `sys.modules` and `sys.path` as they were."""
    sources = root / "sources"
    for package in PACKAGES:
        (sources / package).mkdir(parents=True)
        (sources / package / "__init__.py").write_text("", encoding="utf-8")
    masking = _MASKING.format(placeholder=placeholder) if with_masking else "def other():\n    pass\n"
    (sources / "intent_dataset" / "masking.py").write_text(textwrap.dedent(masking), encoding="utf-8")
    (sources / "intent" / "model.py").write_text(
        _MODEL.format(intents=INTENTS, chosen=chosen, high=high), encoding="utf-8"
    )

    saved_modules = {n: m for n, m in sys.modules.items() if n.split(".")[0] in PACKAGES}
    forget_packages()
    sys.path.insert(0, str(sources))
    try:
        importlib.invalidate_caches()
        module = importlib.import_module("intent.model")
        target = root / "model"
        mlflow.pyfunc.save_model(
            path=str(target),
            python_model=module.Model(),
            code_paths=[str(sources / package) for package in PACKAGES],
            signature=ModelSignature(
                inputs=Schema([ColSpec("string", input_column)]),
                outputs=Schema(
                    [
                        ColSpec("string" if column == "intent" else "double", column)
                        for column in output_columns or OUTPUT_COLUMNS
                    ]
                ),
            ),
            input_example=pd.DataFrame({input_column: ["donde esta mi pedido"]}),
            pip_requirements=["mlflow-skinny==3.18.0"],
        )
    finally:
        sys.path.remove(str(sources))
        forget_packages()
        sys.modules.update(saved_modules)
    return target
