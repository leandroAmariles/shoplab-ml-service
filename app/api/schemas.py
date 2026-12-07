"""Requests and answers of the HTTP API (contracts/http-api.md)."""

import re
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StringConstraints, create_model

from app.application.classify import Classification
from app.application.model_manager import ReloadResult
from app.domain.errors import ERROR_CODES
from app.domain.models import LANGUAGES, UnavailableReason

Intent = Literal["politica", "producto", "pedido", "escalado", "charla"]

# The characters the preprocessing of the model collapses: a text made only of them would reach it empty.
_CONTROL_OR_WHITESPACE = re.compile(r"[\x00-\x1f\x7f-\x9f\s]+")
_STRICT_INPUT = ConfigDict(extra="forbid")


def _not_blank(text: str) -> str:
    if not _CONTROL_OR_WHITESPACE.sub("", text):
        raise ValueError("must not be blank")
    return text


def build_request_model(max_text_length: int, max_batch_size: int) -> type[BaseModel]:
    """The request with the configured limits, so that the published schema declares the ones in force."""
    text = Annotated[str, StringConstraints(strict=True, max_length=max_text_length), AfterValidator(_not_blank)]
    message = create_model(
        "MessageDto",
        __config__=_STRICT_INPUT,
        text=(text, ...),
        language=(Literal[LANGUAGES] | None, None),
    )
    return create_model(
        "IntentRequest",
        __config__=_STRICT_INPUT,
        messages=(list[message], Field(min_length=1, max_length=max_batch_size)),
    )


class Probabilities(BaseModel):
    politica: float
    producto: float
    pedido: float
    escalado: float
    charla: float


class IntentResult(BaseModel):
    intent: Intent
    probabilities: Probabilities


class IntentResponse(BaseModel):
    model_config = ConfigDict(
        populate_by_name=True,
        serialize_by_alias=True,
        json_schema_extra={
            "examples": [
                {
                    "modelVersion": "3",
                    "results": [
                        {
                            "intent": "pedido",
                            "probabilities": {
                                "politica": 0.04,
                                "producto": 0.02,
                                "pedido": 0.9,
                                "escalado": 0.03,
                                "charla": 0.01,
                            },
                        }
                    ],
                }
            ]
        },
    )

    model_version: str = Field(alias="modelVersion")
    results: list[IntentResult]

    @classmethod
    def of(cls, classification: Classification) -> "IntentResponse":
        return cls(
            model_version=classification.model_version,
            results=[
                IntentResult(intent=p.intent, probabilities=Probabilities(**p.probabilities))
                for p in classification.predictions
            ],
        )


class ReloadResponse(BaseModel):
    model_config = ConfigDict(populate_by_name=True, serialize_by_alias=True)

    previous_version: str | None = Field(alias="previousVersion")
    current_version: str = Field(alias="currentVersion")
    changed: bool

    @classmethod
    def of(cls, result: ReloadResult) -> "ReloadResponse":
        return cls(
            previous_version=result.previous_version, current_version=result.current_version, changed=result.changed
        )


class LiveResponse(BaseModel):
    status: Literal["UP"] = "UP"


class ReadyResponse(BaseModel):
    model_config = ConfigDict(populate_by_name=True, serialize_by_alias=True)

    status: Literal["UP", "DOWN"]
    model_version: str | None = Field(None, alias="modelVersion")
    reason: UnavailableReason | None = None


class ErrorResponse(BaseModel):
    """ApiErrorResponse of shoplab-contracts."""

    code: str = Field(json_schema_extra={"enum": list(ERROR_CODES)})
    message: str
    detail: str | None = None
