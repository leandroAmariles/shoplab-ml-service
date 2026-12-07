"""Domain types of the inference service (specs/LAB-120, data-model.md)."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

INTENTS: tuple[str, ...] = ("politica", "producto", "pedido", "escalado", "charla")
LANGUAGES: tuple[str, ...] = ("es", "pt")
PROBABILITY_SUM_TOLERANCE = 1e-6


class UnavailableReason(StrEnum):
    """Why there is no model to serve, or why a version could not be activated."""

    LOADING = "LOADING"
    REGISTRY_UNAVAILABLE = "REGISTRY_UNAVAILABLE"
    NO_CHAMPION = "NO_CHAMPION"
    INCOMPATIBLE_MODEL = "INCOMPATIBLE_MODEL"


@dataclass(frozen=True)
class CustomerMessage:
    text: str
    language: str | None = None


@dataclass(frozen=True)
class IntentPrediction:
    """The chosen intent and the probability of each of the five classes."""

    intent: str
    probabilities: Mapping[str, float]

    def __post_init__(self) -> None:
        if self.intent not in INTENTS:
            raise ValueError("unknown intent")
        if set(self.probabilities) != set(INTENTS):
            raise ValueError("a probability is required for each of the five intents")
        if not all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in self.probabilities.values()):
            raise ValueError("probabilities must be between 0 and 1")
        if abs(math.fsum(self.probabilities.values()) - 1.0) > PROBABILITY_SUM_TOLERANCE:
            raise ValueError("probabilities must add up to 1")

    @property
    def confidence(self) -> float:
        return self.probabilities[self.intent]
