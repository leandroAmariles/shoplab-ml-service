import pytest
from pydantic import ValidationError

from app.core.config import Settings

VARIABLES = (
    "MLFLOW_TRACKING_URI",
    "ML_SERVICE_MODEL_NAME",
    "ML_SERVICE_MODEL_ALIAS",
    "ML_SERVICE_ADMIN_TOKEN",
    "ML_SERVICE_MAX_TEXT_LENGTH",
    "ML_SERVICE_MAX_BATCH_SIZE",
    "ML_SERVICE_MAX_BODY_BYTES",
    "ML_SERVICE_LOAD_RETRY_MAX_SECONDS",
)


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    for name in VARIABLES:
        monkeypatch.delenv(name, raising=False)


def test_defaults_are_the_documented_ones():
    settings = Settings()

    assert settings.tracking_uri == "http://localhost:5001"
    assert (settings.model_name, settings.model_alias) == ("intent-classifier", "champion")
    assert settings.admin_token is None
    assert (settings.max_text_length, settings.max_batch_size, settings.max_body_bytes) == (4000, 32, 1048576)
    assert settings.load_retry_max_seconds == 60


def test_the_environment_overrides_them(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    monkeypatch.setenv("ML_SERVICE_ADMIN_TOKEN", "placeholder-token")
    monkeypatch.setenv("ML_SERVICE_MAX_BATCH_SIZE", "4")

    settings = Settings()

    assert settings.tracking_uri == "http://mlflow:5000"
    assert settings.admin_token.get_secret_value() == "placeholder-token"
    assert "placeholder-token" not in repr(settings)
    assert settings.max_batch_size == 4


def test_an_empty_token_means_no_token(monkeypatch):
    monkeypatch.setenv("ML_SERVICE_ADMIN_TOKEN", "")

    assert Settings().admin_token is None


def test_a_limit_below_one_stops_the_service(monkeypatch):
    monkeypatch.setenv("ML_SERVICE_MAX_TEXT_LENGTH", "0")

    with pytest.raises(ValidationError):
        Settings()
