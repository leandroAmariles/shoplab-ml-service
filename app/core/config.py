"""Service configuration (contracts/configuration-observability.md)."""

from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # env_ignore_empty: an empty ML_SERVICE_ADMIN_TOKEN means "no credential", which disables the reload.
    model_config = SettingsConfigDict(env_prefix="ML_SERVICE_", env_ignore_empty=True, populate_by_name=True)

    tracking_uri: str = Field("http://localhost:5001", validation_alias="MLFLOW_TRACKING_URI")
    model_name: str = "intent-classifier"
    model_alias: str = "champion"
    admin_token: SecretStr | None = None
    max_text_length: int = Field(4000, ge=1)
    max_batch_size: int = Field(32, ge=1)
    max_body_bytes: int = Field(1024 * 1024, ge=1)
    load_retry_max_seconds: float = Field(60, gt=0)


@lru_cache
def get_settings() -> Settings:
    return Settings()
