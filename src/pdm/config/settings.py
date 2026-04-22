"""Pydantic-Settings application configuration.

Every runtime knob is read from environment variables (12-factor). Defaults are
safe for local development; production overrides come from the orchestrator's
secret manager.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from env (prefix: ``PDM_``) and ``.env``."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    env: Literal["development", "staging", "production"] = Field("development", alias="PDM_ENV")
    log_level: str = Field("INFO", alias="PDM_LOG_LEVEL")
    log_format: Literal["json", "text"] = Field("json", alias="PDM_LOG_FORMAT")

    # API
    api_host: str = Field("0.0.0.0", alias="PDM_API_HOST")  # noqa: S104 - bind by design in container
    api_port: int = Field(8000, alias="PDM_API_PORT")
    api_workers: int = Field(4, alias="PDM_API_WORKERS")
    api_cors_origins: str = Field("*", alias="PDM_API_CORS_ORIGINS")
    api_max_content_length: int = Field(1_048_576, alias="PDM_API_MAX_CONTENT_LENGTH")

    # MLflow
    mlflow_tracking_uri: str = Field("http://mlflow:5000", alias="MLFLOW_TRACKING_URI")
    mlflow_experiment_name: str = Field("pdm-rotating-equipment", alias="MLFLOW_EXPERIMENT_NAME")
    mlflow_registered_model: str = Field("pdm-hybrid-prod", alias="MLFLOW_REGISTERED_MODEL")

    # PI Historian
    pi_backend: Literal["replay", "piwebapi"] = Field("replay", alias="PI_HISTORIAN_BACKEND")
    pi_replay_data_dir: str = Field("./data/raw", alias="PI_REPLAY_DATA_DIR")
    pi_webapi_url: str = Field("", alias="PI_WEBAPI_URL")
    pi_webapi_username: str = Field("", alias="PI_WEBAPI_USERNAME")
    pi_webapi_password: str = Field("", alias="PI_WEBAPI_PASSWORD")

    # Storage
    s3_endpoint_url: str = Field("http://minio:9000", alias="S3_ENDPOINT_URL")
    s3_access_key: str = Field("minioadmin", alias="S3_ACCESS_KEY")
    s3_secret_key: str = Field("minioadmin", alias="S3_SECRET_KEY")
    s3_bucket: str = Field("pdm-artifacts", alias="S3_BUCKET")

    # Monitoring
    drift_psi_threshold: float = Field(0.2, alias="DRIFT_PSI_THRESHOLD")
    drift_ks_pvalue: float = Field(0.01, alias="DRIFT_KS_PVALUE")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the singleton Settings instance (memoized)."""
    return Settings()  # type: ignore[call-arg]
