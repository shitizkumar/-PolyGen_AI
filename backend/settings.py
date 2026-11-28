"""Validated runtime settings sourced from the process environment."""

import os
from pathlib import Path

from pydantic import BaseModel, Field, SecretStr

from backend.config import ARTIFACTS_DIR


class Settings(BaseModel):
    artifact_dir: Path = ARTIFACTS_DIR
    api_token: SecretStr | None = None
    production: bool = False
    auth_at_proxy: bool = False
    upload_timeout: float = Field(default=10, gt=0, le=120)
    upload_slots: int = Field(default=4, ge=1, le=32)
    job_workers: int = Field(default=1, ge=1, le=16)
    job_database: Path | None = None
    job_capacity: int | None = Field(default=None, ge=1, le=256)
    job_lease_seconds: float = Field(default=60, ge=10, le=600)
    job_max_attempts: int = Field(default=3, ge=1, le=10)
    pending_jobs: int = Field(default=4, ge=0, le=32)
    requests_per_minute: int = Field(default=120, ge=1)
    max_triangles: int = Field(default=100_000, ge=1, le=1_000_000)
    max_vertices: int = Field(default=300_000, ge=1, le=3_000_000)
    text_to_3d: bool = False

    @classmethod
    def from_env(cls):
        settings = cls.model_validate({
            name: os.environ[f"POLYGEN_{name.upper()}"]
            for name in cls.model_fields
            if f"POLYGEN_{name.upper()}" in os.environ
        })
        if settings.api_token and len(settings.api_token.get_secret_value()) < 32:
            raise ValueError("POLYGEN_API_TOKEN must contain at least 32 characters.")
        if settings.production and not (settings.api_token or settings.auth_at_proxy):
            raise ValueError("Production requires API authentication or an authenticated private proxy.")
        return settings


settings = Settings.from_env()
