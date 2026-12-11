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
    triposr_python: Path | None = Field(default=None, exclude=True)  # Legacy configuration compatibility.
    multiview_adapter: Path | None = None
    image_timeout: int = Field(default=300, ge=5, le=900)
    remote_triposr_url: str | None = None
    remote_triposr_token: SecretStr | None = None
    monthly_budget_paise: int = Field(default=200_000,ge=0,le=100_000_000)
    remote_triposr_price_paise: int = Field(default=2_000,ge=0,le=100_000_000)
    remote_texture_price_paise: int = Field(default=1_000,ge=0,le=100_000_000)
    groq_api_key: SecretStr | None = None
    groq_model: str | None = Field(default=None, pattern=r"^[\w./-]{1,100}$")
    groq_max_completion_tokens: int = Field(default=512, ge=128, le=2048)
    groq_price_paise: int = Field(default=10, ge=1, le=100_000_000)
    user_monthly_generations: int = Field(default=1_000,ge=1,le=100_000)
    user_monthly_remote_attempts: int = Field(default=100,ge=0,le=10_000)

    @classmethod
    def from_env(cls):
        values = {
            name: os.environ[f"POLYGEN_{name.upper()}"]
            for name in cls.model_fields
            if name != "triposr_python" and os.environ.get(f"POLYGEN_{name.upper()}")
        }
        settings = cls.model_validate(values)
        if settings.api_token and len(settings.api_token.get_secret_value()) < 32:
            raise ValueError("POLYGEN_API_TOKEN must contain at least 32 characters.")
        if settings.production and not (settings.api_token or settings.auth_at_proxy):
            raise ValueError("Production requires API authentication or an authenticated private proxy.")
        return settings


settings = Settings.from_env()
