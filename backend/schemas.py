from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from polygen_core import MAX_PROMPT_LENGTH, normalize_prompt

TextureMode = Literal["demo", "stable-diffusion"]


class PromptRequest(BaseModel):
    prompt: str = Field(min_length=3, max_length=MAX_PROMPT_LENGTH)

    @field_validator("prompt")
    @classmethod
    def validate_prompt(cls, value: str) -> str:
        return normalize_prompt(value)


class GenerationResponse(BaseModel):
    status: str
    message: str
    model_path: str | None = None


class TextureGenerationRequest(PromptRequest):
    model_config = ConfigDict(extra="forbid")

    obj_source: str = Field(min_length=1)
    provider: TextureMode = "demo"
    pbr: bool = False


class TextureGenerationResponse(BaseModel):
    filename: str
    preview_url: str
    download_url: str
    provider: str
    is_demo: bool


class HealthResponse(BaseModel):
    status: str
    project: str
