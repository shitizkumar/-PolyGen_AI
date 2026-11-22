from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

TextureMode = Literal["demo", "stable-diffusion"]


class PromptRequest(BaseModel):
    prompt: str = Field(min_length=3, max_length=500)

    @field_validator("prompt")
    @classmethod
    def validate_prompt(cls, value: str) -> str:
        value = value.strip()

        if not 3 <= len(value) <= 500:
            raise ValueError(
                "Prompt must contain between 3 and 500 non-space characters."
            )

        return value


class GenerationResponse(BaseModel):
    status: str
    message: str
    model_path: str | None = None


class TextureGenerationRequest(PromptRequest):
    model_config = ConfigDict(extra="forbid")

    obj_source: str = Field(min_length=1)
    provider: TextureMode = "demo"


class TextureGenerationResponse(BaseModel):
    filename: str
    preview_url: str
    download_url: str
    provider: str
    is_demo: bool


class HealthResponse(BaseModel):
    status: str
    project: str
