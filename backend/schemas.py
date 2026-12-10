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
    target_triangles: int | None = Field(default=None, ge=4, le=100_000, strict=True)


class ImageGenerationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    views: list[str] = Field(min_length=1, max_length=4)
    provider: Literal["local", "remote"] = "local"
    allow_remote_upload: bool = Field(default=False, strict=True)


class NotebookResultRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    obj: str
    texture: str


class HybridImageRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    front: str | None = None
    back: str | None = None
    side: str | None = None
    method: Literal["auto", "extrusion", "rotational", "preset"] = "auto"
    preset: str | None = Field(default=None, pattern=r"^[a-z0-9-]{1,48}$")
    material: Literal["wood", "stone", "ceramic", "metal", "plastic"] = "ceramic"
    source: str | None = None
    source_format: Literal["obj", "glb"] | None = None
    base_texture: str | None = None


class NativeGenerationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    asset_id: str = Field(pattern=r"^[a-z0-9-]{1,48}$")
    width: float | None = Field(default=None, ge=.05, le=50, strict=True)
    height: float | None = Field(default=None, ge=.05, le=50, strict=True)
    depth: float | None = Field(default=None, ge=.05, le=50, strict=True)
    shape: Literal["original", "tapered", "flared"] = "original"
    material: Literal["wood", "stone", "ceramic", "metal", "plastic"] = "wood"
    color: str | None = Field(default=None, pattern=r"^#[a-fA-F0-9]{6}$")
    target_triangles: int | None = Field(default=None, ge=4, le=12_000, strict=True)


class TextureGenerationResponse(BaseModel):
    filename: str
    preview_url: str
    download_url: str
    provider: str
    is_demo: bool


class CompositionRequest(PromptRequest):
    model_config = ConfigDict(extra="forbid")
    seed: int = Field(default=0, ge=0, le=2**32 - 1, strict=True)
    target_triangles: int | None = Field(default=None, ge=4, le=12_000, strict=True)


class RoutedRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    native: NativeGenerationRequest | None = None
    text: CompositionRequest | None = None
    image: HybridImageRequest | None = None
    remote_consent: bool = Field(default=False, strict=True)


class CompositionResponse(TextureGenerationResponse):
    cache_hit: bool


class HealthResponse(BaseModel):
    status: str
    project: str
