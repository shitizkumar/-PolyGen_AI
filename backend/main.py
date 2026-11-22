from logging import getLogger
from pathlib import Path
from threading import BoundedSemaphore

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from pydantic import ValidationError

from backend.schemas import (
    GenerationResponse,
    HealthResponse,
    PromptRequest,
    TextureGenerationRequest,
    TextureGenerationResponse,
)
from backend.texture_pipeline import generate_textured_asset
from export_engine.glb import GLB_EXPORT_DIR, GLB_FILENAME
from texture_engine import DeterministicTestProvider, RemoteStableDiffusionProvider
from texture_engine.engine import InvalidTextureMesh, TextureProviderError
from texture_engine.validation import TextureValidationError

MAX_OBJ_BYTES = 10 * 1024 * 1024
MAX_TEXTURE_REQUEST_BYTES = 16 * 1024 * 1024
texture_slot = BoundedSemaphore()
logger = getLogger(__name__)


app = FastAPI(
    title="PolyGen AI",
    description="Generative Text-to-3D Asset Pipeline",
    version="1.0.0",
)


def _glb_artifact(filename: str) -> Path | None:
    if not GLB_FILENAME.fullmatch(filename):
        return None
    root = GLB_EXPORT_DIR.resolve()
    path = root / filename
    if path.is_symlink() or path.resolve().parent != root or not path.is_file():
        return None
    return path


@app.get("/artifacts/glb", response_model=list[str])
def list_glb_artifacts():
    if not GLB_EXPORT_DIR.is_dir():
        return []
    return sorted(
        path.name for path in GLB_EXPORT_DIR.iterdir() if _glb_artifact(path.name)
    )


@app.get("/artifacts/glb/{filename}", response_class=FileResponse)
def serve_glb_artifact(filename: str, download: bool = False):
    path = _glb_artifact(filename)
    if path is None:
        raise HTTPException(status_code=404, detail="GLB artifact not found.")
    return FileResponse(
        path,
        media_type="model/gltf-binary",
        filename=filename,
        content_disposition_type="attachment" if download else "inline",
    )


@app.get("/generation/texture/providers", response_model=list[str])
def texture_providers():
    try:
        RemoteStableDiffusionProvider.from_env()
    except (TextureValidationError, UnicodeError):
        return ["demo"]
    return ["demo", "stable-diffusion"]


@app.post(
    "/generation/texture",
    response_model=TextureGenerationResponse,
    status_code=201,
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "application/json": {"schema": TextureGenerationRequest.model_json_schema()}
            },
        },
    },
)
async def generate_texture(request: Request):
    if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "application/json":
        raise HTTPException(415, "Send an application/json request.")
    if not texture_slot.acquire(blocking=False):
        raise HTTPException(429, "Texture generation is busy. Try again shortly.")
    try:
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > MAX_TEXTURE_REQUEST_BYTES:
                raise HTTPException(413, "Texture generation request exceeds 16 MiB.")
            body.extend(chunk)
        try:
            payload = TextureGenerationRequest.model_validate_json(body)
            obj = payload.obj_source.encode("utf-8")
        except (ValidationError, UnicodeError) as exc:
            raise HTTPException(
                422, "Provide OBJ text, a 3–500 character prompt, and a supported provider."
            ) from exc
        if len(obj) > MAX_OBJ_BYTES:
            raise HTTPException(413, "OBJ files must be at most 10 MiB.")

        if payload.provider == "demo":
            provider = DeterministicTestProvider()
        else:
            try:
                provider = RemoteStableDiffusionProvider.from_env()
            except (TextureValidationError, UnicodeError) as exc:
                raise HTTPException(503, "Stable Diffusion is not configured.") from exc

        try:
            filename = await run_in_threadpool(
                generate_textured_asset, obj, payload.prompt, provider, GLB_EXPORT_DIR
            )
        except InvalidTextureMesh as exc:
            raise HTTPException(422, "The OBJ has invalid geometry or UV coordinates.") from exc
        except (TextureProviderError, TextureValidationError) as exc:
            if not provider.is_test_provider:
                raise HTTPException(502, "Stable Diffusion did not return a usable texture.") from exc
            logger.exception("Demo texture generation failed")
            raise HTTPException(500, "Could not generate the demo texture.") from exc
        except ValueError as exc:
            raise HTTPException(422, "The textured OBJ could not be exported as GLB.") from exc
        except Exception as exc:
            logger.exception("Textured GLB pipeline failed")
            raise HTTPException(500, "Could not create the GLB export.") from exc
    finally:
        texture_slot.release()

    preview_url = f"/artifacts/glb/{filename}"
    return TextureGenerationResponse(
        filename=filename,
        preview_url=preview_url,
        download_url=f"{preview_url}?download=true",
        provider=provider.name,
        is_demo=provider.is_test_provider,
    )


@app.get("/health", response_model=HealthResponse)
def health_check():
    return HealthResponse(
        status="ok",
        project="PolyGen AI",
    )


@app.get("/generation/status")
def generation_status():
    return {
        "available": False,
        "model": "shap-e",
        "message": "Model inference is not configured for this environment.",
    }


@app.post("/generate", response_model=GenerationResponse)
def generate_asset(payload: PromptRequest):
    raise HTTPException(
        status_code=503,
        detail="Text-to-3D generation is not available yet.",
    )
