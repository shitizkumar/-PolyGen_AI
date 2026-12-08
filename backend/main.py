import asyncio
from contextlib import asynccontextmanager
from logging import getLogger
from pathlib import Path
import sqlite3
from tempfile import TemporaryFile
from threading import BoundedSemaphore

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel

from backend import text_provider
from backend.job_store import Claim, JobInput, JobQueueFull
from backend.jobs import GenerationJobs
from backend.uploads import busy, read_json
from backend.http_runtime import HttpRuntime
from backend.settings import settings

from backend.schemas import (
    GenerationResponse,
    HealthResponse,
    PromptRequest,
    TextureGenerationRequest,
    TextureGenerationResponse,
)
from backend.texture_pipeline import generate_textured_asset
from export_engine.glb import GLB_FILENAME
from texture_engine import DeterministicTestProvider, RemoteStableDiffusionProvider
from texture_engine.engine import InvalidTextureMesh, TextureProviderError
from texture_engine.validation import TextureValidationError

MAX_OBJ_BYTES = 10 * 1024 * 1024
MAX_TEXTURE_REQUEST_BYTES = 16 * 1024 * 1024
upload_slots = BoundedSemaphore(settings.upload_slots)
generation_jobs = GenerationJobs(
    settings.job_workers, settings.pending_jobs, history=128,
    path=settings.job_database or settings.artifact_dir / "jobs.sqlite3",
    capacity=settings.job_capacity, lease=settings.job_lease_seconds,
    attempts=settings.job_max_attempts,
)
UPLOAD_TIMEOUT_SECONDS = settings.upload_timeout
GLB_EXPORT_DIR = settings.artifact_dir / "exports"
OBJ_EXPORT_DIR = settings.artifact_dir / "meshes"
logger = getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    jobs = generation_jobs
    await run_in_threadpool(jobs.start, _execute_job)
    try:
        yield
    finally:
        await run_in_threadpool(jobs.stop)


app = FastAPI(
    lifespan=lifespan,
    title="PolyGen AI",
    description="Generative Text-to-3D Asset Pipeline",
    version="1.0.0",
)



http_runtime = HttpRuntime()
app.middleware("http")(http_runtime)


@app.get("/metrics", response_class=PlainTextResponse, include_in_schema=False)
async def metrics():
    await _queue_call(generation_jobs.start, _execute_job)
    queued, running, completed, processing_seconds = await _queue_call(generation_jobs.metrics)
    counts = [
        f'polygen_http_requests_total{{status_class="{kind}"}} {total}'
        for kind, total in http_runtime.totals.items()
    ]
    return "\n".join([
        "# TYPE polygen_http_requests_total counter",
        *counts,
        "# TYPE polygen_http_request_seconds_total counter",
        f"polygen_http_request_seconds_total {http_runtime.seconds}",
        "# TYPE polygen_http_active gauge",
        f"polygen_http_active {http_runtime.active}",
        "# TYPE polygen_jobs_queued gauge",
        f"polygen_jobs_queued {queued}",
        "# TYPE polygen_jobs_running gauge",
        f"polygen_jobs_running {running}",
        "# TYPE polygen_jobs_completed_total counter",
        f"polygen_jobs_completed_total {completed}",
        "# TYPE polygen_job_processing_seconds_total counter",
        f"polygen_job_processing_seconds_total {processing_seconds}",
    ]) + "\n"


@app.get("/ready", response_model=HealthResponse)
def readiness():
    try:
        GLB_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
        with TemporaryFile(dir=GLB_EXPORT_DIR):
            pass
        generation_jobs.start(_execute_job)
        generation_jobs.metrics()
    except (OSError, sqlite3.Error) as exc:
        raise HTTPException(503, "Artifact storage is unavailable.") from exc
    return HealthResponse(status="ok", project="PolyGen AI")


def _artifact(root: Path, filename: str) -> Path | None:
    root = root.resolve()
    path = root / filename
    if path.is_symlink() or path.resolve().parent != root or not path.is_file():
        return None
    return path


@app.get("/artifacts/glb", response_model=list[str])
def list_glb_artifacts():
    if not GLB_EXPORT_DIR.is_dir():
        return []
    return sorted(
        path.name for path in GLB_EXPORT_DIR.iterdir() if GLB_FILENAME.fullmatch(path.name) and _artifact(GLB_EXPORT_DIR, path.name)
    )


@app.get("/artifacts/glb/{filename}", response_class=FileResponse)
def serve_glb_artifact(filename: str, download: bool = False):
    path = _artifact(GLB_EXPORT_DIR, filename) if GLB_FILENAME.fullmatch(filename) else None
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


def _json_schema(schema: type[BaseModel]) -> dict:
    return {"requestBody": {"required": True, "content": {
        "application/json": {"schema": schema.model_json_schema()},
    }}}


@app.post(
    "/generation/texture",
    response_model=TextureGenerationResponse,
    status_code=201,
    openapi_extra=_json_schema(TextureGenerationRequest),
)
async def generate_texture(request: Request):
    job = await _enqueue(await _texture_input(request))
    return await _wait_for_job(job)


@app.post("/generation/texture/jobs", status_code=202,
          openapi_extra=_json_schema(TextureGenerationRequest))
async def submit_texture_job(request: Request):
    return _submission(await _enqueue(await _texture_input(request)))


def _submission(job_id: str) -> dict:
    return {"id": job_id, "status_url": f"/generation/jobs/{job_id}"}


async def _queue_call(operation, *args):
    try:
        return await run_in_threadpool(operation, *args)
    except (OSError, sqlite3.Error) as exc:
        logger.exception("Generation queue storage is unavailable")
        raise HTTPException(503, "Generation queue is unavailable.") from exc


async def _enqueue(payload: JobInput) -> str:
    await _queue_call(generation_jobs.start, _execute_job)
    try:
        return await _queue_call(generation_jobs.enqueue, payload)
    except JobQueueFull as exc:
        raise busy() from exc


@app.get("/generation/jobs/{job_id}")
async def generation_job(job_id: str):
    await _queue_call(generation_jobs.start, _execute_job)
    status = await _queue_call(generation_jobs.get, job_id)
    if status is None:
        raise HTTPException(404, "Generation job not found.")
    return status


async def _wait_for_job(job_id: str):
    jobs = generation_jobs
    ready = asyncio.Event()
    loop = asyncio.get_running_loop()
    jobs.listen(job_id, lambda: loop.call_soon_threadsafe(ready.set))
    try:
        while True:
            job = await _queue_call(jobs.get, job_id)
            if job is None:
                raise HTTPException(404, "Generation job not found.")
            if job["status"] == "succeeded":
                return job["result"]
            if job["status"] == "failed":
                error = job["error"]
                raise HTTPException(error["status_code"], error["detail"])
            try:
                await asyncio.wait_for(ready.wait(), timeout=0.1)
            except TimeoutError:
                pass  # Another server may own this job.
    finally:
        jobs.unlisten(job_id)


def _execute_job(claim: Claim) -> dict:
    payload = claim.payload
    try:
        if payload.kind in ("texture", "texture-pbr") and payload.obj is not None:
            provider = _texture_provider(payload.provider)
            result = _run_texture(
                payload.obj, payload.prompt, provider, GLB_EXPORT_DIR, claim.id,
                pbr=payload.kind == "texture-pbr",
            )
        elif payload.kind == "mesh":
            _require_mesh_provider()
            result = _run_mesh(payload.prompt, OBJ_EXPORT_DIR)
        else:
            raise ValueError("Invalid persisted generation job.")
        return {"status": "succeeded", "result": result.model_dump(mode="json")}
    except HTTPException as exc:
        return {"status": "failed", "error": {"status_code": exc.status_code, "detail": exc.detail}}


async def _texture_input(request: Request) -> JobInput:
    payload = await read_json(request, TextureGenerationRequest, MAX_TEXTURE_REQUEST_BYTES,
                              upload_slots, UPLOAD_TIMEOUT_SECONDS)
    try:
        obj = payload.obj_source.encode("utf-8")
    except UnicodeError as exc:
        raise HTTPException(422, "OBJ source must be UTF-8 text.") from exc
    if len(obj) > MAX_OBJ_BYTES:
        raise HTTPException(413, "OBJ files must be at most 10 MiB.")

    if payload.provider != "demo":
        _texture_provider(payload.provider)
    return JobInput("texture-pbr" if payload.pbr else "texture", payload.prompt, payload.provider, obj)


def _texture_provider(mode: str | None):
    if mode == "demo":
        return DeterministicTestProvider()
    try:
        return RemoteStableDiffusionProvider.from_env()
    except (TextureValidationError, UnicodeError) as exc:
        raise HTTPException(503, "Stable Diffusion is not configured.") from exc


def _run_texture(obj, prompt, provider, output_dir, job_id: str, *, pbr: bool = False):
    try:
        options = {"pbr": True} if pbr else {}
        filename = generate_textured_asset(obj, prompt, provider, output_dir, job_id, **options)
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

    preview_url = f"/artifacts/glb/{filename}"
    return TextureGenerationResponse(
        filename=filename,
        preview_url=preview_url,
        download_url=f"{preview_url}?download=true",
        provider="procedural-pbr" if pbr and provider.is_test_provider else provider.name,
        is_demo=provider.is_test_provider,
    )


@app.get("/health", response_model=HealthResponse)
def health_check():
    return HealthResponse(
        status="ok",
        project="PolyGen AI",
    )


@app.get("/artifacts/obj/{filename}", response_class=FileResponse)
def serve_obj_artifact(filename: str):
    path = _artifact(OBJ_EXPORT_DIR, filename) if text_provider.OBJ_FILENAME.fullmatch(filename) else None
    if path is None:
        raise HTTPException(404, "OBJ artifact not found.")
    return FileResponse(path, media_type="text/plain", filename=filename)


@app.get("/generation/status")
def generation_status():
    available, message = text_provider.availability()
    return {"available": available, "model": "shap-e", "message": message}


@app.post("/generate", response_model=GenerationResponse,
          openapi_extra=_json_schema(PromptRequest))
async def generate_asset(request: Request):
    job = await _enqueue(await _mesh_input(request))
    return await _wait_for_job(job)


@app.post("/generation/text/jobs", status_code=202, openapi_extra=_json_schema(PromptRequest))
async def submit_mesh_job(request: Request):
    return _submission(await _enqueue(await _mesh_input(request)))


async def _mesh_input(request: Request) -> JobInput:
    prompt = await read_json(request, PromptRequest, 4096, upload_slots, UPLOAD_TIMEOUT_SECONDS)
    _require_mesh_provider()
    return JobInput("mesh", prompt.prompt)


def _require_mesh_provider() -> None:
    available, message = text_provider.availability()
    if not available:
        raise HTTPException(503, f"Text-to-3D generation is not available. {message}")


def _run_mesh(prompt: str, output_dir: Path) -> GenerationResponse:
    try:
        filename = text_provider.generate(prompt, output_dir)
    except Exception as exc:
        logger.exception("Local Shap-E generation failed")
        raise HTTPException(502, "Local Shap-E could not generate a mesh.") from exc
    return GenerationResponse(status="success", message="Mesh generated.",
                              model_path=f"/artifacts/obj/{filename}")
