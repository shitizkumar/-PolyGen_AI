import asyncio
from contextlib import asynccontextmanager
import json
from logging import getLogger
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory, TemporaryFile
from threading import BoundedSemaphore

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel

from backend import image_provider, prompt_synthesis, text_provider
from backend.job_store import Claim, JobInput, JobQueueFull
from backend.jobs import GenerationJobs
from backend.uploads import busy, read_json
from backend.http_runtime import HttpRuntime, principal
from backend import generation_router
from backend.routing_store import RoutingLimit
from backend.spending import metered_job
from backend.settings import settings

from backend.schemas import (
    CompositionRequest,
    CompositionResponse,
    GenerationResponse,
    HealthResponse,
    ImageGenerationRequest,
    HybridImageRequest,
    NotebookResultRequest,
    NativeGenerationRequest,
    RoutedRequest,
    PromptRequest,
    TextureGenerationRequest,
    TextureGenerationResponse,
)
from backend.texture_pipeline import generate_textured_asset
from export_engine.glb import GLB_FILENAME, export_prepared_glb, job_glb_path
from native_engine.engine import GenerationBudget, GenerationSpec, NativeProvider, catalog, prepare_material_mesh
from native_engine.composition_cache import publish as publish_composition
from native_engine.prompt import parse_prompt, UnsupportedPrompt
from backend.hybrid_provider import run_hybrid, MAX_HYBRID_REQUEST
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
    payload = await _texture_input(request)
    job = await _enqueue(payload, principal(request) if payload.provider != "demo" else None)
    return await _wait_for_job(job)


@app.post("/generation/texture/jobs", status_code=202,
          openapi_extra=_json_schema(TextureGenerationRequest))
async def submit_texture_job(request: Request):
    payload = await _texture_input(request)
    return _submission(await _enqueue(payload, principal(request) if payload.provider != "demo" else None))


def _submission(job_id: str) -> dict:
    return {"id": job_id, "status_url": f"/generation/jobs/{job_id}"}


async def _queue_call(operation, *args):
    try:
        return await run_in_threadpool(operation, *args)
    except (OSError, sqlite3.Error) as exc:
        logger.exception("Generation queue storage is unavailable")
        raise HTTPException(503, "Generation queue is unavailable.") from exc


async def _enqueue(payload: JobInput, owner=None) -> str:
    await _queue_call(generation_jobs.start, _execute_job)
    try:
        return await _queue_call(generation_jobs.enqueue, payload, owner) if owner is not None else (
            await _queue_call(generation_jobs.enqueue, payload))
    except JobQueueFull as exc:
        raise busy() from exc


@app.get("/generation/jobs/{job_id}")
async def generation_job(job_id: str, request: Request):
    await _queue_call(generation_jobs.start, _execute_job)
    owner = await _queue_call(generation_jobs.store.route_owner,job_id)
    if owner and owner != principal(request):
        raise HTTPException(404, "Generation job not found.")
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
    kind = claim.payload.kind.split(":",1)[0]
    if (kind in ("routed-text", "native-text") or kind == "image-remote"
            or (kind == "routed-image" and claim.payload.provider == "consented")
            or (kind in ("texture","texture-pbr") and claim.payload.provider != "demo")):
        with metered_job(generation_jobs.store,claim) as meter:
            return _execute_metered(claim,meter)
    return _execute_metered(claim,None)


def _execute_metered(claim: Claim, meter) -> dict:
    payload = claim.payload
    kind, _, target = payload.kind.partition(":")
    try:
        if kind in ("texture", "texture-pbr") and payload.obj is not None:
            provider = _texture_provider(payload.provider)
            if payload.provider != "demo":
                meter.reserve("remote-texture")
            result = _run_texture(
                payload.obj, payload.prompt, provider, GLB_EXPORT_DIR, claim.id,
                pbr=kind == "texture-pbr", target_triangles=int(target) if target else None,
            )
        elif kind == "mesh":
            _require_mesh_provider()
            result = _run_mesh(payload.prompt, OBJ_EXPORT_DIR)
        elif kind == "mesh-glb":
            result = _run_text_glb(payload.prompt, claim.id)
        elif kind == "image" and payload.obj is not None:
            filename, provider_name = image_provider.reconstruct(payload.obj, GLB_EXPORT_DIR, claim.id)
            result = _glb_result(filename, provider_name)
        elif kind == "image-remote" and payload.obj is not None:
            filename = image_provider.reconstruct_remote(
                payload.obj, GLB_EXPORT_DIR, claim.id, lambda: generation_jobs.store.owns(claim),
            )
            result = _glb_result(filename, "Remote TripoSR")
        elif kind == "image-notebook" and payload.obj is not None:
            obj, png = image_provider.decode_notebook_result(json.loads(payload.obj))
            filename = image_provider.publish_notebook_pair(obj, png, GLB_EXPORT_DIR, claim.id)
            result = _glb_result(filename, "Notebook result import")
        elif kind == "native":
            result = _run_native(NativeGenerationRequest.model_validate_json(payload.prompt), claim.id)
        elif kind == "native-text":
            spec = CompositionRequest.model_validate_json(payload.prompt)
            plan, _ = generation_router.text_plan(spec)
            result = _run_composition(plan, claim.id)
        elif kind == "image-hybrid" and payload.obj is not None:
            result = run_hybrid(payload.obj, GLB_EXPORT_DIR, claim.id, lambda: generation_jobs.store.owns(claim))
        elif kind in ("routed-native","routed-text","routed-image"):
            result = generation_router.run(
                claim,generation_jobs.store,GLB_EXPORT_DIR,_run_native,_run_composition,_glb_result,
            )
        else:
            raise ValueError("Invalid persisted generation job.")
        return {"status": "succeeded", "result": result if isinstance(result, dict) else result.model_dump(mode="json")}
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
    kind = "texture-pbr" if payload.pbr else "texture"
    if payload.target_triangles is not None:
        kind = f"{kind}:{payload.target_triangles}"
    return JobInput(kind, payload.prompt, payload.provider, obj)


def _texture_provider(mode: str | None):
    if mode == "demo":
        return DeterministicTestProvider()
    try:
        return RemoteStableDiffusionProvider.from_env()
    except (TextureValidationError, UnicodeError) as exc:
        raise HTTPException(503, "Stable Diffusion is not configured.") from exc


def _run_texture(obj, prompt, provider, output_dir, job_id: str, *, pbr: bool = False,
                 target_triangles: int | None = None):
    try:
        options = {"pbr": True} if pbr else {}
        if target_triangles is not None:
            options["target_triangles"] = target_triangles
        filename = generate_textured_asset(obj, prompt, provider, output_dir, job_id, **options)
    except InvalidTextureMesh as exc:
        message = ("The OBJ could not meet the QEM budget. Check geometry and authored UVs."
                   if target_triangles else "The OBJ has invalid geometry or UV coordinates.")
        raise HTTPException(422, message) from exc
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

    name = "procedural-pbr" if pbr and provider.is_test_provider else provider.name
    return _glb_result(filename, name, demo=provider.is_test_provider)


def _glb_result(filename: str, provider: str, *, demo: bool = False):
    preview_url = f"/artifacts/glb/{filename}"
    return TextureGenerationResponse(
        filename=filename,
        preview_url=preview_url,
        download_url=f"{preview_url}?download=true",
        provider=provider,
        is_demo=demo,
    )


@app.get("/generation/native/catalog")
def native_catalog():
    return [{key: asset[key] for key in ("id", "name", "category")} for asset in catalog().values()]


@app.post("/generation/native/jobs", status_code=202,
          openapi_extra=_json_schema(NativeGenerationRequest))
async def submit_native_job(request: Request):
    spec = await read_json(request, NativeGenerationRequest, 4096, upload_slots, UPLOAD_TIMEOUT_SECONDS)
    if spec.asset_id not in catalog():
        raise HTTPException(422, "Unknown native asset.")
    return _submission(await _enqueue(JobInput("native", spec.model_dump_json())))


def _run_native(spec, job_id):
    published = job_glb_path(GLB_EXPORT_DIR, job_id)
    if _artifact(GLB_EXPORT_DIR, published.name):
        return _glb_result(published.name, "Native procedural")
    budget = GenerationBudget(max_triangles=min(12_000, settings.max_triangles),
                              max_vertices=min(36_000, settings.max_vertices))
    try:
        geometry = NativeProvider().generate(GenerationSpec(**spec.model_dump()), budget)
        prepared, materials = prepare_material_mesh(geometry, spec.material)
        if len(prepared.vertices) > budget.max_vertices:
            raise ValueError("Native UVs exceed the output vertex budget.")
        export_prepared_glb(prepared, materials, GLB_EXPORT_DIR, job_id=job_id)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return _glb_result(published.name, "Native procedural")


@app.post("/generation/text/native/jobs", status_code=202,
          openapi_extra=_json_schema(CompositionRequest))
async def submit_composition_job(request: Request):
    spec = await read_json(request, CompositionRequest, 4096, upload_slots, UPLOAD_TIMEOUT_SECONDS)
    owner = None
    try:
        parse_prompt(spec.prompt, spec.seed, spec.target_triangles)
    except UnsupportedPrompt as exc:
        if prompt_synthesis.configuration() is None:
            raise HTTPException(422, str(exc)) from exc
        owner = principal(request)
    return _submission(await _enqueue(JobInput("native-text", spec.model_dump_json()), owner))


def _run_composition(plan, job_id):
    budget = GenerationBudget(max_triangles=min(12_000, settings.max_triangles),
                              max_vertices=min(36_000, settings.max_vertices))
    try:
        filename, cache_hit = publish_composition(plan, budget, GLB_EXPORT_DIR, job_id)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    response = _glb_result(filename, "Native composition")
    return CompositionResponse(**response.model_dump(), cache_hit=cache_hit)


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
    return {"available": available, "model": "shap-e", "message": message,
            "prompt_synthesis": prompt_synthesis.configuration() is not None}


@app.post("/generate", response_model=GenerationResponse,
          openapi_extra=_json_schema(PromptRequest))
async def generate_asset(request: Request):
    job = await _enqueue(await _mesh_input(request))
    return await _wait_for_job(job)


@app.post("/generation/text/jobs", status_code=202, openapi_extra=_json_schema(PromptRequest))
async def submit_mesh_job(request: Request):
    return _submission(await _enqueue(await _mesh_input(request)))


@app.post("/generation/text/glb/jobs", status_code=202, openapi_extra=_json_schema(PromptRequest))
async def submit_text_glb_job(request: Request):
    payload = await _mesh_input(request)
    return _submission(await _enqueue(JobInput("mesh-glb", payload.prompt)))


@app.get("/generation/image/status")
def image_status():
    return image_provider.availability()


@app.post("/generation/image/jobs", status_code=202, openapi_extra=_json_schema(ImageGenerationRequest))
async def submit_image_job(request: Request):
    payload = await read_json(request, ImageGenerationRequest, image_provider.MAX_IMAGE_REQUEST_BYTES,
                              upload_slots, UPLOAD_TIMEOUT_SECONDS)
    kind = "image"
    if payload.provider == "remote":
        if not payload.allow_remote_upload:
            raise HTTPException(403, "Confirm sending the source image to the configured remote worker.")
        if len(payload.views) != 1:
            raise HTTPException(422, "Remote TripoSR supports one image per reconstruction.")
        if not image_provider.availability()["remote"]:
            raise HTTPException(503, "Remote TripoSR is unavailable.")
        kind = "image-remote"
    else:
        image_provider.require_provider(len(payload.views))
    await run_in_threadpool(image_provider.unpack_views, payload.views)
    owner = principal(request) if kind == "image-remote" else None
    return _submission(await _enqueue(JobInput(kind, "", obj=json.dumps(payload.views).encode("ascii")),owner))


@app.post("/generation/image/hybrid/jobs", status_code=202,
          openapi_extra=_json_schema(HybridImageRequest))
async def submit_hybrid_job(request: Request):
    payload = await read_json(request, HybridImageRequest, MAX_HYBRID_REQUEST,
                              upload_slots, UPLOAD_TIMEOUT_SECONDS)
    if bool(payload.source) != bool(payload.source_format):
        raise HTTPException(422, "Supply both a source mesh and its format.")
    if payload.base_texture and payload.source_format != "obj":
        raise HTTPException(422, "A separate base-color texture requires an OBJ source.")
    return _submission(await _enqueue(JobInput("image-hybrid", "", obj=payload.model_dump_json().encode("utf-8"))))


@app.delete("/generation/image/jobs/{job_id}", status_code=202)
@app.delete("/generation/router/jobs/{job_id}", status_code=202)
async def cancel_image_job(job_id: str, request: Request):
    await _queue_call(generation_jobs.start, _execute_job)
    if not await _queue_call(generation_jobs.store.cancel_remote_image, job_id, principal(request)):
        raise HTTPException(409, "This job cannot be cancelled.")
    return {"status": "cancelled"}


def _route_reuse(encoded):
    if not encoded:
        return None
    result = json.loads(encoded)
    asset = result["result"]
    filename = asset.get("filename","")
    if not GLB_FILENAME.fullmatch(filename) or not _artifact(GLB_EXPORT_DIR,filename):
        return None
    before = asset.get("before_url")
    if before:
        before_name = before.rsplit("/",1)[-1]
        if not GLB_FILENAME.fullmatch(before_name) or not _artifact(GLB_EXPORT_DIR,before_name):
            return None
    asset["cache_hit"] = True
    asset["decision"] = f"Reused validated {asset['engine']} result"
    return json.dumps(result),asset["engine"]


def _route_admit(owner, kind, payload, consent):
    fingerprint = generation_router.request_key(kind,payload,consent,settings.max_triangles,settings.max_vertices)
    engine = {"native":"native","text":"composition","image":"hybrid"}[kind]
    serialized = payload.model_dump_json()
    job = JobInput(f"routed-{kind}", "" if kind == "image" else serialized,
                   "consented" if consent else None, serialized.encode("utf-8") if kind == "image" else None)
    return generation_jobs.enqueue_routed(job,owner,fingerprint,settings.user_monthly_generations,
                                          engine,_route_reuse)


@app.post("/generation/router/jobs", status_code=202, openapi_extra=_json_schema(RoutedRequest))
async def submit_routed_job(request: Request):
    payload = await read_json(request,RoutedRequest,MAX_HYBRID_REQUEST+1024,upload_slots,UPLOAD_TIMEOUT_SECONDS)
    kind, spec = generation_router.request_parts(payload)
    await _queue_call(generation_jobs.start,_execute_job)
    try:
        identifier, reused = await _queue_call(_route_admit,principal(request),kind,spec,payload.remote_consent)
    except JobQueueFull as exc:
        raise busy() from exc
    except RoutingLimit as exc:
        raise HTTPException(429,str(exc)) from exc
    return {**_submission(identifier),"deduplicated":reused}


@app.get("/generation/router/usage")
async def router_usage(request: Request):
    await _queue_call(generation_jobs.start,_execute_job)
    usage = await _queue_call(generation_jobs.store.usage,principal(request),settings.remote_triposr_price_paise)
    return {**usage,"budget_paise":settings.monthly_budget_paise,"offline_default":True,
            "remote_available":generation_router.configuration() is not None,
            "remote_quote_paise":settings.remote_triposr_price_paise,
            "generation_quota":settings.user_monthly_generations,
            "remote_quota":settings.user_monthly_remote_attempts}


@app.post("/generation/image/notebook/jobs", status_code=202,
          openapi_extra=_json_schema(NotebookResultRequest))
async def import_notebook_result(request: Request):
    payload = await read_json(request, NotebookResultRequest, image_provider.remote_triposr.MAX_RESPONSE,
                              upload_slots, UPLOAD_TIMEOUT_SECONDS)
    try:
        await run_in_threadpool(image_provider.decode_notebook_result, payload.model_dump())
    except ValueError:
        raise HTTPException(422, "The notebook result exceeds upload limits or contains invalid base64.") from None
    return _submission(await _enqueue(JobInput("image-notebook", "", obj=payload.model_dump_json().encode("ascii"))))


def _run_text_glb(prompt, job_id):
    published = job_glb_path(GLB_EXPORT_DIR, job_id)
    provider_name = "Shap-E + procedural PBR"
    if published.is_file() and not published.is_symlink():
        return _glb_result(published.name, provider_name)
    _require_mesh_provider()
    with TemporaryDirectory(prefix="polygen-text-") as workspace:
        directory = Path(workspace)
        generated = _run_mesh(prompt, directory)
        obj = directory / generated.model_path.rsplit("/", 1)[-1]
        with obj.open("rb") as stream:
            geometry = stream.read(MAX_OBJ_BYTES + 1)
        if len(geometry) > MAX_OBJ_BYTES:
            raise HTTPException(422, "Generated mesh exceeds the OBJ size limit.")
        result = _run_texture(geometry, prompt, _texture_provider("demo"), GLB_EXPORT_DIR, job_id, pbr=True)
    return _glb_result(result.filename, provider_name)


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
