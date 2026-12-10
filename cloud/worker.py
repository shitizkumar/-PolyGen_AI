"""Authenticated single-slot worker for an operator-managed hosted Linux runtime."""

import asyncio
import base64
from hmac import compare_digest
import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from fastapi import FastAPI, HTTPException, Request

MAX_IMAGE = 4 * 1024 * 1024
MAX_REQUEST = 4 * ((MAX_IMAGE + 2) // 3) + 32
MAX_OBJ = 8 * 1024 * 1024
MAX_PNG = 5 * 1024 * 1024
JOB_ID = re.compile(r"[a-f0-9]{32}")
TOKEN = os.environ.get("POLYGEN_WORKER_TOKEN", "")
TIMEOUT = 300
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
job = None


@app.middleware("http")
async def private_response(request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = "private, no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


@app.get("/")
async def health():
    return {"status": "ok"}


def authorize(request, identifier):
    header = request.headers.get("Authorization", "").encode("utf-8")
    if len(TOKEN) < 32 or not compare_digest(header, f"Bearer {TOKEN}".encode("utf-8")):
        raise HTTPException(401, "Authentication required.")
    if not JOB_ID.fullmatch(identifier):
        raise HTTPException(404, "Job not found.")


async def read_image(request):
    body = bytearray()
    try:
        async with asyncio.timeout(10):
            async for chunk in request.stream():
                if len(body) + len(chunk) > MAX_REQUEST:
                    raise HTTPException(413, "Image request too large.")
                body.extend(chunk)
        parsed = json.loads(body)
        value = parsed["image"]
        if not isinstance(value, str):
            raise ValueError
        image = base64.b64decode(value, validate=True)
    except (TypeError, ValueError, KeyError, RecursionError):
        raise HTTPException(422, "Invalid image encoding.") from None
    except TimeoutError:
        raise HTTPException(408, "Upload timed out.") from None
    if not 0 < len(image) <= MAX_IMAGE:
        raise HTTPException(413, "Image exceeds the size limit.")
    return image


async def process_image(entry, image):
    if entry["status"] == "cancelled":
        return
    entry["status"] = "running"
    try:
        with TemporaryDirectory(prefix="triposr-cloud-") as tmp:
            workspace = Path(tmp)
            photo = workspace / "image"
            photo.write_bytes(image)
            output = workspace / "output"
            output.mkdir()
            process = await asyncio.create_subprocess_exec(
                sys.executable, str(Path(__file__).with_name("run_triposr.py")),
                os.environ["TRIPOSR_ROOT"], os.environ["TRIPOSR_WEIGHTS"], str(output), str(photo),
                stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            entry["process"] = process
            try:
                if entry["status"] == "cancelled" and process.returncode is None:
                    process.kill()
                if await asyncio.wait_for(process.wait(), TIMEOUT) != 0:
                    raise ValueError("Inference failed.")
            finally:
                if process.returncode is None:
                    process.kill()
                    await process.wait()
            result = {}
            for key, filename, limit in (("obj", "mesh.obj", MAX_OBJ), ("texture", "texture.png", MAX_PNG)):
                with (output / "0" / filename).open("rb") as file:
                    data = file.read(limit + 1)
                if not 0 < len(data) <= limit:
                    raise ValueError("Artifact exceeded configured limit.")
                result[key] = base64.b64encode(data).decode("ascii")
            entry.update(status="succeeded", result=result)
    except (OSError, KeyError, ValueError, TimeoutError):
        if entry["status"] != "cancelled":
            entry["status"] = "failed"
    finally:
        entry.pop("process", None)
        entry["finished"] = monotonic()


@app.put("/v1/jobs/{identifier}", status_code=202)
async def submit(identifier: str, request: Request):
    global job
    authorize(request, identifier)
    if job and job["id"] == identifier and monotonic() - job.get("finished", monotonic()) < 60:
        return {"status": job["status"]}
    if job and (not job["task"].done() or monotonic() - job.get("finished", monotonic()) < 5):
        raise HTTPException(429, "Worker busy.")
    image = await read_image(request)
    # No await between rechecking capacity and reserving the slot.
    if job and job["id"] == identifier and monotonic() - job.get("finished", monotonic()) < 60:
        return {"status": job["status"]}
    if job and (not job["task"].done() or monotonic() - job.get("finished", monotonic()) < 5):
        raise HTTPException(429, "Worker busy.")
    job = {"id": identifier, "status": "queued"}
    job["task"] = asyncio.create_task(process_image(job, image))
    return {"status": "queued"}


@app.get("/v1/jobs/{identifier}")
async def status(identifier: str, request: Request):
    authorize(request, identifier)
    if job is None or job["id"] != identifier or monotonic() - job.get("finished", monotonic()) >= 60:
        raise HTTPException(404, "Job not found.")
    return {"status": job["status"], **job.get("result", {})}


@app.delete("/v1/jobs/{identifier}")
async def cancel(identifier: str, request: Request):
    authorize(request, identifier)
    if job and job["id"] == identifier and not job["task"].done():
        entry = job
        entry["status"] = "cancelled"
        process = entry.get("process")
        if process and process.returncode is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
        entry.setdefault("finished", monotonic())
    if job and job["id"] == identifier:
        job.pop("result", None)
        job["status"] = "cancelled"
    return {"status": "cancelled"}
