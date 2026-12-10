"""Local, opt-in image reconstruction with a baked texture export contract."""

import base64
import binascii
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Lock

from fastapi import HTTPException
import numpy as np

from backend import remote_triposr
from backend.settings import settings
from export_engine.glb import export_prepared_glb, job_glb_path
from mesh_processing import load_uv_mesh

MAX_VIEW_BYTES = 4 * 1024 * 1024
MAX_IMAGE_REQUEST_BYTES = 12 * 1024 * 1024 + 1024
MAX_IMAGE_BYTES = 9 * 1024 * 1024
_inference = Lock()


def _file(path):
    return path is not None and path.is_absolute() and path.is_file()


def availability():
    root, weights = settings.triposr_root, settings.triposr_weights
    background = settings.triposr_background_model
    single = bool(
        _file(settings.triposr_python) and root and _file(root / "run.py")
        and weights and _file(weights / "config.yaml") and _file(weights / "model.ckpt")
        and _file(background) and background.name == "u2net.onnx"
    )
    return {"available": single, "multiview": _file(settings.multiview_adapter),
            "remote": remote_triposr.configuration() is not None,
            "model": "TripoSR",
            "message": "Local TripoSR is configured." if single else
                       "Single-view inference is unavailable. Local TripoSR is not configured."}


def unpack_views(views):
    decoded = []
    total = 0
    for value in views:
        if len(value) > 4 * ((MAX_VIEW_BYTES + 2) // 3):
            raise HTTPException(413, "Each image must be at most 4 MiB.")
        try:
            raw = base64.b64decode(value, validate=True)
        except (ValueError, binascii.Error) as exc:
            raise HTTPException(422, "Invalid base64 image.") from exc
        total += len(raw)
        if len(raw) > MAX_VIEW_BYTES or total > MAX_IMAGE_BYTES:
            raise HTTPException(413, "Images exceed the 4 MiB per view or 9 MiB total limit.")
        if raw.startswith(b"\x89PNG\r\n\x1a\n"):
            suffix = ".png"
        elif raw.startswith(b"\xff\xd8\xff"):
            suffix = ".jpg"
        elif raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
            suffix = ".webp"
        else:
            raise HTTPException(415, "Upload JPG, PNG or WebP images.")
        decoded.append((suffix, raw))
    return decoded


def require_provider(count):
    option = "available" if count == 1 else "multiview"
    if not availability()[option]:
        kind = "Single-view" if count == 1 else "Multi-view"
        raise HTTPException(503, f"{kind} reconstruction is unavailable. Configure a local provider.")


def reconstruct(payload, output_dir, job_id):
    views = unpack_views(json.loads(payload))
    provider = "TripoSR" if len(views) == 1 else "local-multiview"
    published = job_glb_path(output_dir, job_id)
    if published.is_file() and not published.is_symlink():
        return published.name, provider
    require_provider(len(views))

    with TemporaryDirectory(prefix="polygen-image-") as folder:
        workspace = Path(folder)
        inputs = []
        for index, (suffix, data) in enumerate(views):
            path = workspace / f"view-{index}{suffix}"
            path.write_bytes(data)
            inputs.append(str(path))
        output = workspace / "output"
        output.mkdir()
        environment = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
        # The adapter is installed by the operator and receives no user-controlled command arguments.
        if provider == "TripoSR":
            command = [str(settings.triposr_python), str(Path(__file__).with_name("triposr_runner.py")),
                       str(settings.triposr_root), str(settings.triposr_weights), str(output), *inputs]
            environment["U2NET_HOME"] = str(settings.triposr_background_model.parent)
            environment.setdefault("OMP_NUM_THREADS", "4")
            mesh_folder = output / "0"
            cwd = settings.triposr_root
        else:
            command = [sys.executable, str(settings.multiview_adapter), str(output), *inputs]
            mesh_folder = output
            cwd = workspace
        try:
            with _inference:
                process = subprocess.run(command, cwd=cwd, env=environment, timeout=settings.image_timeout,
                                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                         stderr=subprocess.DEVNULL, check=False)
            if process.returncode == 3:
                raise HTTPException(422, "Provider could not decode the supplied images.")
            process.check_returncode()
            mesh = mesh_folder / "mesh.obj"
            texture = mesh_folder / "texture.png"
            if mesh.stat().st_size > 32 * 1024 * 1024:
                raise ValueError("Reconstruction mesh exceeds the OBJ size limit.")
            _publish(mesh, texture, output_dir, job_id)
        except subprocess.TimeoutExpired as exc:
            raise HTTPException(504, "Local image reconstruction timed out.") from exc
        except (subprocess.CalledProcessError, OSError, ValueError) as exc:
            raise HTTPException(502, "Local image provider failed to produce a usable textured mesh.") from exc
    return published.name, provider


def _publish(mesh, texture, output_dir, job_id, active=lambda: True):
    prepared = load_uv_mesh(mesh, max_vertices=settings.max_vertices, max_triangles=settings.max_triangles,
                            require_uv=True)
    referenced = prepared.vertices[np.unique(prepared.faces)]
    centered = referenced - referenced.mean(axis=0)
    if np.linalg.matrix_rank(centered) != 3:
        raise ValueError("Reconstruction is planar.")
    if not active():
        raise HTTPException(409, "Remote reconstruction was cancelled.")
    export_prepared_glb(prepared, texture, output_dir, job_id=job_id)


def reconstruct_remote(payload, output_dir, job_id, active):
    published = job_glb_path(output_dir, job_id)
    if published.is_file() and not published.is_symlink():
        return published.name
    [(_, image)] = unpack_views(json.loads(payload))
    obj, png = remote_triposr.reconstruct(image, job_id, active)
    return publish_notebook_pair(obj, png, output_dir, job_id, active)


def decode_notebook_result(payload):
    obj = remote_triposr.decode_part(payload, "obj", remote_triposr.MAX_OBJ_BYTES)
    png = remote_triposr.decode_part(payload, "texture", remote_triposr.MAX_PNG_BYTES)
    return obj, png


def publish_notebook_pair(obj, png, output_dir, job_id, active=lambda: True):
    with TemporaryDirectory(prefix="polygen-remote-") as directory:
        mesh, texture = Path(directory) / "mesh.obj", Path(directory) / "texture.png"
        mesh.write_bytes(obj)
        texture.write_bytes(png)
        try:
            _publish(mesh, texture, output_dir, job_id, active)
        except (OSError, ValueError):
            raise HTTPException(422, "Result did not contain a usable textured 3D mesh.") from None
    return job_glb_path(output_dir, job_id).name
