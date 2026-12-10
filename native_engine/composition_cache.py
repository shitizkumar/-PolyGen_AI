"""Publish and reuse validated native composition GLBs with atomic filesystem links."""

from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import struct
from tempfile import TemporaryDirectory

from export_engine.glb import export_prepared_glb, job_glb_path
from native_engine.components import COMPONENTS
from native_engine.composition import compose
from native_engine.engine import ENGINE_VERSION, catalog

CACHE_VERSION = 1
CACHE_LIMIT = 128
_CACHE_NAME = re.compile(r"[0-9a-f]{64}\.glb")


def fingerprint(plan, budget):
    recipes = [COMPONENTS[obj.asset_id] if obj.asset_id in COMPONENTS else catalog()[obj.asset_id]
               for obj in plan.objects]
    data = json.dumps([CACHE_VERSION, ENGINE_VERSION, asdict(plan), asdict(budget), recipes],
                      sort_keys=True, separators=(",", ":"))
    return sha256(data.encode()).hexdigest()


def _valid(path):
    if path.is_symlink() or not path.is_file():
        return False
    try:
        with path.open("rb") as file:
            header = file.read(12)
            return len(header) == 12 and struct.unpack("<4sII", header) == (b"glTF", 2, path.stat().st_size)
    except FileNotFoundError:
        return False


def _trim(directory):
    entries = []
    for item in directory.iterdir():
        if _CACHE_NAME.fullmatch(item.name) and not item.is_symlink():
            try:
                entries.append((item.stat().st_mtime_ns, item))
            except FileNotFoundError:
                continue
    for _, item in sorted(entries)[:-CACHE_LIMIT]:
        item.unlink(missing_ok=True)


def publish(plan, budget, output_dir, job_id):
    output_dir = Path(output_dir).resolve()
    destination = job_glb_path(output_dir, job_id)
    if _valid(destination):
        return destination.name, True
    directory = output_dir / ".composition-cache"
    directory.mkdir(parents=True, exist_ok=True)
    if directory.is_symlink():
        raise OSError("Invalid composition cache directory.")
    path = directory / (fingerprint(plan, budget) + ".glb")
    try:
        if _valid(path):
            os.link(path, destination)
            return destination.name, True
    except FileNotFoundError:
        pass
    except FileExistsError:
        if _valid(destination):
            return destination.name, True
        raise
    generated = compose(plan, budget)
    mesh, material = generated.prepare()
    if len(mesh.vertices) > budget.max_vertices:
        raise ValueError("UV seams exceed the composition vertex budget.")
    with TemporaryDirectory(dir=directory) as staging:
        artifact = export_prepared_glb(mesh, material, Path(staging)).glb_path
        try:
            os.link(artifact, path)
        except FileExistsError:
            if not _valid(path):
                repaired = Path(staging) / "repair.glb"
                os.link(artifact, repaired)
                os.replace(repaired, path)
        try:
            os.link(artifact, destination)
        except FileExistsError:
            if not _valid(destination):
                raise OSError("The export contains an invalid artifact.") from None
    _trim(directory)
    return destination.name, False
