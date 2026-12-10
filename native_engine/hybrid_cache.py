"""Content-addressed hybrid assets and their before/after report."""

from hashlib import sha256
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from threading import Lock
from uuid import uuid4

from export_engine.glb import export_prepared_glb, job_glb_path
from native_engine.composition_cache import _valid
from native_engine.engine import ENGINE_VERSION, catalog
from native_engine.hybrid import AUTO_TEMPLATES, run

VERSION = 4
CACHE_LIMIT = 32
_KEY = re.compile(r"[a-f0-9]{64}")
_lock = Lock()


def fingerprint(views, method, preset, material, source, source_format, base):
    selected = (preset,) if preset else AUTO_TEMPLATES if method == "auto" else ()
    manifest = [VERSION,ENGINE_VERSION,method,preset,material,source_format,
                [(name,sha256(data).hexdigest()) for name,data in sorted(views.items())],
                sha256(source or b"").hexdigest(),sha256(base or b"").hexdigest(),
                [catalog().get(key) for key in selected]]
    return sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()


def _export(mesh, asset, directory, name):
    path = directory / name
    if isinstance(asset, bytes):
        path.write_bytes(asset)
    else:
        exported = export_prepared_glb(mesh,asset,directory).glb_path
        exported.replace(path)


def _prune(root):
    entries = []
    for directory in root.iterdir():
        if _KEY.fullmatch(directory.name) and directory.is_dir() and not directory.is_symlink():
            try:
                entries.append(((directory / "report.json").stat().st_mtime_ns,directory))
            except FileNotFoundError:
                pass
    for _,directory in sorted(entries)[:-CACHE_LIMIT]:
        for name in ("before.glb","after.glb","report.json"):
            (directory / name).unlink(missing_ok=True)
        try:
            directory.rmdir()
        except OSError:
            pass


def publish(views, method, preset, material, source, source_format, base, output_dir, job_id, checkpoint):
    root = Path(output_dir).resolve()
    cache = root / ".hybrid-cache"
    cache.mkdir(parents=True,exist_ok=True)
    if cache.is_symlink():
        raise OSError("Invalid hybrid cache directory.")
    key = fingerprint(views,method,preset,material,source,source_format,base)
    entry = cache / key
    hit = _valid(entry / "after.glb") and _valid(entry / "before.glb") and not entry.is_symlink()
    if not hit:
        with TemporaryDirectory(dir=cache) as folder:
            work = Path(folder)
            original = None
            if source:
                original = work / f"source.{source_format}"
                original.write_bytes(source)
            mesh,before,after,report = run(views,method,preset,material,original,base,checkpoint)
            staged = work / "result"
            staged.mkdir()
            _export(mesh,before,staged,"before.glb")
            checkpoint()
            _export(mesh,after,staged,"after.glb")
            (staged / "report.json").write_text(json.dumps(report,allow_nan=False),encoding="utf-8")
            checkpoint()
            with _lock:
                try:
                    staged.rename(entry)
                except OSError:
                    if not (_valid(entry / "after.glb") and _valid(entry / "before.glb") and not entry.is_symlink()):
                        raise
    before_id = sha256(f"{job_id}-before".encode()).hexdigest()[:32]
    destinations = [job_glb_path(root,before_id),job_glb_path(root,job_id)]
    checkpoint()
    with _lock:
        report = json.loads((entry / "report.json").read_text(encoding="utf-8"))
        for filename,target in zip(("before.glb","after.glb"),destinations,strict=True):
            try:
                os.link(entry / filename,target)
            except FileExistsError:
                if not _valid(target):
                    raise
        _prune(cache)
    return destinations[1].name,destinations[0].name,report,hit
