"""Bound hybrid CPU work, validate input bytes and expose durable artifact URLs."""

from time import monotonic

from fastapi import HTTPException

from backend.remote_triposr import decode_part
from backend.schemas import HybridImageRequest
from native_engine.hybrid_cache import publish
from native_engine.hybrid_glb import MAX_GLB
from native_engine.hybrid import LowConfidence
from native_engine.hybrid_image import UnsupportedForeground

MAX_HYBRID_REQUEST = 14 * 1024 * 1024
MAX_REFERENCE = 1100 * 1024
MAX_OBJ = 2 * 1024 * 1024
TIME_BUDGET = 25


def run_hybrid(payload, directory, job_id, active):
    started = monotonic()
    next_check = 0.0

    def checkpoint():
        nonlocal next_check
        now = monotonic()
        if now - started >= TIME_BUDGET:
            raise HTTPException(504, "Hybrid generation exceeded its CPU time budget.")
        if now >= next_check:
            if not active():
                raise HTTPException(409, "Hybrid generation was cancelled.")
            next_check = now + .08

    try:
        checkpoint()
        request = HybridImageRequest.model_validate_json(payload)
        fields = request.model_dump()
        views = {name:decode_part(fields,name,MAX_REFERENCE) for name in ("front","back","side") if fields[name]}
        if not views or ("front" not in views and not request.source):
            raise ValueError("Supply a front reference for reconstruction or at least one view for refinement.")
        source = decode_part(fields,"source",MAX_OBJ if request.source_format == "obj" else MAX_GLB) if request.source else None
        base = decode_part(fields,"base_texture",MAX_REFERENCE) if request.base_texture else None
        filename,before,report,hit = publish(
            views,request.method,request.preset,request.material,source,request.source_format,base,
            directory,job_id,checkpoint,
        )
    except (LowConfidence, UnsupportedForeground) as exc:
        raise HTTPException(422,str(exc),headers={"X-PolyGen-Fit":"low-confidence"}) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    url = f"/artifacts/glb/{filename}"
    return {"filename":filename,"preview_url":url,"download_url":f"{url}?download=true",
            "before_url":f"/artifacts/glb/{before}","provider":"Offline hybrid",
            "is_demo":False,"cache_hit":hit,"quality":report}
