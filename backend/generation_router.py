"""Offline-first routing and content-based coalescing."""

from base64 import b64encode
from dataclasses import asdict
from functools import cache
from hashlib import sha256
import json

from fastapi import HTTPException

from backend import image_provider, prompt_synthesis
from backend.hybrid_provider import MAX_REFERENCE, run_hybrid
from backend.remote_triposr import configuration, decode_part
from backend.schemas import CompositionRequest, HybridImageRequest, NativeGenerationRequest
from native_engine import hybrid_cache
from native_engine.composition_cache import CACHE_VERSION
from native_engine.engine import ENGINE_VERSION, catalog
from native_engine.prompt import UnsupportedPrompt, parse_prompt

VERSION = 2


@cache
def catalog_digest():
    return sha256(json.dumps(catalog(),sort_keys=True,separators=(",",":")).encode()).hexdigest()


def request_parts(request):
    entries = [(kind, payload) for kind,payload in
               (("native",request.native),("text",request.text),("image",request.image)) if payload is not None]
    if len(entries) != 1:
        raise HTTPException(422,"Select exactly one generation input.")
    kind,payload = entries[0]
    if request.remote_consent and kind != "image":
        raise HTTPException(422,"Remote fallback is only available for image reconstruction.")
    if kind == "image":
        if bool(payload.source) != bool(payload.source_format):
            raise HTTPException(422,"Supply both a source mesh and its format.")
        if payload.base_texture and payload.source_format != "obj":
            raise HTTPException(422,"A separate atlas requires an OBJ source.")
        if request.remote_consent and (payload.source or payload.back or payload.side or not payload.front):
            raise HTTPException(422,"Remote fallback only accepts a single front image without a source mesh.")
    return kind,payload


def request_key(kind, payload, consent, triangle_limit, vertex_limit):
    # Config limits and versions participate so prior success cannot bypass a
    # tightened policy or silently return output from an older engine.
    body = payload.model_dump()
    if kind == "text":
        try:
            body = asdict(parse_prompt(payload.prompt,payload.seed,payload.target_triangles))
        except UnsupportedPrompt:
            body = [body, prompt_synthesis.VERSION, prompt_synthesis.configuration()]
    content = json.dumps([VERSION,ENGINE_VERSION,CACHE_VERSION,hybrid_cache.VERSION,
                          catalog_digest(),triangle_limit,vertex_limit,kind,consent,body],
                         sort_keys=True,separators=(",",":"))
    return sha256(content.encode()).hexdigest()


def text_plan(request):
    try:
        return parse_prompt(request.prompt, request.seed, request.target_triangles), False
    except UnsupportedPrompt as exc:
        config = prompt_synthesis.configuration()
        if config is None:
            raise HTTPException(422, str(exc)) from exc
    return prompt_synthesis.synthesize(request, config), True


def run(claim, store, directory, native, composition, result_for):
    kind = claim.payload.kind
    if kind == "routed-native":
        spec = NativeGenerationRequest.model_validate_json(claim.payload.prompt)
        outcome = native(spec,claim.id).model_dump(mode="json")
        return {**outcome,"engine":"native","route_confidence":1.0,"decision":"Exact catalog preset"}
    if kind == "routed-text":
        request = CompositionRequest.model_validate_json(claim.payload.prompt)
        plan, synthesized = text_plan(request)
        # Single catalog subjects with exact geometry parameters use the native
        # path. Relations, seed-sensitive layout or yaw use the composer.
        subject = plan.objects[0]
        if (len(plan.objects) == 1 and subject.asset_id in catalog()
                and subject.scale == 1 and subject.yaw == 0 and subject.material is not None):
            spec = NativeGenerationRequest(asset_id=subject.asset_id,shape=subject.shape,
                color=subject.color,material=subject.material,width=subject.width,height=subject.height,
                depth=subject.depth,target_triangles=request.target_triangles)
            store.set_route_engine(claim.id,"native")
            outcome = native(spec,claim.id).model_dump(mode="json")
            return {**outcome,"engine":"native","route_confidence":None if synthesized else 1.0,
                    "decision":"Groq planned a native preset" if synthesized else "Exact single-preset intent"}
        outcome = composition(plan,claim.id).model_dump(mode="json")
        return {**outcome,"engine":"composition","route_confidence":None if synthesized else 1.0,
                "decision":"Groq planned a native composition" if synthesized else "Supported native intent"}
    active = lambda: store.owns(claim)
    try:
        outcome = run_hybrid(claim.payload.obj,directory,claim.id,active)
        return {**outcome,"engine":"hybrid","route_confidence":outcome["quality"].get("confidence"),
                "decision":"Offline silhouette fit passed"}
    except HTTPException as error:
        if (claim.payload.provider != "consented" or error.status_code != 422
                or (error.headers or {}).get("X-PolyGen-Fit") != "low-confidence"):
            raise
        if configuration() is None:
            raise HTTPException(503,"Offline fit rejected the image. The consented remote fallback is unavailable.") from error
    spec = HybridImageRequest.model_validate_json(claim.payload.obj)
    raw = decode_part(spec.model_dump(),"front",MAX_REFERENCE)
    store.set_route_engine(claim.id,"remote-triposr")
    # The worker contract receives a single normalized PNG.
    image = json.dumps([b64encode(raw).decode("ascii")]).encode("ascii")
    filename = image_provider.reconstruct_remote(image,directory,claim.id,active)
    outcome = result_for(filename,"Remote TripoSR").model_dump(mode="json")
    return {**outcome,"engine":"remote-triposr","route_confidence":None,
            "decision":"Offline fit rejected the image; user allowed remote fallback"}
