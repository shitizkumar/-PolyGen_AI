"""Constrained native geometry fitting and visible-only image refinement."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import trimesh
from trimesh.transformations import euler_matrix

from mesh_processing import load_uv_mesh
from mesh_processing.uv import generate_triangle_uvs
from native_engine.engine import GenerationSpec, NativeProvider, catalog
from native_engine.hybrid_glb import SourceGlb, MAX_FACES, MAX_VERTICES
from native_engine.hybrid_image import extract, decode, encode
from native_engine.hybrid_projection import Camera, bake, evaluate
from texture_engine import MaterialEngine

ATLAS = 256
FIT_IOU = .79
AUTO_TEMPLATES = ("chair", "native-pot-2", "native-beacon-1", "native-tree-4")


class LowConfidence(ValueError):
    """Valid reference data outside the engine's fitting envelope."""


def _hull(mask):
    yy,xx = np.nonzero(mask)
    points = sorted(set(zip(xx.tolist(),(-yy).tolist())))
    def chain(vertices):
        result = []
        for p in vertices:
            while len(result) >= 2:
                a,b = result[-2:]
                if (b[0]-a[0])*(p[1]-a[1]) > (b[1]-a[1])*(p[0]-a[0]):
                    break
                result.pop()
            result.append(p)
        return result[:-1]
    return np.asarray(chain(points)+chain(reversed(points)),dtype=float)


def _depth(refs, guessed):
    return refs["side"].aspect if "side" in refs else guessed


def _extrusion(refs):
    front = refs["front"]
    points = _hull(front.mask)
    if len(points) < 3:
        raise ValueError("Extrusion requires a closed convex contour.")
    prior = np.roll(points, 1, axis=0)
    area = abs((points[:,0]*prior[:,1]-points[:,1]*prior[:,0]).sum())*.5
    if front.mask.sum() / max(area,1) < .93:
        raise ValueError("Extrusion would fill important concavities or holes.")
    points = points / np.ptp(points[:,1])
    points -= points.mean(axis=0)
    depth = _depth(refs, max(.16, .33*front.aspect))
    triangles = np.array([(0,i,i+1) for i in range(1,len(points)-1)])
    return trimesh.creation.extrude_triangulation(points,triangles,height=depth)


def _lathe(refs):
    mask = refs["front"].mask
    mirror = mask[:, ::-1]
    if np.count_nonzero(mask & mirror) / np.count_nonzero(mask | mirror) < .89:
        raise ValueError("Rotational fitting requires a bilaterally symmetric silhouette.")
    yy = np.flatnonzero(mask.any(axis=1))
    samples = np.unique(np.linspace(yy[0],yy[-1],19).round().astype(int))
    center = np.mean(np.flatnonzero(mask.any(axis=0))[[0,-1]])
    edges = np.array([np.flatnonzero(mask[row])[[0,-1]] for row in samples])
    widths = edges[:,1]-edges[:,0]+1
    if (abs(edges.mean(axis=1)-center).mean() > .055 * max(widths)
            or any(mask[y,l:r+1].mean() < .95 for y,(l,r) in zip(samples,edges,strict=True))):
        raise ValueError("Rotational fitting requires a solid, symmetric profile.")
    heights = (yy[-1]-samples)/(yy[-1]-yy[0])
    radii = widths / max(widths) * refs["front"].aspect/2
    curve = [(0,0), *zip(radii[::-1],heights[::-1],strict=True), (0,1)]
    mesh = trimesh.creation.revolve(curve,sections=24)
    mesh.apply_transform(euler_matrix(-np.pi/2,0,0))
    mesh.apply_scale((1,1,_depth(refs,refs["front"].aspect)/refs["front"].aspect))
    return mesh


def _preset(identifier, refs, yaw=0):
    if identifier not in catalog():
        raise ValueError("Unknown native preset.")
    spec = GenerationSpec(identifier,width=refs["front"].aspect,height=1,
                          depth=refs["side"].aspect if "side" in refs else None)
    generated = NativeProvider().generate(spec)
    mesh = trimesh.util.concatenate(generated.parts)
    if yaw:
        mesh.apply_transform(euler_matrix(0,np.deg2rad(yaw),0))
        depth = _depth(refs,mesh.extents[2])
        mesh.apply_scale((refs["front"].aspect/mesh.extents[0],1,depth/mesh.extents[2]))
    return mesh


def cameras_for(mesh, references, checkpoint):
    return {key:Camera(mesh,key,ref,checkpoint) for key,ref in references.items()}


def fit(refs, method, preset, checkpoint):
    if method == "preset" and not preset:
        raise ValueError("Choose a native preset for preset fitting.")
    if preset and method not in ("auto","preset"):
        raise ValueError("A preset is only used in automatic or preset fitting.")
    if preset:
        candidates = [("preset",preset)]
    elif method == "auto":
        candidates = [("preset",key) for key in AUTO_TEMPLATES] + [("rotational",None),("extrusion",None)]
    else:
        candidates = [(method,None)]
    options = []
    reason = "No supported geometry matches these silhouettes confidently."
    for kind,identifier in candidates:
        checkpoint()
        try:
            if kind == "preset":
                mesh = _preset(identifier,refs)
            elif kind == "rotational":
                mesh = _lathe(refs)
            else:
                mesh = _extrusion(refs)
            if len(mesh.faces) > MAX_FACES or not mesh.is_volume:
                raise ValueError("Fitted geometry exceeds the solid mesh budget.")
            cameras = cameras_for(mesh,refs,checkpoint)
        except ValueError as exc:
            if len(candidates) == 1:
                reason = str(exc)
            continue
        quality = min(min(cam.iou, cam.aspect_agreement) for cam in cameras.values())
        # For close preset candidates, try two bounded changes in viewing
        # direction. Admission still uses the same silhouette threshold.
        threshold = FIT_IOU if preset else .90
        if kind == "preset" and .67 <= quality < threshold:
            for yaw in (-25,25):
                candidate = _preset(identifier,refs,yaw)
                candidate_cameras = cameras_for(candidate,refs,checkpoint)
                candidate_quality = min(min(cam.iou,cam.aspect_agreement) for cam in candidate_cameras.values())
                if candidate_quality > quality:
                    quality,mesh,cameras = candidate_quality,candidate,candidate_cameras
        if kind == "preset" and not preset and quality < .90:
            continue
        # Prefer the extrusion hypothesis for near-constant-width silhouettes.
        if not preset and kind == "rotational" and len(refs) == 1:
            rows = refs["front"].mask.sum(axis=1)
            if np.std(rows[rows>0]) / max(rows) < .05:
                quality -= .05
        options.append((quality,kind,identifier,mesh,cameras))
    if not options:
        raise LowConfidence(reason)
    quality,kind,identifier,mesh,cameras = max(options,key=lambda item:item[0])
    if quality < FIT_IOU:
        raise LowConfidence(f"Low-confidence fit ({quality:.0%}). Use clean, aligned views or refine an existing mesh.")
    mapped = generate_triangle_uvs(mesh)
    return mapped,cameras,kind,identifier


def source_mesh(path, base, checkpoint):
    source = None
    original = None
    if path.suffix == ".obj":
        mesh = load_uv_mesh(path,max_vertices=MAX_VERTICES,max_triangles=MAX_FACES,require_uv=base is not None)
        original = decode(base,checkpoint) if base is not None else None
    else:
        if base is not None:
            raise ValueError("A GLB already supplies its base color atlas.")
        try:
            source = SourceGlb(path.read_bytes(),checkpoint)
        except (KeyError,TypeError,ValueError,IndexError,OverflowError,RecursionError) as exc:
            raise ValueError(f"Unsupported GLB for texture refinement: {exc}") from exc
        mesh,original = source.mesh,source.original
    if (len(mesh.vertices) > MAX_VERTICES or not np.isfinite(mesh.vertices).all()
            or np.max(np.abs(mesh.vertices)) > 1e6 or np.count_nonzero(mesh.extents > 1e-6) != 3):
        raise ValueError("Refinement needs bounded, nonplanar geometry.")
    return mesh,original,source


def _pad(output, touched):
    for _ in range(2):
        empty = touched == 0
        for axis in (0,1):
            for direction in (-1,1):
                valid = empty & (np.roll(touched,direction,axis)>0)
                border = 0 if direction>0 else -1
                if axis == 0:
                    valid[border,:] = False
                else:
                    valid[:,border] = False
                output[valid] = np.roll(output,direction,axis=axis)[valid]
                empty[valid] = False
        touched[~empty] = 1


def run(views, method, preset, material, source_path=None, base_texture=None, checkpoint=lambda: None):
    refs = {key:extract(data,checkpoint) for key,data in views.items()}
    source = None
    original = None
    if source_path:
        mesh,original,source = source_mesh(source_path,base_texture,checkpoint)
        cameras = cameras_for(mesh,refs,checkpoint)
        method,preset = "refinement",None
        if min(min(cam.iou,cam.aspect_agreement) for cam in cameras.values()) < FIT_IOU:
            raise ValueError("Low-confidence alignment. Reference silhouettes differ from the supplied mesh.")
    else:
        mesh,cameras,method,preset = fit(refs,method,preset,checkpoint)
    maps = None
    if source is None:
        width,height = (ATLAS,ATLAS) if original is None else original.shape[1::-1]
        maps = MaterialEngine().generate(material,width=width,height=height)
    if original is None:
        primary = next(iter(refs.values()))
        color = np.median(primary.rgb[primary.mask],axis=0).astype(np.uint8)
        original = np.broadcast_to(color,(ATLAS,ATLAS,3)).copy()
    refreshed, painted, touched = bake(mesh,cameras,refs,original,checkpoint)
    if painted.sum() < 8 or painted.sum()/max(1,np.count_nonzero(touched)) < .015:
        raise ValueError("Not enough visible and unshared UV area to refine safely.")
    if source_path is None:
        _pad(refreshed,touched.copy())
    before = evaluate(mesh,cameras,refs,original)
    after = evaluate(mesh,cameras,refs,refreshed)
    checkpoint()
    report = {"method":method, "preset":preset, "before":before,"after":after,
              "confidence":min(min(cam.iou,cam.aspect_agreement) for cam in cameras.values()),
              "painted_uv_fraction":round(float(painted.sum()/max(1,np.count_nonzero(touched))),5)}
    if source is not None:
        refined = source.refined(encode(refreshed))
        # Verify the rewritten GLB without introducing a new loader dependency.
        verified = SourceGlb(refined,checkpoint)
        if (not np.array_equal(verified.mesh.faces,mesh.faces)
                or not np.array_equal(verified.mesh.vertices,mesh.vertices)
                or not np.array_equal(verified.mesh.visual.uv,mesh.visual.uv)
                or not np.array_equal(verified.original,refreshed)):
            raise ValueError("Refined GLB round-trip validation failed.")
        return mesh,source_path.read_bytes(),refined,report
    return (
        mesh,
        replace(maps,base_color=encode(original),base_color_source="supplied" if base_texture else "procedural"),
        replace(maps,base_color=encode(refreshed),base_color_source="reference-projection"),
        report,
    )
