"""Deterministic geometry provider for the shared native catalog."""

from dataclasses import dataclass
from functools import cache
from hashlib import sha256
import json
from math import pi
from pathlib import Path
import re
from typing import Protocol

import numpy as np
import trimesh
from trimesh.transformations import euler_matrix

from mesh_processing.decimation import decimate_mesh
from mesh_processing.uv import generate_triangle_uvs
from texture_engine import MaterialEngine
from texture_engine.material import MaterialMaps

CATALOG_ROOT = Path(__file__).resolve().parents[1] / "frontend" / "src" / "assets"
ENGINE_VERSION = 1
MATERIALS = ("wood", "stone", "ceramic", "metal", "plastic")
SHAPES = ("original", "tapered", "flared")
_PROFILE_PROMPTS = dict(wood="natural wood", stone="rough stone", ceramic="glazed ceramic",
                        metal="brushed metal", plastic="matte plastic")


@cache
def catalog():
    assets = {}
    for filename in ("legacyCatalog.json", "nativeCatalog.json"):
        rows = json.loads((CATALOG_ROOT / filename).read_text(encoding="utf-8"))
        for asset in rows:
            if asset["id"] in assets:
                raise ValueError("Duplicate native catalog identifier.")
            assets[asset["id"]] = asset
    return assets


@dataclass(frozen=True)
class GenerationSpec:
    asset_id: str
    width: float | None = None
    height: float | None = None
    depth: float | None = None
    shape: str = "original"
    color: str | None = None
    material: str = "wood"
    target_triangles: int | None = None


@dataclass(frozen=True)
class GenerationBudget:
    max_triangles: int = 12_000
    max_vertices: int = 36_000
    max_parts: int = 32


@dataclass(frozen=True)
class GeneratedGeometry:
    parts: tuple[trimesh.Trimesh, ...]
    colors: tuple[str, ...]
    extents: tuple[float, float, float]
    source_triangles: int
    deviation_fraction: float


class GeometryProvider(Protocol):
    def generate(self, spec: GenerationSpec, budget: GenerationBudget) -> GeneratedGeometry: ...


def cache_key(spec: GenerationSpec) -> str:
    content = json.dumps([ENGINE_VERSION, spec.__dict__, catalog()[spec.asset_id]], sort_keys=True)
    return sha256(content.encode("utf-8")).hexdigest()


def _revolve(top, bottom, height, sides):
    points = [(0, -height / 2)]
    if bottom > 0:
        points.append((bottom, -height / 2))
    if top > 0:
        points.append((top, height / 2))
    points.append((0, height / 2))
    mesh = trimesh.creation.revolve(points, sections=sides)
    mesh.apply_transform(euler_matrix(-pi / 2, 0, 0))
    return mesh


def _primitive(shape, args):
    if shape == "box":
        return trimesh.creation.box(extents=args)
    if shape == "sphere":
        return trimesh.creation.icosphere(subdivisions=2, radius=args[0])
    if shape == "torus":
        return trimesh.creation.torus(major_radius=args[0], minor_radius=args[1],
                                      major_sections=args[3], minor_sections=args[2])
    if shape == "cylinder":
        return _revolve(*args)
    if shape == "cone":
        return _revolve(0, *args)
    if shape == "sail":
        mesh = _revolve(0, 1, 1.55, 3)
        mesh.apply_scale((.65, 1, .04))
        mesh.apply_transform(euler_matrix(0, 0, -.28))
        mesh.apply_translation((.27, .69, 0))
        return mesh
    if shape == "vessel":
        top, bottom, height, wall, sides = args
        profile = [(0, 0), (bottom, 0), (top, height), (top-wall, height),
                   (bottom-wall, wall), (0, wall)]
        mesh = trimesh.creation.revolve(profile, sections=sides)
        mesh.apply_transform(euler_matrix(-pi / 2, 0, 0))
        return mesh
    raise ValueError("Unknown native primitive.")


def _validate_part(mesh):
    if (not np.isfinite(mesh.vertices).all() or not mesh.is_volume
            or (mesh.area_faces <= 0).any()
            or len(np.unique(np.sort(mesh.faces, axis=1), axis=0)) != len(mesh.faces)):
        raise ValueError("Native geometry contains an invalid solid component.")


def _bounds(parts):
    bounds = np.asarray([part.bounds for part in parts])
    return bounds[:, 0].min(axis=0), bounds[:, 1].max(axis=0)


def _optimize(parts, target):
    counts = np.asarray([len(mesh.faces) for mesh in parts])
    if target is None or counts.sum() <= target:
        return tuple(parts), 0.0
    # A box is already minimal for its shape. Allocate reductions to denser parts.
    floors = np.where(counts <= 12, counts, 4)
    if target < floors.sum():
        raise ValueError("QEM budget is too small for the number of named components.")
    capacities = counts - floors
    shares = (target - floors.sum()) * capacities / capacities.sum()
    limits = np.floor(shares).astype(int) + floors
    remainder = target - limits.sum()
    limits[np.argsort(-(shares % 1), kind="stable")[:remainder]] += 1
    results = [decimate_mesh(part, int(limit)) for part, limit in zip(parts, limits, strict=True)]
    return tuple(result.mesh for result in results), max(result.metrics.sampled_max_deviation_fraction for result in results)


class NativeProvider:
    def generate(self, spec: GenerationSpec, budget: GenerationBudget = GenerationBudget(),
                 *, asset=None) -> GeneratedGeometry:
        asset = catalog().get(spec.asset_id) if asset is None else asset
        if asset is None:
            raise ValueError("Unknown native asset.")
        if spec.shape not in SHAPES or spec.material not in MATERIALS:
            raise ValueError("Unsupported native shape or material.")
        if spec.color is not None and re.fullmatch(r"#[a-fA-F0-9]{6}", spec.color) is None:
            raise ValueError("Native color must be a six-digit RGB hex value.")
        if spec.target_triangles is not None and (type(spec.target_triangles) is not int
                                                or not 4 <= spec.target_triangles <= 12_000):
            raise ValueError("Native QEM budget must be an integer from 4 to 12,000.")
        if len(asset["parts"]) > budget.max_parts:
            raise ValueError("Native asset exceeds the part limit.")
        parts, colors = [], []
        for shape, args, position, color, *transforms in asset["parts"]:
            rotation = (transforms[0] or [0, 0, 0]) if transforms else [0, 0, 0]
            scale = transforms[1] if len(transforms) > 1 else None
            mesh = _primitive(shape, args)
            if scale is not None:
                mesh.apply_scale(scale)
            mesh.apply_transform(euler_matrix(*rotation, axes="rxyz"))
            mesh.apply_translation(position)
            parts.append(mesh)
            colors.append(spec.color or color)
        source = sum(len(mesh.faces) for mesh in parts)
        if source > budget.max_triangles or sum(len(mesh.vertices) for mesh in parts) > budget.max_vertices:
            raise ValueError("Native asset exceeds its source geometry budget.")

        low, high = _bounds(parts)
        if spec.shape != "original":
            strength = -.35 if spec.shape == "tapered" else .35
            center = (low + high) / 2
            for part in parts:
                vertices = part.vertices.copy()
                gain = 1 + strength * ((vertices[:, 1] - low[1]) / (high[1] - low[1]))
                vertices[:, [0, 2]] = center[[0, 2]] + (vertices[:, [0, 2]] - center[[0, 2]]) * gain[:, None]
                part.vertices = vertices
        low, high = _bounds(parts)
        extents = high - low
        desired = np.asarray([default if value is None else value for default, value in
                              zip(extents, (spec.width, spec.height, spec.depth), strict=True)])
        if not np.isfinite(desired).all() or not ((.05 <= desired) & (desired <= 50)).all():
            raise ValueError("Dimensions must be finite and between 0.05 and 50 metres.")
        origin = (low + high) / 2
        origin[1] = low[1]
        for part in parts:
            part.apply_translation(-origin)
            part.apply_scale(desired / extents)
            _validate_part(part)
        optimized, deviation = _optimize(parts, spec.target_triangles)
        for part in optimized:
            _validate_part(part)
        low, high = _bounds(optimized)
        return GeneratedGeometry(optimized, tuple(colors), tuple(high - low), source, deviation)


def prepare_material_mesh(result: GeneratedGeometry, material: str) -> tuple[trimesh.Trimesh, MaterialMaps]:
    return prepare_component_mesh(result.parts, tuple((color, material) for color in result.colors),
                                  prompt=_PROFILE_PROMPTS[material], uniform=True)


def prepare_component_mesh(parts, appearances, *, prompt="native composition", uniform=False):
    palette = tuple(dict.fromkeys(appearances))
    size = 256 if len(palette) <= 16 else 512
    materials = MaterialEngine().generate_palette(
        prompt, tuple(tuple(bytes.fromhex(color[1:])) for color, _ in palette), size=size,
        profiles=None if uniform else tuple(profile for _, profile in palette),
    )
    mapped, uvs = [], []
    for geometry, appearance in zip(parts, appearances, strict=True):
        part = generate_triangle_uvs(geometry)
        band = palette.index(appearance)
        low = (int(np.ceil(band * size / len(palette))) + 2) / size
        high = (int(np.ceil((band + 1) * size / len(palette))) - 2) / size
        uv = part.visual.uv.copy()
        uv[:, 0] = low + (high - low) * uv[:, 0]
        mapped.append(part)
        uvs.append(uv)
    combined = mapped[0] if len(mapped) == 1 else trimesh.util.concatenate(mapped)
    combined.visual = trimesh.visual.TextureVisuals(uv=np.vstack(uvs))
    return combined, materials
