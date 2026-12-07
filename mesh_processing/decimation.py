"""Bounded quadric-error simplification for geometry before UV mapping."""

from dataclasses import dataclass
from math import isfinite
from numbers import Integral
from threading import Lock
from time import perf_counter

import numpy as np
import trimesh

MAX_TRIANGLES = 500_000
MAX_VERTICES = 3 * MAX_TRIANGLES
SAMPLES_PER_SURFACE = 128

# The native backend uses shared state while loading and simplifying a mesh.
_backend_lock = Lock()


@dataclass(frozen=True)
class DecimationMetrics:
    input_triangles: int
    output_triangles: int
    reduction_fraction: float
    elapsed_ms: float
    sampled_rms_deviation: float
    sampled_max_deviation: float
    sampled_max_deviation_fraction: float
    input_to_output_rms_deviation: float = 0
    input_to_output_max_deviation: float = 0
    output_to_input_rms_deviation: float = 0
    output_to_input_max_deviation: float = 0


@dataclass(frozen=True)
class DecimationResult:
    mesh: trimesh.Trimesh
    metrics: DecimationMetrics


def _validate_triangles(vertices: np.ndarray, faces: np.ndarray) -> None:
    if (
        vertices.ndim != 2
        or vertices.shape[1] != 3
        or not 1 <= len(vertices) <= MAX_VERTICES
        or faces.ndim != 2
        or faces.shape[1] != 3
        or not 1 <= len(faces) <= MAX_TRIANGLES
        or faces.dtype.kind not in "iu"
        or faces.min() < 0
        or faces.max() >= len(vertices)
        or not np.isfinite(vertices).all()
    ):
        raise ValueError("Mesh geometry is invalid or exceeds the decimation limits.")

    # Scale each triangle's edges before crossing to handle very small triangles.
    with np.errstate(over="ignore", invalid="ignore"):
        edges = vertices[faces[:, 1:]] - vertices[faces[:, :1]]
        scale = np.max(np.abs(edges), axis=(1, 2))
        if not np.isfinite(scale).all() or np.any(scale == 0):
            raise ValueError("Mesh contains degenerate or invalid triangles.")
        edges /= scale[:, None, None]
        cross = np.cross(edges[:, 0], edges[:, 1])
    if np.any(~np.any(cross, axis=1)):
        raise ValueError("Mesh contains degenerate triangles.")


def _simplify(
    vertices: np.ndarray, faces: np.ndarray, target: int
) -> tuple[np.ndarray, np.ndarray]:
    try:
        from fast_simplification import simplify
    except ImportError as exc:
        raise RuntimeError("Mesh decimation requires fast-simplification.") from exc

    with _backend_lock:
        return simplify(
            points=vertices, triangles=faces, target_count=target, preserve_border=True
        )


def _sample_surface(triangles: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    edges = triangles[:, 1:] - triangles[:, :1]
    areas = np.linalg.norm(np.cross(edges[:, 0], edges[:, 1]), axis=1)
    picked = triangles[rng.choice(len(triangles), SAMPLES_PER_SURFACE, p=areas / areas.sum())]
    weights = rng.random((SAMPLES_PER_SURFACE, 2))
    outside = weights.sum(axis=1) > 1
    weights[outside] = 1 - weights[outside]
    return picked[:, 0] + np.einsum("ni,nij->nj", weights, picked[:, 1:] - picked[:, :1])


def _surface_distances(samples: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    # Group nearby normalized triangles so most boxes can be ruled out in batches.
    block_size = 64
    centers = triangles.mean(axis=1)
    columns = np.floor(centers[:, :2] * 32)
    order = np.lexsort((centers[:, 2], columns[:, 1], columns[:, 0]))
    centers = centers[order]
    lower = triangles.min(axis=1)[order]
    upper = triangles.max(axis=1)[order]
    starts = np.arange(0, len(triangles), block_size)
    block_lower = np.minimum.reduceat(lower, starts, axis=0)
    block_upper = np.maximum.reduceat(upper, starts, axis=0)
    block_offsets = np.arange(block_size)
    tolerance = np.finfo(float).eps
    distances = []
    for point in samples:
        offsets = np.maximum(np.maximum(block_lower - point, point - block_upper), 0)
        block_squared = np.einsum("ij,ij->i", offsets, offsets)
        nearest = starts[block_squared.argmin()]
        offsets = centers[nearest:nearest + block_size] - point
        radius_squared = np.einsum("ij,ij->i", offsets, offsets).min()
        # A triangle centroid is on the surface, so this radius safely
        # excludes every triangle whose bounding box lies farther away.
        eligible = starts[block_squared <= radius_squared + tolerance]
        indices = (eligible[:, None] + block_offsets).ravel()
        indices = indices[indices < len(triangles)]
        box_offsets = np.maximum(np.maximum(lower[indices] - point, point - upper[indices]), 0)
        box_squared = np.einsum("ij,ij->i", box_offsets, box_offsets)
        candidates = triangles[order[indices[box_squared <= radius_squared + tolerance]]]
        closest = trimesh.triangles.closest_point(
            candidates, np.broadcast_to(point, (len(candidates), 3))
        )
        distances.append(np.linalg.norm(closest - point, axis=1).min())
    return np.asarray(distances)


def decimate_mesh(
    mesh: trimesh.Trimesh,
    target_triangles: int,
    *,
    max_deviation_fraction: float = 0.01,
) -> DecimationResult:
    """Reduce a triangle mesh within a sampled error budget relative to its bounds.

    The target is an upper bound. If the mesh already fits, return it unchanged.
    Reductions require geometry without texture, material, or color visuals.
    Deviations are estimated bidirectionally from deterministic surface samples.
    """
    started = perf_counter()
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError("Expected a Trimesh triangle mesh.")
    if (
        isinstance(target_triangles, bool)
        or not isinstance(target_triangles, Integral)
        or not 1 <= target_triangles <= MAX_TRIANGLES
    ):
        raise ValueError(f"Target must be an integer from 1 to {MAX_TRIANGLES:,}.")
    if not isfinite(max_deviation_fraction) or max_deviation_fraction < 0:
        raise ValueError("Maximum deviation fraction must be finite and non-negative.")

    vertices, faces = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    _validate_triangles(vertices, faces)
    count = len(faces)
    if count <= target_triangles:
        return DecimationResult(
            mesh, DecimationMetrics(count, count, 0, (perf_counter() - started) * 1000, 0, 0, 0)
        )
    if isinstance(mesh.visual, trimesh.visual.TextureVisuals) or mesh.visual.defined:
        raise ValueError("Decimate geometry before assigning UVs, materials, or colors.")
    if mesh.vertex_attributes or mesh.face_attributes:
        raise ValueError("Decimation cannot remap custom vertex or face attributes.")

    # Recenter and scale so QEM thresholds are independent of the asset's units.
    # Remove unused vertices before normalizing and entering native code.
    used, compact_faces = np.unique(faces, return_inverse=True)
    referenced = vertices[used]
    origin = referenced.min(axis=0)
    with np.errstate(over="ignore", invalid="ignore"):
        extent = referenced.max(axis=0) - origin
        scale = float(extent.max())
        diagonal = scale * float(np.linalg.norm(extent / scale))
    if not isfinite(diagonal) or diagonal <= 0:
        raise ValueError("Mesh bounds exceed the supported numeric range.")
    normalized = (referenced - origin) / scale
    del referenced
    compact_faces = compact_faces.reshape(faces.shape)
    _validate_triangles(normalized, compact_faces)
    points, triangles = _simplify(normalized, compact_faces, int(target_triangles))
    _validate_triangles(points, triangles)
    if len(triangles) > target_triangles:
        raise ValueError("QEM could not reach the requested triangle budget.")

    output_triangles = np.sort(triangles, axis=1)
    if len(np.unique(output_triangles, axis=0)) != len(triangles):
        raise ValueError("QEM produced duplicate faces.")
    with np.errstate(over="ignore", invalid="ignore"):
        restored = points * scale + origin
    _validate_triangles(restored, triangles)
    result = trimesh.Trimesh(vertices=restored, faces=triangles, process=False)
    if mesh.is_winding_consistent and not result.is_winding_consistent:
        raise ValueError("QEM changed mesh winding consistency.")
    if mesh.is_watertight and (
        not result.is_watertight or mesh.euler_number != result.euler_number
    ):
        raise ValueError("QEM changed watertight mesh topology.")

    source_surface = normalized[compact_faces]
    output_surface = ((restored - origin) / scale)[triangles]
    rng = np.random.default_rng(0)
    input_to_output = _surface_distances(_sample_surface(source_surface, rng), output_surface)
    output_to_input = _surface_distances(_sample_surface(output_surface, rng), source_surface)
    distances = np.concatenate((input_to_output, output_to_input))
    maximum = float(distances.max()) * scale
    fraction = maximum / diagonal
    if not np.isfinite(distances).all() or not isfinite(fraction):
        raise ValueError("Unable to measure finite geometric deviation.")
    if fraction > max_deviation_fraction:
        raise ValueError(
            f"Sampled geometric deviation {fraction:.3%} exceeds "
            f"the budget of {max_deviation_fraction:.3%}."
        )
    return DecimationResult(result, DecimationMetrics(
        input_triangles=count,
        output_triangles=len(triangles),
        reduction_fraction=(count - len(triangles)) / count,
        elapsed_ms=(perf_counter() - started) * 1000,
        sampled_rms_deviation=float(np.sqrt(np.mean(distances**2))) * scale,
        sampled_max_deviation=maximum,
        sampled_max_deviation_fraction=fraction,
        input_to_output_rms_deviation=float(np.sqrt(np.mean(input_to_output**2))) * scale,
        input_to_output_max_deviation=float(input_to_output.max()) * scale,
        output_to_input_rms_deviation=float(np.sqrt(np.mean(output_to_input**2))) * scale,
        output_to_input_max_deviation=float(output_to_input.max()) * scale,
    ))
