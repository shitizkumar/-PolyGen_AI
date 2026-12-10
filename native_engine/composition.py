"""Deterministic attachment, transform and collision resolution for native parts."""

from dataclasses import dataclass
from math import radians

import numpy as np
from trimesh.transformations import euler_matrix

from native_engine.components import COMPONENTS
from native_engine.engine import (GenerationBudget, GenerationSpec, NativeProvider,
                                  _bounds, _optimize, _validate_part, catalog,
                                  prepare_component_mesh)
from native_engine.prompt import CompositionPlan, UnsupportedPrompt

_EPSILON = 1e-7
CLEARANCE = .08
GROUND_RELATIONS = {"beside": (0, 1), "left": (0, 1), "right": (0, -1),
                    "front": (2, -1), "behind": (2, 1)}
FLAT_SUPPORTS = {"table", "platform", "beam", "box", "shelf", "crate"}
FLAT_FAMILIES = ("native-desk-", "native-altar-", "native-bin-")


@dataclass
class PlacedObject:
    identifier: str
    parts: tuple
    appearances: tuple[tuple[str, str], ...]

    @property
    def bounds(self):
        return np.asarray(_bounds(self.parts))

    def translate(self, vector):
        for part in self.parts:
            part.apply_translation(vector)


@dataclass(frozen=True)
class Composition:
    objects: tuple[PlacedObject, ...]
    corrections: int
    source_triangles: int
    max_sampled_deviation_fraction: float

    def prepare(self):
        parts = tuple(part for item in self.objects for part in item.parts)
        appearances = tuple(style for item in self.objects for style in item.appearances)
        return prepare_component_mesh(parts, appearances)


def _default_material(asset):
    if asset["id"].startswith("native-rocks-"):
        return "stone"
    return {"Furniture": "wood", "Buildings": "stone", "Architecture": "stone",
            "Nature": "wood", "Containers": "ceramic", "Vehicles": "metal",
            "Game props": "wood"}.get(asset.get("category"), "wood")


def _build(subject, budget):
    primitive = COMPONENTS.get(subject.asset_id)
    asset = primitive if primitive is not None else catalog()[subject.asset_id]
    material = subject.material or asset.get("material") or _default_material(asset)
    spec = GenerationSpec(subject.asset_id, width=subject.width, height=subject.height,
                          depth=subject.depth, shape=subject.shape, color=subject.color, material=material)
    generated = NativeProvider().generate(spec, budget, asset=primitive)
    for part in generated.parts:
        part.apply_scale(subject.scale)
        part.apply_transform(euler_matrix(0, radians(subject.yaw), 0))
    return PlacedObject(subject.asset_id, generated.parts, tuple((color, material) for color in generated.colors))


def overlaps(first, second):
    """Conservative world AABB collision. Face contact is allowed."""
    return bool((np.minimum(first[1], second[1]) - np.maximum(first[0], second[0]) > _EPSILON).all())


def _place_on_axis(current, reference, axis, direction, gap):
    box, anchor = current.bounds, reference.bounds
    delta = anchor.mean(axis=0) - box.mean(axis=0)
    face, opposing = (1, 0) if direction > 0 else (0, 1)
    delta[axis] = anchor[face, axis] - box[opposing, axis] + direction * gap
    current.translate(delta)


def _attach_top(current, previous, relation):
    support, load = (previous, current) if relation == "supports" else (current, previous)
    if support.identifier not in FLAT_SUPPORTS and not support.identifier.startswith(FLAT_FAMILIES):
        raise UnsupportedPrompt("Stacking requires a flat support such as a table, desk, box or platform.")
    footprint = (support.bounds[1] - support.bounds[0])[[0, 2]]
    load_footprint = (load.bounds[1] - load.bounds[0])[[0, 2]]
    if (load_footprint > footprint + _EPSILON).any():
        raise UnsupportedPrompt("The upper object is larger than its support. Scale it down first.")
    _place_on_axis(current, previous, 1, 1 if relation == "supports" else -1, 0)


def _resolve(current, placed, relation, random):
    previous = placed[-1]
    if relation in GROUND_RELATIONS:
        axis, direction = GROUND_RELATIONS[relation]
        _place_on_axis(current, previous, axis, direction, CLEARANCE)
        level = min(item.bounds[0, 1] for item in placed)
        offset = np.zeros(3)
        offset[1] = level - current.bounds[0, 1]
        if relation == "beside":
            offset[2] = float(random.uniform(-.05, .05))
        current.translate(offset)
        corrected = False
        for _ in range(len(placed)):
            current_bounds = current.bounds
            collisions = [item.bounds for item in placed if overlaps(current_bounds, item.bounds)]
            if not collisions:
                return int(corrected)
            edge = (max(bounds[1, axis] for bounds in collisions) if direction > 0
                    else min(bounds[0, axis] for bounds in collisions))
            offset = np.zeros(3)
            offset[axis] = edge - current_bounds[0 if direction > 0 else 1, axis] + direction * CLEARANCE
            current.translate(offset)
            corrected = True
        if not any(overlaps(current.bounds, item.bounds) for item in placed):
            return int(corrected)
    else:
        if relation in ("on", "supports"):
            _attach_top(current, previous, relation)
        elif relation == "attached":
            _place_on_axis(current, previous, 2, -1, 0)
        elif relation in ("under", "above"):
            _place_on_axis(current, previous, 1, 1 if relation == "under" else -1, CLEARANCE)
        if not any(overlaps(current.bounds, item.bounds) for item in placed):
            return 0
    raise UnsupportedPrompt("These relations cause an overlap. Change the ordering, size or relation.")


def compose(plan: CompositionPlan, budget=GenerationBudget()):
    random = np.random.default_rng(plan.seed)
    placed = []
    parts = []
    corrections = 0
    for index, subject in enumerate(plan.objects):
        current = _build(subject, budget)
        parts.extend(current.parts)
        if (len(parts) > budget.max_parts or sum(len(p.faces) for p in parts) > budget.max_triangles
                or sum(len(p.vertices) for p in parts) > budget.max_vertices):
            raise UnsupportedPrompt("This composition exceeds its geometry budget. Use fewer or smaller presets.")
        if placed:
            corrections += _resolve(current, placed, plan.relations[index - 1], random)
        placed.append(current)
    low, high = _bounds(parts)
    if (high - low > 100).any():
        raise UnsupportedPrompt("The composition exceeds the 100-metre scene envelope.")
    center = (low + high) / 2
    center[1] = low[1]
    for item in placed:
        item.translate(-center)
    optimized, deviation = _optimize(parts, plan.target_triangles)
    cursor = 0
    for item in placed:
        count = len(item.parts)
        item.parts = optimized[cursor:cursor + count]
        cursor += count
        for part in item.parts:
            _validate_part(part)
    if any(overlaps(first.bounds, second.bounds) for i, first in enumerate(placed) for second in placed[i+1:]):
        raise UnsupportedPrompt("QEM changed the layout enough to create an overlap. Use a higher budget.")
    return Composition(tuple(placed), corrections, sum(len(part.faces) for part in parts), deviation)
