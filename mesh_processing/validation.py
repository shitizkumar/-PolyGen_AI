from pathlib import Path

import numpy as np
import trimesh


def validate_mesh_file(mesh_path: Path) -> dict[str, int]:
    """Validate that an exported file contains usable mesh geometry."""
    mesh_path = Path(mesh_path)

    if not mesh_path.is_file() or mesh_path.stat().st_size == 0:
        raise ValueError("Mesh file is missing or empty.")

    try:
        mesh = trimesh.load(mesh_path, force="mesh", process=False)
    except Exception as exc:
        raise ValueError("Unable to load the exported mesh.") from exc

    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise ValueError("Mesh must contain vertices and faces.")

    if not np.isfinite(mesh.vertices).all():
        raise ValueError("Mesh contains invalid vertex coordinates.")

    if not np.isfinite(mesh.bounds).all():
        raise ValueError("Mesh contains invalid bounds.")

    if (mesh.extents <= 0).any():
        raise ValueError("Mesh must have non-zero dimensions on all axes.")

    return {
        "vertex_count": len(mesh.vertices),
        "face_count": len(mesh.faces),
    }
