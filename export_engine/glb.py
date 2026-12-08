"""Export a UV-mapped OBJ and its material as a self-contained GLB."""

import json
import os
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
import trimesh
from trimesh.exchange.gltf import export_glb
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals

from polygen_core import ARTIFACTS_DIR
from mesh_processing import load_uv_mesh
from texture_engine.material import MaterialMaps
from texture_engine.validation import MAX_PNG_BYTES, validate_png

GLB_EXPORT_DIR = ARTIFACTS_DIR / "exports"
GLB_FILENAME = re.compile(r"asset_[0-9a-f]{32}\.glb")


@dataclass(frozen=True)
class TexturedGlb:
    glb_path: Path


def _validate_round_trip(
    path: Path, mesh: trimesh.Trimesh, images: dict[str, bytes], sources: dict[str, str] | None,
) -> None:
    try:
        scene = trimesh.load_scene(path, process=False, skip_materials=True)
    except Exception as exc:
        raise ValueError("Unable to reload the exported GLB.") from exc

    if len(scene.geometry) != 1:
        raise ValueError("GLB must contain one mesh.")
    loaded = next(iter(scene.geometry.values()))
    if not (
        isinstance(loaded, trimesh.Trimesh)
        and np.array_equal(loaded.faces, mesh.faces)
        and np.isfinite(loaded.vertices).all()
        and np.array_equal(loaded.vertices, mesh.vertices.astype(np.float32))
    ):
        raise ValueError("GLB geometry changed during export.")
    if np.any(loaded.area_faces <= 0):
        raise ValueError("GLB contains degenerate triangles after float32 conversion.")

    # trimesh requires Pillow to load image materials. Verify the serialized
    # UV accessor and the material's embedded PNG directly from the GLB.
    with path.open("rb") as stream:
        stream.seek(12)
        json_size, = struct.unpack("<I", stream.read(4))
        stream.read(4)  # JSON chunk type
        tree = json.loads(stream.read(json_size))
        stream.read(8)  # BIN chunk header
        binary_start = stream.tell()

        primitive = tree["meshes"][0]["primitives"][0]
        accessor = tree["accessors"][primitive["attributes"]["TEXCOORD_0"]]
        if (accessor["componentType"], accessor["type"], accessor["count"]) != (
            5126, "VEC2", len(mesh.vertices)
        ):
            raise ValueError("GLB has an invalid UV accessor.")
        view = tree["bufferViews"][accessor["bufferView"]]
        stream.seek(binary_start + view["byteOffset"] + accessor.get("byteOffset", 0))
        uv = np.frombuffer(stream.read(accessor["count"] * 8), dtype="<f4").reshape(-1, 2)
        expected_uv = mesh.visual.uv.copy()
        expected_uv[:, 1] = 1.0 - expected_uv[:, 1]
        if not np.array_equal(uv, expected_uv.astype(np.float32)):
            raise ValueError("GLB UVs changed during export.")

        material = tree["materials"][primitive["material"]]
        pbr = material["pbrMetallicRoughness"]
        if (
            material["alphaMode"] != mesh.visual.material.alphaMode
            or pbr["metallicFactor"] != float(sources is not None)
            or pbr["roughnessFactor"] != 1.0
            or material.get("extras", {}).get("polygenMapSources") != sources
        ):
            raise ValueError("GLB texture material changed during export.")
        for name, png in images.items():
            bindings = material if name == "normalTexture" else pbr
            texture = tree["textures"][bindings[name]["index"]]
            image = tree["images"][texture["source"]]
            view = tree["bufferViews"][image["bufferView"]]
            stream.seek(binary_start + view["byteOffset"])
            if (
                image["mimeType"] != "image/png"
                or bindings[name].get("texCoord", 0) != 0
                or view["byteLength"] != len(png)
                or stream.read(len(png)) != png
            ):
                raise ValueError("GLB embedded texture changed during export.")


def export_textured_glb(
    mesh_path: Path, texture_path: Path | MaterialMaps, output_dir: Path = GLB_EXPORT_DIR
) -> TexturedGlb:
    """Validate a textured GLB and publish it with a same-filesystem rename."""
    return export_prepared_glb(load_uv_mesh(mesh_path), texture_path, output_dir)


def job_glb_path(output_dir: Path, job_id: str) -> Path:
    filename = f"asset_{job_id}.glb"
    if not GLB_FILENAME.fullmatch(filename):
        raise ValueError("Invalid GLB job identifier.")
    return Path(output_dir) / filename


def export_prepared_glb(
    mesh: trimesh.Trimesh, texture_path: Path | MaterialMaps, output_dir: Path,
    *, job_id: str | None = None,
) -> TexturedGlb:
    """Export a prepared UV mesh with a diffuse PNG or a complete PBR material."""
    sources = None
    if isinstance(texture_path, MaterialMaps):
        texture_path.validate()
        png = texture_path.base_color
        images = {
            "baseColorTexture": png,
            "metallicRoughnessTexture": texture_path.metallic_roughness,
            "normalTexture": texture_path.normal,
        }
        sources = texture_path.sources
    else:
        with Path(texture_path).open("rb") as texture_file:
            png = texture_file.read(MAX_PNG_BYTES + 1)
        validate_png(png)
        images = {"baseColorTexture": png}
    # Accumulate corner-angle weights directly instead of the per-vertex
    # face scan used by Trimesh when its optional sparse backend is absent.
    normals = np.zeros_like(mesh.vertices)
    weighted = mesh.face_normals[:, None, :] * mesh.face_angles[:, :, None]
    np.add.at(normals, mesh.faces.ravel(), weighted.reshape(-1, 3))
    mesh.vertex_normals = trimesh.util.unitize(normals)
    mesh.visual = TextureVisuals(
        uv=mesh.visual.uv,
        material=PBRMaterial(
            name="diffuse" if sources is None else "PBR",
            metallicFactor=float(sources is not None),
            roughnessFactor=1.0,
            alphaMode="BLEND" if png[25] == 6 else "OPAQUE",
        ),
    )

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = job_glb_path(output_dir, job_id or uuid4().hex)
    with TemporaryDirectory(dir=output_dir) as staging:
        staged = Path(staging) / destination.name

        def embed(buffers, tree):
            material = tree["materials"][0]
            pbr = material.setdefault("pbrMetallicRoughness", {})
            if sources is not None:
                material.setdefault("extras", {})["polygenMapSources"] = sources
            tree["images"] = []
            tree["textures"] = []
            for index, (name, data) in enumerate(images.items()):
                tree["images"].append({"bufferView": len(buffers), "mimeType": "image/png"})
                tree["textures"].append({"source": index})
                bindings = material if name == "normalTexture" else pbr
                bindings[name] = {"index": index}
                buffers[name] = data + b"\0" * (-len(data) % 4)

        def trim_image_views(tree):
            for image, data in zip(tree["images"], images.values(), strict=True):
                tree["bufferViews"][image["bufferView"]]["byteLength"] = len(data)

        staged.write_bytes(export_glb(
            mesh.scene(),
            include_normals=True,
            buffer_postprocessor=embed,
            tree_postprocessor=trim_image_views,
        ))
        _validate_round_trip(staged, mesh, images, sources)
        if job_id is None:
            staged.replace(destination)
        else:
            try:
                os.link(staged, destination)
            except FileExistsError:
                if destination.is_symlink() or not destination.is_file():
                    raise
    return TexturedGlb(destination)
