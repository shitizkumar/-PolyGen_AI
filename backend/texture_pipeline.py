"""Convert uploaded OBJ text to a published GLB using a selected provider."""

from pathlib import Path
from tempfile import TemporaryDirectory

from export_engine.glb import export_textured_glb
from mesh_processing import load_uv_mesh
from texture_engine import TextureEngine
from texture_engine.providers import TextureProvider


def generate_textured_asset(
    obj: bytes, prompt: str, provider: TextureProvider, output_dir: Path
) -> str:
    with TemporaryDirectory(prefix="polygen-") as directory:
        workspace = Path(directory)
        mesh = workspace / "mesh.obj"
        mesh.write_bytes(obj)
        # Validate with the exporter-compatible parser before calling the provider.
        engine = TextureEngine(provider, workspace, mesh_validator=load_uv_mesh)
        texture = engine.generate(prompt, mesh)
        asset = export_textured_glb(mesh, texture.texture_path, output_dir)
    return asset.glb_path.name
