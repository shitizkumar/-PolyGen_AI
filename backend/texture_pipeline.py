"""Convert uploaded OBJ text to a published GLB using a selected provider."""

from pathlib import Path
from tempfile import TemporaryDirectory

from backend.settings import settings
from export_engine.glb import export_prepared_glb, job_glb_path
from mesh_processing import load_uv_mesh
from texture_engine import TextureEngine
from texture_engine.providers import TextureProvider


def generate_textured_asset(
    obj: bytes, prompt: str, provider: TextureProvider, output_dir: Path, job_id: str | None = None
) -> str:
    if job_id is not None:
        published = job_glb_path(output_dir, job_id)
        if not published.is_symlink() and published.is_file():
            return published.name
    with TemporaryDirectory(prefix="polygen-") as directory:
        workspace = Path(directory)
        mesh = workspace / "mesh.obj"
        mesh.write_bytes(obj)
        # Validate with the exporter-compatible parser before calling the provider.
        prepared = None

        def validate(path: Path) -> None:
            nonlocal prepared
            prepared = load_uv_mesh(
                path, max_vertices=settings.max_vertices, max_triangles=settings.max_triangles
            )

        engine = TextureEngine(provider, workspace, mesh_validator=validate)
        texture = engine.generate(prompt, mesh)
        assert prepared is not None
        asset = export_prepared_glb(prepared, texture.texture_path, output_dir, job_id=job_id)
    return asset.glb_path.name
