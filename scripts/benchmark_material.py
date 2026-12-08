"""Measure offline PBR generation and validated GLB export in a fresh process."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from export_engine.glb import export_prepared_glb
from mesh_processing import load_uv_mesh
from scripts.benchmark_decimation import peak_rss_bytes
from texture_engine import MaterialEngine


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=512)
    args = parser.parse_args()

    with TemporaryDirectory() as directory:
        root = Path(directory)
        obj = root / "quad.obj"
        obj.write_text("v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3\nf 1 3 4\n",
                       encoding="ascii")
        mesh = load_uv_mesh(obj)
        start = perf_counter()
        maps = MaterialEngine().generate("weathered copper", width=args.size, height=args.size)
        generated = perf_counter()
        asset = export_prepared_glb(mesh, maps, root)
        exported = perf_counter()
        print(json.dumps({
            "dimensions": [maps.width, maps.height],
            "generation_ms": (generated - start) * 1000,
            "validation_and_glb_export_ms": (exported - generated) * 1000,
            "peak_process_rss_mib": peak_rss_bytes() / 1024**2,
            "png_bytes": {
                name: len(getattr(maps, name))
                for name in ("base_color", "roughness", "metalness", "normal", "metallic_roughness")
            },
            "glb_bytes": asset.glb_path.stat().st_size,
        }, indent=2))


if __name__ == "__main__":
    main()
