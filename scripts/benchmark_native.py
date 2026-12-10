"""Measure all default presets with local generation, validation and PBR GLB export."""

import json
from pathlib import Path
import os
from statistics import median, quantiles
from tempfile import TemporaryDirectory
from time import perf_counter

from export_engine.glb import export_prepared_glb
from native_engine.engine import GenerationSpec, NativeProvider, catalog, prepare_material_mesh
from scripts.benchmark_load import peak_rss


def summary(values):
    return {"min": min(values), "median": median(values), "p95": quantiles(values, n=100)[94], "max": max(values)}


def main():
    provider = NativeProvider()
    geometry_ms, total_ms, triangles, sizes = [], [], [], []
    components = 0
    with TemporaryDirectory(prefix="polygen-native-benchmark-") as directory:
        for identifier in catalog():
            start = perf_counter()
            asset = provider.generate(GenerationSpec(identifier))
            geometry_ms.append((perf_counter() - start) * 1000)
            mesh, maps = prepare_material_mesh(asset, "wood")
            result = export_prepared_glb(mesh, maps, Path(directory))
            total_ms.append((perf_counter() - start) * 1000)
            triangles.append(len(mesh.faces))
            sizes.append(result.glb_path.stat().st_size)
            components += len(asset.parts)
    qem = provider.generate(GenerationSpec("native-rocks-1", target_triangles=240))
    print(json.dumps({
        "presets_validated_and_exported": len(total_ms),
        "solid_components_validated": components,
        "geometry_ms": summary(geometry_ms),
        "end_to_end_ms": summary(total_ms),
        "triangles": summary(triangles),
        "glb_bytes": summary(sizes),
        "process_peak_rss_mib": peak_rss(os.getpid()),
        "qem": {"before": qem.source_triangles, "after": sum(len(part.faces) for part in qem.parts),
                "max_sampled_deviation_percent": qem.deviation_fraction * 100},
    }, indent=2))


if __name__ == "__main__":
    main()
