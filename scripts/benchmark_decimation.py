"""Benchmark one QEM run in a fresh process with native peak resident memory."""

from argparse import ArgumentParser
from dataclasses import asdict
import json
from pathlib import Path
import platform
import sys

import numpy as np
import trimesh

from mesh_processing import decimate_mesh


def peak_rss_bytes() -> int:
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        handle = ctypes.windll.kernel32.GetCurrentProcess
        handle.restype = wintypes.HANDLE
        get_memory = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
        get_memory.argtypes = [
            wintypes.HANDLE, ctypes.POINTER(ProcessMemoryCounters), wintypes.DWORD
        ]
        get_memory.restype = wintypes.BOOL
        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        if not get_memory(handle(), ctypes.byref(counters), counters.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return counters.PeakWorkingSetSize

    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def topology(mesh: trimesh.Trimesh) -> dict[str, int | bool]:
    edges = mesh.edges_unique
    incidence = np.bincount(mesh.edges_unique_inverse, minlength=len(edges))
    parents = list(range(len(mesh.vertices)))

    def root(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for start, end in edges.tolist():
        parents[root(start)] = root(end)
    return {
        "referenced_vertex_components": len({root(index) for index in np.unique(edges).tolist()}),
        "euler_number": int(mesh.euler_number),
        "watertight": bool(mesh.is_watertight),
        "winding_consistent": bool(mesh.is_winding_consistent),
        "boundary_edges": int(np.count_nonzero(incidence == 1)),
        "nonmanifold_edges": int(np.count_nonzero(incidence > 2)),
    }


def geometry_report(source: trimesh.Trimesh, output: trimesh.Trimesh) -> dict:
    bounds_delta = output.bounds - source.bounds
    corner_shift = float(np.linalg.norm(np.max(np.abs(bounds_delta), axis=0)))
    diagonal = float(np.linalg.norm(source.extents))
    return {
        "surface_area_input": float(source.area),
        "surface_area_output": float(output.area),
        "surface_area_change_percent": float(100 * (output.area - source.area) / source.area),
        "bounds_min_delta_xyz": bounds_delta[0].tolist(),
        "bounds_max_delta_xyz": bounds_delta[1].tolist(),
        "max_bounds_corner_shift": corner_shift,
        "max_bounds_corner_shift_percent_of_diagonal": 100 * corner_shift / diagonal,
        "input_topology": topology(source),
        "output_topology": topology(output),
    }


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--sections", type=int, default=500)
    parser.add_argument("--target", type=int, default=10_000)
    parser.add_argument("--mesh", type=Path, help="Use a local geometry-only mesh instead of the torus.")
    args = parser.parse_args()
    if args.mesh is None:
        if not 3 <= args.sections <= 500:
            parser.error("Sections must be in [3, 500].")
        mesh = trimesh.creation.torus(
            major_radius=2, minor_radius=0.5, major_sections=args.sections, minor_sections=args.sections
        )
    else:
        mesh = trimesh.load_mesh(args.mesh, process=False)
    if not 1 <= args.target < len(mesh.faces):
        parser.error("Target must be positive and below the input face count.")
    result = decimate_mesh(mesh, args.target)
    decimation_peak = peak_rss_bytes()
    print(json.dumps({
        **asdict(result.metrics),
        "fixture": args.mesh.name if args.mesh else "torus",
        "target_triangles": args.target,
        "triangle_reduction_percent": 100 * result.metrics.reduction_fraction,
        "peak_process_rss_mib": decimation_peak / 1024**2,
        **geometry_report(mesh, result.mesh),
        "platform": platform.platform(),
        "python": platform.python_version(),
    }, indent=2))


if __name__ == "__main__":
    main()
