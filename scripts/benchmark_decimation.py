"""Benchmark one QEM run in a fresh process with native peak resident memory."""

from argparse import ArgumentParser
from dataclasses import asdict
import json
import platform
import sys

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


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--sections", type=int, default=500)
    parser.add_argument("--target", type=int, default=10_000)
    args = parser.parse_args()
    if not 3 <= args.sections <= 500 or not 1 <= args.target < 2 * args.sections**2:
        parser.error("Sections must be in [3, 500] and target below the input face count.")
    mesh = trimesh.creation.torus(
        major_radius=2, minor_radius=0.5, major_sections=args.sections, minor_sections=args.sections
    )
    result = decimate_mesh(mesh, args.target)
    print(json.dumps({
        **asdict(result.metrics),
        "target_triangles": args.target,
        "peak_process_rss_mib": peak_rss_bytes() / 1024**2,
        "platform": platform.platform(),
        "python": platform.python_version(),
    }, indent=2))


if __name__ == "__main__":
    main()
