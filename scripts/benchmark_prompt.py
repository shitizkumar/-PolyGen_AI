"""Score hand-labeled multilingual prompts and measure cold API readiness."""

import argparse
from io import BytesIO
import json
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, sleep
from zipfile import ZipFile

from native_engine.prompt import UnsupportedPrompt, parse_prompt

CASES = {
    "English": [
        ("make a red wooden bench", "a red wooden bench"),
        ("blue metal sphere beside a white box", "blue metal sphere beside a white box"),
        ("a red ceramic pot on a wooden table", "a red ceramic pot on a wooden table"),
        ("a table 2 m wide", "a table 2 m wide"),
        ("sculpt a flying dragon", None),
        ("make a spiral staircase with 27 steps", None),
    ],
    "Hindi": [
        ("एक लाल लकड़ी की बेंच बनाओ।", "a red wooden bench"),
        ("नीला धातु का गोला और सफेद डिब्बा", "blue metal sphere beside a white box"),
        ("लकड़ी की मेज़ पर लाल मिट्टी का गमला बनाओ।", "a red ceramic pot on a wooden table"),
        ("२ मीटर चौड़ा पुल", "2 m wide bridge"),
        ("एक उड़ता हुआ ड्रैगन बनाओ", None),
        ("सत्ताईस सीढ़ियों वाली घुमावदार सीढ़ी", None),
    ],
    "Hinglish": [
        ("ek laal lakdi ki bench banao", "a red wooden bench"),
        ("neela dhaatu ka gola aur safed box", "blue metal sphere beside a white box"),
        ("lakdi ki table par laal mitti ka gamla banao", "a red ceramic pot on a wooden table"),
        ("2 meter chauda bridge", "2 m wide bridge"),
        ("ek flying dragon banao", None),
        ("27 steps wali spiral stairs bana do", None),
    ],
}


def score():
    results = {}
    for language, cases in CASES.items():
        correct = local = 0
        timings = []
        for prompt, canonical in cases:
            expected = parse_prompt(canonical) if canonical else None
            start = perf_counter()
            try:
                plan = parse_prompt(prompt)
            except UnsupportedPrompt:
                plan = None
            timings.append((perf_counter() - start) * 1000)
            correct += plan == expected
            local += plan is not None
        results[language] = {
            "intent_matches": correct, "cases": len(cases),
            "local_plans": local, "median_parse_ms": round(median(timings), 3),
        }
    return results


def score_routes():
    from pathlib import Path
    from unittest.mock import patch

    from fastapi.testclient import TestClient
    from backend import main, prompt_synthesis
    from backend.jobs import GenerationJobs

    expected_engines = ("native", "composition", "composition", "composition", None, None)
    with TemporaryDirectory(prefix="polygen-route-") as folder:
        root = Path(folder)
        jobs = GenerationJobs(1, 4, 128, path=root / "jobs.sqlite3")
        with (patch.object(main, "generation_jobs", jobs),
              patch.object(main, "GLB_EXPORT_DIR", root),
              patch.object(main.settings, "groq_api_key", None),
              patch.object(prompt_synthesis, "_send", side_effect=AssertionError("Unexpected remote request")),
              TestClient(main.app) as client):
            correct = 0
            for cases in CASES.values():
                for (prompt, _), engine in zip(cases, expected_engines, strict=True):
                    accepted = client.post("/generation/router/jobs", json={"text": {"prompt": prompt}})
                    accepted.raise_for_status()
                    path = accepted.json()["status_url"]
                    deadline = perf_counter() + 30
                    while perf_counter() < deadline:
                        state = client.get(path).json()
                        if state["status"] == "succeeded":
                            correct += state["result"]["engine"] == engine
                            break
                        if state["status"] == "failed":
                            correct += engine is None and state["error"]["status_code"] == 422
                            break
                        sleep(.025)
                    else:
                        raise TimeoutError(f"Routed fixture did not finish: {prompt}")
            usage = client.get("/generation/router/usage").json()
    return {"correct_routes": correct, "cases": sum(map(len, CASES.values())),
            "local_or_cached_successes": usage["local_or_cached_successes"], "api_calls": usage["api_calls"]}


def startup(cwd=None):
    return json.loads(subprocess.check_output([sys.executable, "-B", "-c", """
import json, tempfile
from pathlib import Path
from time import perf_counter
with tempfile.TemporaryDirectory(prefix="polygen-startup-") as directory:
    import os
    os.environ.pop("POLYGEN_GROQ_API_KEY", None)
    os.environ.pop("POLYGEN_GROQ_MODEL", None)
    os.environ["POLYGEN_ARTIFACT_DIR"] = directory
    os.environ["POLYGEN_JOB_DATABASE"] = str(Path(directory) / "jobs.sqlite3")
    start = perf_counter()
    from backend.main import app
    from fastapi.testclient import TestClient
    with TestClient(app) as client:
        assert client.get("/ready").status_code == 200
        ready = perf_counter() - start
        if os.name == "nt":
            import ctypes
            kernel = ctypes.windll.kernel32
            kernel.GetCurrentProcess.restype = ctypes.c_void_p
            class MemoryCounters(ctypes.Structure):
                _fields_ = [("size", ctypes.c_ulong), ("faults", ctypes.c_ulong),
                            ("peak_working_set", ctypes.c_size_t),
                            ("other_counters", ctypes.c_size_t * 7)]
            counters = MemoryCounters()
            counters.size = ctypes.sizeof(counters)
            assert ctypes.windll.psapi.GetProcessMemoryInfo(
                ctypes.c_void_p(kernel.GetCurrentProcess()), ctypes.byref(counters), ctypes.sizeof(counters))
            peak_bytes = counters.peak_working_set
        else:
            import resource, sys
            peak_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    print(json.dumps({"ready_seconds": round(ready, 3), "peak_rss_mib": round(peak_bytes / 2**20, 2)}))
"""], cwd=cwd, text=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", help="Compare readiness with this Git revision.")
    args = parser.parse_args()
    result = {"offline": score()}
    if args.baseline:
        paths = ["backend", "generation_engine", "native_engine", "mesh_processing", "export_engine",
                 "texture_engine", "polygen_core.py", "frontend/src/assets", "scripts/evaluate_reconstruction.py"]
        archive = subprocess.check_output(["git", "archive", "--format=zip", args.baseline, *paths])
        with TemporaryDirectory(prefix="polygen-baseline-") as baseline:
            with ZipFile(BytesIO(archive)) as source:
                source.extractall(baseline)
            result["startup"] = [{"baseline": startup(baseline), "phase5": startup()} for _ in range(3)]
    else:
        result["startup"] = [startup() for _ in range(3)]
    result["routing"] = score_routes()
    print(json.dumps(result, indent=2))
