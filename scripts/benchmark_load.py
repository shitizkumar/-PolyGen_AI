"""Benchmark the offline HTTP API with isolated server processes and artifact storage."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.client import HTTPConnection
import json
import math
import os
from pathlib import Path
import re
import signal
from socket import socket
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, perf_counter, sleep

from scripts.benchmark_mesh import sample_obj

OBJ_LIMIT = 10 * 1024 * 1024
BODY_LIMIT = 16 * 1024 * 1024
TEXTURE = "/generation/texture"


def request(port, method, route, body=None):
    started = perf_counter()
    connection = HTTPConnection("127.0.0.1", port, timeout=45)
    try:
        headers = {"Content-Type": "application/json"} if body is not None else {}
        connection.request(method, route, body=body, headers=headers)
        response = connection.getresponse()
        data = response.read()
        return response.status, (perf_counter() - started) * 1000, data
    finally:
        connection.close()


def peak_rss(pid):
    if sys.platform.startswith("linux"):
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("size", wintypes.DWORD), ("faults", wintypes.DWORD),
                        ("peak", ctypes.c_size_t)] + [(f"size_{i}", ctypes.c_size_t) for i in range(7)]

        open_process = ctypes.windll.kernel32.OpenProcess
        open_process.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        open_process.restype = wintypes.HANDLE
        close_handle = ctypes.windll.kernel32.CloseHandle
        close_handle.argtypes = (wintypes.HANDLE,)
        get_memory = ctypes.windll.psapi.GetProcessMemoryInfo
        get_memory.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
        handle = open_process(0x0410, False, pid)
        if handle:
            try:
                counts = Counters()
                if get_memory(handle, ctypes.byref(counts), ctypes.sizeof(counts)):
                    return counts.peak / 1024 ** 2
            finally:
                close_handle(handle)
    return None


@contextmanager
def servers(replicas, capacity=5):
    with TemporaryDirectory(prefix="polygen-load-") as directory:
        env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("POLYGEN_", "SD_"))}
        env.update(POLYGEN_ARTIFACT_DIR=directory, POLYGEN_JOB_CAPACITY=str(capacity),
                   POLYGEN_REQUESTS_PER_MINUTE="100000")
        children = []
        try:
            for index in range(replicas):
                with socket() as listener:
                    listener.bind(("127.0.0.1", 0))
                    port = listener.getsockname()[1]
                log = Path(directory) / f"server-{index}.log"
                with log.open("wb") as stream:
                    child = subprocess.Popen(
                        [sys.executable, "-B", "-m", "uvicorn", "backend.main:app",
                         "--host", "127.0.0.1", "--port", str(port), "--no-access-log"],
                        env=env, stdout=stream, stderr=subprocess.STDOUT,
                    )
                children.append((child, port, log))
                deadline = monotonic() + 15
                while monotonic() < deadline and child.poll() is None:
                    try:
                        if request(port, "GET", "/ready")[0] == 200:
                            break
                    except OSError:
                        pass
                    sleep(0.1)
                else:
                    raise RuntimeError(log.read_text(errors="replace"))
            yield [(server_pid(log), port) for _, port, log in children]
        finally:
            for child, _, log in children:
                if child.poll() is None:
                    if sys.platform == "win32":
                        try:
                            os.kill(server_pid(log), signal.SIGTERM)
                        except (OSError, ValueError):
                            child.terminate()
                    else:
                        child.terminate()
            for child, _, _ in children:
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait(timeout=5)


def server_pid(log):
    match = re.search(r"Started server process \[(\d+)\]", log.read_text(errors="replace"))
    if not match:
        raise ValueError("Uvicorn did not report a server PID.")
    return int(match.group(1))


def payload(obj):
    return json.dumps({"prompt": "blue ceramic", "provider": "demo", "obj_source": obj}).encode()


def timings(samples):
    ordered = sorted(samples)
    p95 = ordered[math.ceil(len(ordered) * 0.95) - 1]
    return {"count": len(samples), "median_ms": round(median(samples), 2),
            "p95_ms": round(p95, 2), "max_ms": round(ordered[-1], 2)}


def sustained(replicas, clients, seconds):
    with servers(replicas) as children, ThreadPoolExecutor(max_workers=clients + 1) as pool:
        ports = [port for _, port in children]
        body = payload(sample_obj(1000))
        accepted, _, submitted = request(ports[0], "POST", f"{TEXTURE}/jobs", body)
        assert accepted == 202
        url = json.loads(submitted)["status_url"]
        opposite = ports[-1]
        deadline = monotonic() + 15
        while monotonic() < deadline:
            code, _, data = request(opposite, "GET", url)
            assert code == 200
            result = json.loads(data)
            if result["status"] == "succeeded":
                assert request(opposite, "GET", result["result"]["preview_url"])[0] == 200
                break
            assert result["status"] in {"queued", "running"}
            sleep(0.05)
        else:
            raise RuntimeError("Cross-replica job did not finish")

        start = monotonic()
        deadline = start + seconds

        def run_client(index):
            rows = []
            port = ports[index % len(ports)]
            while monotonic() < deadline:
                status, elapsed, _ = request(port, "POST", TEXTURE, body)
                rows.append((status, elapsed))
                if status == 429:
                    sleep(0.1)
            return rows

        def probe_health():
            health = []
            while monotonic() < deadline:
                for port in ports:
                    status, elapsed, _ = request(port, "GET", "/health")
                    assert status == 200
                    health.append(elapsed)
                sleep(0.25)
            return health

        health = pool.submit(probe_health)
        rows = [row for client in pool.map(run_client, range(clients)) for row in client]
        duration = monotonic() - start
        outcomes = Counter(status for status, _ in rows)
        assert outcomes[201] and not (set(outcomes) - {201, 429}), outcomes
        accepted_ms = [elapsed for status, elapsed in rows if status == 201]
        return {"seconds": round(duration, 2), "replicas": replicas, "clients": clients,
                "status_counts": dict(outcomes), "completed_per_s": round(len(accepted_ms) / duration, 2),
                "accepted": timings(accepted_ms), "health": timings(health.result()),
                "peak_rss_mib": [peak_rss(pid) for pid, _ in children],
                "cross_replica_status_and_download": True}


def maximum():
    with servers(1) as [(pid, port)]:
        baseline = peak_rss(pid)
        geometry = sample_obj(100_000)
        obj = geometry + "\n#" + "x" * (OBJ_LIMIT - len(geometry) - 2)
        assert len(obj.encode()) == OBJ_LIMIT
        body = payload(obj).ljust(BODY_LIMIT, b" ")
        code, elapsed, data = request(port, "POST", TEXTURE, body)
        assert code == 201, (code, data[:500])
        asset = json.loads(data)
        code, _, glb = request(port, "GET", asset["preview_url"])
        assert code == 200 and glb[:4] == b"glTF"
        peak = peak_rss(pid)
        assert request(port, "POST", TEXTURE, payload(obj + "x"))[0] == 413
        connection = HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            connection.putrequest("POST", TEXTURE)
            connection.putheader("Content-Type", "application/json")
            connection.putheader("Content-Length", str(BODY_LIMIT + 1))
            connection.endheaders()
            response = connection.getresponse()
            assert response.status == 413
            response.read()
        finally:
            connection.close()
        return {"vertices": 300_000, "triangles": 100_000, "obj_bytes": OBJ_LIMIT,
                "request_bytes": len(body), "latency_ms": round(elapsed, 2), "glb_bytes": len(glb),
                "ready_peak_rss_mib": baseline, "generation_peak_rss_mib": peak,
                "over_limit_outcomes": [413, 413]}


def sequential():
    with servers(1) as [(_, port)]:
        body = payload(sample_obj(10_000))
        samples = []
        for _ in range(5):
            status, elapsed, data = request(port, "POST", TEXTURE, body)
            assert status == 201, (status, data[:500])
            samples.append(elapsed)
        return timings(samples)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=20)
    parser.add_argument("--clients", type=int, default=8)
    args = parser.parse_args()
    if args.seconds <= 0 or args.clients < 2:
        parser.error("Use a positive duration and at least two clients.")
    print(json.dumps({"sequential_10k": sequential()}), flush=True)
    print(json.dumps({"sustained_single": sustained(1, args.clients, args.seconds)}), flush=True)
    print(json.dumps({"sustained_shared": sustained(2, args.clients, args.seconds)}), flush=True)
    print(json.dumps({"maximum": maximum()}), flush=True)
