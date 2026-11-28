"""Measure the offline texture pipeline over real local HTTP."""

from argparse import ArgumentParser
from http.client import HTTPConnection
import json
from pathlib import Path
from socket import socket
from statistics import median
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic, perf_counter, sleep

import uvicorn

from backend import main
from backend.jobs import GenerationJobs


def sample_obj(triangles: int) -> str:
    lines = []
    for i in range(triangles):
        base = i * 3 + 1
        lines.extend((f"v {i} 0 0", f"v {i + 1} 0 0", f"v {i} 1 0",
                      f"f {base} {base + 1} {base + 2}"))
    return "\n".join(lines)


def run(counts: list[int], repeats: int) -> None:
    with TemporaryDirectory(prefix="polygen-benchmark-") as directory, socket() as listener:
        main.GLB_EXPORT_DIR = Path(directory) / "exports"
        main.generation_jobs = GenerationJobs(1, 4, 128, path=Path(directory) / "jobs.sqlite3")
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(main.app, log_level="warning", access_log=False))
        thread = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            deadline = monotonic() + 10
            while not server.started:
                if not thread.is_alive() or monotonic() >= deadline:
                    raise RuntimeError("Benchmark server failed to start.")
                sleep(0.025)
            headers = {"Content-Type": "application/json"}
            if main.settings.api_token:
                headers["Authorization"] = f"Bearer {main.settings.api_token.get_secret_value()}"
            for triangles in counts:
                body = json.dumps({
                    "prompt": "blue ceramic", "provider": "demo", "obj_source": sample_obj(triangles),
                }).encode()
                elapsed = []
                for _ in range(repeats):
                    connection = HTTPConnection("127.0.0.1", port, timeout=60)
                    start = perf_counter()
                    try:
                        connection.request("POST", "/generation/texture", body, headers)
                        response = connection.getresponse()
                        data = json.loads(response.read())
                        elapsed.append((perf_counter() - start) * 1000)
                        if response.status != 201:
                            raise RuntimeError(f"Generation returned {response.status}: {data}")
                    finally:
                        connection.close()
                print(f"{triangles:>7,} triangles  {len(body):>9,} bytes  "
                      f"median {median(elapsed):>8.2f} ms  "
                      f"range {min(elapsed):.2f}-{max(elapsed):.2f} ms")
        finally:
            server.should_exit = True
            thread.join(timeout=10)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--triangles", type=int, nargs="+", default=[1, 1000, 10_000])
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if min(args.triangles) < 1 or args.repeats < 1:
        parser.error("Triangle counts and repeat count must be positive.")
    run(args.triangles, args.repeats)
