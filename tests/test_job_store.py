from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sqlite3
import subprocess
import sys
from threading import Event
from time import sleep

import pytest

from backend import job_store
from backend.job_store import JobInput, JobQueueFull, JobStore
from backend.jobs import GenerationJobs

PAYLOAD = JobInput("texture", "blue ceramic", "demo", b"sample mesh")
SUCCESS = {"status": "succeeded", "result": {"filename": "sample.glb"}}


def test_shared_database_atomically_bounds_admission_and_claims(tmp_path):
    db = tmp_path / "queue.sqlite3"
    first = JobStore(db, capacity=3, history=5, lease=10, attempts=3)
    second = JobStore(db, capacity=3, history=5, lease=10, attempts=3)
    first.initialize()
    second.initialize()

    def submit(i):
        try:
            return (first, second)[i % 2].enqueue(PAYLOAD)
        except JobQueueFull:
            return None

    with ThreadPoolExecutor(max_workers=8) as pool:
        ids = {identifier for identifier in pool.map(submit, range(16)) if identifier}
        claims = list(pool.map(lambda i: (first, second)[i % 2].claim(), range(8)))
    assert len(ids) == 3
    assert {claim.id for claim in claims if claim} == ids
    assert sum(claim is not None for claim in claims) == 3
    assert second.counts() == (0, 3)


def test_abrupt_worker_exit_recovers_job_and_fences_stale_claim(tmp_path, monkeypatch):
    database = tmp_path / "queue.sqlite3"
    store = JobStore(database, capacity=3, history=5, lease=10, attempts=3)
    store.initialize()
    identifier = store.enqueue(PAYLOAD)
    child = '''
from pathlib import Path
import os
import sys
from backend.job_store import JobStore
store = JobStore(Path(sys.argv[1]), capacity=3, history=5, lease=10, attempts=3)
claim = store.claim()
print(claim.token, flush=True)
os._exit(0)
'''
    crashed_token = subprocess.check_output(
        [sys.executable, "-B", "-c", child, str(database)], text=True, timeout=10,
        cwd=Path(__file__).resolve().parent.parent,
    ).strip()
    assert store.get(identifier) == {"status": "running"}
    assert store.claim() is None
    now = job_store.time()
    monkeypatch.setattr(job_store, "time", lambda: now + 11)
    recovered = JobStore(database, capacity=3, history=5, lease=10, attempts=3)
    claim = recovered.claim()
    assert claim.id == identifier
    assert claim.payload == PAYLOAD
    stale = job_store.Claim(identifier, crashed_token, PAYLOAD)
    assert not store.finish(stale, SUCCESS)
    assert recovered.finish(claim, SUCCESS)
    assert JobStore(database, 3, 5, 10, 3).get(identifier) == SUCCESS
    with sqlite3.connect(database) as connection:
        assert connection.execute("SELECT prompt, provider, obj FROM jobs").fetchone() == (None,) * 3


def test_expired_attempts_release_capacity_and_completed_history_is_bounded(tmp_path, monkeypatch):
    store = JobStore(tmp_path / "queue.sqlite3", capacity=1, history=1, lease=10, attempts=1)
    store.initialize()
    identifier = store.enqueue(PAYLOAD)
    assert store.claim().id == identifier
    with pytest.raises(JobQueueFull):
        store.enqueue(PAYLOAD)
    now = job_store.time()
    monkeypatch.setattr(job_store, "time", lambda: now + 11)
    assert store.claim() is None
    assert store.get(identifier)["error"]["status_code"] == 503
    next_id = store.enqueue(PAYLOAD)
    monkeypatch.setattr(job_store, "time", lambda: now + 12)
    assert store.finish(store.claim(), SUCCESS)
    assert store.get(identifier) is None
    assert store.get(next_id) == SUCCESS


def test_heartbeat_keeps_running_job_owned(tmp_path, monkeypatch):
    database = tmp_path / "queue.sqlite3"
    queue = GenerationJobs(1, 1, 5, path=database, lease=3)
    observer = JobStore(database, capacity=2, history=5, lease=3, attempts=3)
    started, renewed, finish = Event(), Event(), Event()
    clock = [100.0]
    monkeypatch.setattr(job_store, "time", lambda: clock[0])
    renew = queue.store.renew

    def record_renewal(tokens):
        renew(tokens)
        if clock[0] == 102:
            renewed.set()

    monkeypatch.setattr(queue.store, "renew", record_renewal)

    def process(_claim):
        started.set()
        assert finish.wait(timeout=15)
        return SUCCESS

    queue.start(process)
    try:
        queue.enqueue(PAYLOAD)
        assert started.wait(timeout=5)
        clock[0] = 102.0
        assert renewed.wait(timeout=5)
        clock[0] = 104.0
        assert observer.claim() is None
    finally:
        finish.set()
        queue.stop()


def test_retry_reuses_already_published_glb(tmp_path):
    from backend.texture_pipeline import generate_textured_asset
    from texture_engine import DeterministicTestProvider

    class CountingDemo(DeterministicTestProvider):
        calls = 0

        def generate(self, request):
            self.calls += 1
            return super().generate(request)

    provider = CountingDemo()
    obj = b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"
    job_id = "c" * 32
    result = generate_textured_asset(obj, "blue ceramic", provider, tmp_path, job_id)
    assert generate_textured_asset(obj, "blue ceramic", provider, tmp_path, job_id) == result
    assert provider.calls == 1
    assert [path.name for path in tmp_path.glob("*.glb")] == [result]


def test_api_job_status_survives_worker_lifespan_restart(tmp_path, monkeypatch):
    from time import monotonic

    from fastapi.testclient import TestClient

    from backend import main

    database = tmp_path / "queue.sqlite3"
    exports = tmp_path / "exports"
    monkeypatch.setattr(main, "GLB_EXPORT_DIR", exports)
    monkeypatch.setattr(main, "generation_jobs", GenerationJobs(1, 4, 5, path=database))
    with TestClient(main.app) as client:
        reply = client.post("/generation/texture/jobs", json={
            "prompt": "blue ceramic", "obj_source": "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n",
        })
        assert reply.status_code == 202
        url = reply.json()["status_url"]
        deadline = monotonic() + 5
        while monotonic() < deadline:
            outcome = client.get(url).json()
            if outcome["status"] == "succeeded":
                break
            sleep(0.02)
        assert outcome["status"] == "succeeded"

    monkeypatch.setattr(main, "generation_jobs", GenerationJobs(1, 4, 5, path=database))
    with TestClient(main.app) as client:
        assert client.get(url).json() == outcome
        assert client.get(outcome["result"]["preview_url"]).content.startswith(b"glTF")
