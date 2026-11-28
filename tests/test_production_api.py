import asyncio
import json
from threading import Event
from time import monotonic, sleep

import httpx2
from fastapi.testclient import TestClient
from pydantic import SecretStr

from backend import http_runtime, main
from backend.jobs import GenerationJobs
from backend.settings import settings

OBJ = "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"
TEXTURE = "/generation/texture"
PAYLOAD = {"prompt": "blue ceramic", "obj_source": OBJ}


def test_partial_upload_does_not_block_generation(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "GLB_EXPORT_DIR", tmp_path)

    async def scenario():
        started = asyncio.Event()
        finish = asyncio.Event()
        data = httpx2.Request("POST", "http://test", json=PAYLOAD).content

        async def upload():
            yield data[:1]
            started.set()
            await finish.wait()
            yield data[1:]

        async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=main.app),
                                      base_url="http://test") as client:
            partial = asyncio.create_task(client.post(
                TEXTURE, content=upload(), headers={"Content-Type": "application/json"}
            ))
            try:
                await asyncio.wait_for(started.wait(), timeout=3)
                assert (await client.post(TEXTURE, json=PAYLOAD)).status_code == 201
                assert not partial.done()
            finally:
                finish.set()
            assert (await partial).status_code == 201

    asyncio.run(scenario())


def test_upload_timeout_releases_capacity(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "GLB_EXPORT_DIR", tmp_path)
    monkeypatch.setattr(main, "UPLOAD_TIMEOUT_SECONDS", 0.05)

    async def stalled():
        yield b"{"
        await asyncio.sleep(30)

    async def scenario():
        async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=main.app),
                                      base_url="http://test") as client:
            response = await asyncio.wait_for(client.post(
                TEXTURE, content=stalled(), headers={"Content-Type": "application/json"}
            ), timeout=3)
            assert response.status_code == 408
            assert (await client.post(TEXTURE, json=PAYLOAD)).status_code == 201

    asyncio.run(scenario())


def test_job_saturation_and_completion(tmp_path, monkeypatch):
    gate = Event()
    started = Event()
    runner = main.generate_textured_asset
    monkeypatch.setattr(main, "GLB_EXPORT_DIR", tmp_path)
    monkeypatch.setattr(main, "generation_jobs", GenerationJobs(1, 1, 4))

    def generate(*args):
        started.set()
        assert gate.wait(5)
        return runner(*args)

    monkeypatch.setattr(main, "generate_textured_asset", generate)
    with TestClient(main.app) as client:
        try:
            first = client.post(f"{TEXTURE}/jobs", json=PAYLOAD)
            assert first.status_code == 202
            assert started.wait(3)
            second = client.post(f"{TEXTURE}/jobs", json=PAYLOAD)
            assert second.status_code == 202
            assert client.get(second.json()["status_url"]).json()["status"] == "queued"
            assert client.get(first.json()["status_url"]).json()["status"] == "running"
            rejected = client.post(f"{TEXTURE}/jobs", json=PAYLOAD)
            assert rejected.status_code == 429
            assert rejected.headers["Retry-After"] == "1"
        finally:
            gate.set()

        for job in (first, second):
            deadline = monotonic() + 5
            while monotonic() < deadline:
                response = client.get(job.json()["status_url"]).json()
                if response["status"] == "succeeded":
                    break
                sleep(0.02)
            assert response["status"] == "succeeded"
            assert client.get(response["result"]["download_url"]).status_code == 200
        assert client.get("/generation/jobs/missing").status_code == 404


def test_auth_rate_limit_artifact_headers_and_metrics(tmp_path, monkeypatch):
    token = "x" * 32
    monkeypatch.setattr(settings, "api_token", SecretStr(token))
    monkeypatch.setattr(settings, "requests_per_minute", 1)
    monkeypatch.setattr(main, "GLB_EXPORT_DIR", tmp_path)
    headers = {"Authorization": f"Bearer {token}"}
    logs = []
    monkeypatch.setattr(http_runtime.logger, "info", logs.append)
    with TestClient(main.app, client=("security-test", 50000)) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 200
        assert client.get("/artifacts/glb").status_code == 401
        assert client.get("/metrics").status_code == 401
        assert client.post(TEXTURE, json=PAYLOAD).status_code == 401
        response = client.post(TEXTURE, json=PAYLOAD, headers=headers)
        assert response.status_code == 201
        assert len(response.headers["X-Request-ID"]) == 32
        artifact = client.get(response.json()["preview_url"], headers=headers)
        assert artifact.status_code == 200
        assert artifact.headers["Cache-Control"] == "private, no-store"
        assert artifact.headers["X-Content-Type-Options"] == "nosniff"
        assert artifact.headers["X-Request-ID"] != response.headers["X-Request-ID"]
        limited = client.post(TEXTURE, json=PAYLOAD, headers={
            **headers, "X-Polygen-Client-IP": "192.0.2.10",
        })
        assert limited.status_code == 429
        assert int(limited.headers["Retry-After"]) > 0
        metrics = client.get("/metrics", headers=headers)
        assert metrics.status_code == 200
        assert "polygen_http_requests_total" in metrics.text
        assert "polygen_job_processing_seconds_total" in metrics.text
        entry = next(record for record in map(json.loads, logs)
                     if record["request_id"] == response.headers["X-Request-ID"])
        assert (entry["route"], entry["status"]) == (TEXTURE, 201)
        assert entry["duration_ms"] > 0
        assert token not in "".join(logs)


def test_geometry_limit_prevents_export(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "max_vertices", 2)
    monkeypatch.setattr(main, "GLB_EXPORT_DIR", tmp_path)
    with TestClient(main.app) as client:
        assert client.post(TEXTURE, json=PAYLOAD).status_code == 422
    assert not list(tmp_path.iterdir())


def test_configured_text_to_mesh_dispatch_and_download(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "OBJ_EXPORT_DIR", tmp_path)
    monkeypatch.setattr(main.text_provider, "availability", lambda: (True, "configured"))
    name = "blue_ceramic_1234abcd.obj"

    def generate(prompt, output_dir):
        assert prompt == "blue ceramic"
        (output_dir / name).write_bytes(OBJ.encode())
        return name

    monkeypatch.setattr(main.text_provider, "generate", generate)
    with TestClient(main.app) as client:
        assert client.get("/generation/status").json()["available"]
        response = client.post("/generate", json={"prompt": " blue ceramic "})
        assert response.status_code == 200
        artifact = client.get(response.json()["model_path"])
        assert artifact.status_code == 200
        assert artifact.text == OBJ
        assert client.get("/artifacts/obj/other.obj").status_code == 404
        submission = client.post("/generation/text/jobs", json={"prompt": "blue ceramic"})
        assert submission.status_code == 202
        deadline = monotonic() + 5
        while monotonic() < deadline:
            job = client.get(submission.json()["status_url"]).json()
            if job["status"] == "succeeded":
                break
            sleep(0.02)
        assert job["status"] == "succeeded"
        assert job["result"]["model_path"] == response.json()["model_path"]
        assert client.post("/generate", content=b"{}", headers={
            "Content-Type": "application/json",
        }).status_code == 422


def test_private_proxy_partitions_rate_limit_by_verified_client(monkeypatch):
    monkeypatch.setattr(settings, "auth_at_proxy", True)
    monkeypatch.setattr(settings, "requests_per_minute", 1)
    with TestClient(main.app) as client:
        for ip in ("192.0.2.81", "192.0.2.82"):
            headers = {"X-Polygen-Client-IP": ip}
            assert client.post(TEXTURE, json={}, headers=headers).status_code == 422
            assert client.post(TEXTURE, json={}, headers=headers).status_code == 429
