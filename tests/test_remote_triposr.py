import base64
import json
from threading import Event
from time import monotonic, sleep

from fastapi.testclient import TestClient
from pydantic import SecretStr
import pytest

from backend import main, remote_triposr
from texture_engine import MaterialEngine


def test_remote_submission_requires_explicit_consent(monkeypatch):
    monkeypatch.setattr(remote_triposr.settings, "remote_triposr_url", "https://worker.hf.space")
    monkeypatch.setattr(remote_triposr.settings, "remote_triposr_token", SecretStr("a" * 32))
    with TestClient(main.app) as client:
        assert client.get("/generation/image/status").json()["remote"]
        route = "/generation/image/jobs"
        payload = {"views": ["bad"], "provider": "remote"}
        assert client.post(route, json=payload).status_code == 403
        payload.update(allow_remote_upload=True, views=["bad", "bad"])
        assert client.post(route, json=payload).status_code == 422


@pytest.mark.parametrize("url", [
    "http://worker.hf.space", "https://user@worker.hf.space", "https://127.0.0.1",
    "https://worker.hf.space?key=secret", "https://worker.local", "https://worker.hf.space:1234",
])
def test_remote_endpoint_validation(monkeypatch, url):
    monkeypatch.setattr(remote_triposr.settings, "remote_triposr_url", url)
    monkeypatch.setattr(remote_triposr.settings, "remote_triposr_token", SecretStr("a" * 32))
    assert remote_triposr.configuration() is None


def test_running_remote_job_cancellation_reaches_worker(monkeypatch):
    completed = Event()
    polled = Event()
    calls = []

    def request(_config, identifier, method, _deadline, active, body=None):
        calls.append((identifier, method))
        if method == "PUT":
            assert base64.b64decode(json.loads(body)["image"]).startswith(b"\x89PNG")
        if method == "GET":
            polled.set()
            while active():
                sleep(.01)
            raise InterruptedError
        if method == "DELETE":
            completed.set()
        return {"status": "queued"}

    monkeypatch.setattr(remote_triposr, "configuration", lambda: ("https://worker.hf.space", "secret"))
    monkeypatch.setattr(remote_triposr, "request", request)
    png = MaterialEngine().generate("copper", width=16, height=16).base_color
    with TestClient(main.app) as client:
        route = "/generation/image/jobs"
        created = client.post(route, json={
            "views": [base64.b64encode(png).decode()], "provider": "remote", "allow_remote_upload": True,
        })
        assert created.status_code == 202
        job = created.json()
        assert polled.wait(5)
        assert client.delete(f"{route}/{job['id']}").json() == {"status": "cancelled"}
        assert completed.wait(5)
        assert client.get(job["status_url"]).json() == {"status": "cancelled"}
    assert calls == [(job["id"], method) for method in ("PUT", "GET", "DELETE")]


def test_bounded_remote_response_and_deadline(monkeypatch):
    monkeypatch.setattr(remote_triposr, "configuration", lambda: ("https://worker.hf.space", "secret"))
    deleted = []

    def request(_config, identifier, method, _deadline, _active, body=None):
        if method == "GET":
            return {"status": "succeeded", "obj": "YQ==", "texture": "YQ=="}
        if method == "DELETE":
            deleted.append(identifier)
        return {"status": "queued"}

    monkeypatch.setattr(remote_triposr, "request", request)
    with pytest.raises(main.HTTPException) as error:
        remote_triposr.reconstruct(b"input", "example", lambda: True)
    assert error.value.status_code == 502
    assert deleted == ["example"]
    with pytest.raises(ValueError):
        remote_triposr.decode_part({"obj": "YWFhYQ=="}, "obj", 3)
    with pytest.raises(TimeoutError):
        original_request(("https://worker.hf.space", "secret"), "example", "GET", monotonic() - 1, lambda: True)


original_request = remote_triposr.request

def test_cloud_worker_rejects_unauthenticated_and_oversized_requests(monkeypatch):
    from cloud import worker

    monkeypatch.setattr(worker, "TOKEN", "a" * 32)
    monkeypatch.setattr(worker, "MAX_REQUEST", 32)
    with TestClient(worker.app) as client:
        valid_id = "b" * 32
        path = f"/v1/jobs/{valid_id}"
        assert client.put(path, content=b"{}", headers={"Authorization": "Bearer wrong"}).status_code == 401
        headers = {"Authorization": f"Bearer {worker.TOKEN}"}
        assert client.put(path, content=b"0" * 33, headers=headers).status_code == 413
        assert client.get(path, headers=headers).status_code == 404
        assert client.delete(path, headers=headers).json() == {"status": "cancelled"}

def test_notebook_import_publishes_textured_glb_without_remote_transport(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "GLB_EXPORT_DIR", tmp_path)
    obj = b"""v 0 0 0
v 1 0 0
v 0 1 0
v 0 0 1
vt .1 .1
vt .9 .1
vt .1 .9
f 1/1 3/2 2/3
f 1/1 2/2 4/3
f 1/1 4/2 3/3
f 2/1 3/2 4/3
"""
    png = MaterialEngine().generate("copper", width=16, height=16).base_color
    payload = {key: base64.b64encode(data).decode() for key, data in {"obj": obj, "texture": png}.items()}
    with TestClient(main.app) as client:
        queued = client.post("/generation/image/notebook/jobs", json=payload)
        assert queued.status_code == 202
        deadline = monotonic() + 5
        while monotonic() < deadline:
            result = client.get(queued.json()["status_url"]).json()
            if result["status"] not in ("queued", "running"):
                break
            sleep(.02)
        assert result["status"] == "succeeded", result
        assert result["result"]["provider"] == "Notebook result import"
        assert client.get(result["result"]["preview_url"]).content.startswith(b"glTF")
