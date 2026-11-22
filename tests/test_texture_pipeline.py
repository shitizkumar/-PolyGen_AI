import json
import struct

import pytest
from fastapi.testclient import TestClient

from backend import main
from texture_engine.http_transport import StableDiffusionHTTPTransport
from texture_engine.providers import DeterministicTestProvider

OBJ = "mtllib ignored.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"
PAYLOAD = {"prompt": " blue ceramic ", "obj_source": OBJ}
GENERATE = "/generation/texture"


@pytest.fixture
def api(tmp_path, monkeypatch):
    exports = tmp_path / "exports"
    monkeypatch.setattr(main, "GLB_EXPORT_DIR", exports)
    for key in ("BASE_URL", "USERNAME", "PASSWORD", "MODEL", "SEED", "WIDTH", "HEIGHT", "TIMEOUT"):
        monkeypatch.delenv(f"SD_{key}", raising=False)
    with TestClient(main.app) as client:
        yield client, exports


def test_demo_generates_embedded_texture_and_download(api):
    client, exports = api
    assert client.get(f"{GENERATE}/providers").json() == ["demo"]
    response = client.post(GENERATE, json=PAYLOAD)
    assert response.status_code == 201, response.text
    asset = response.json()
    assert asset["provider"] == "deterministic-test"
    assert asset["is_demo"] is True
    assert client.get("/artifacts/glb").json() == [asset["filename"]]

    preview = client.get(asset["preview_url"])
    download = client.get(asset["download_url"])
    assert preview.status_code == download.status_code == 200
    assert preview.headers["content-type"] == "model/gltf-binary"
    assert preview.headers["content-disposition"].startswith("inline;")
    assert download.headers["content-disposition"].startswith("attachment;")
    assert preview.content == download.content == (exports / asset["filename"]).read_bytes()
    assert preview.content.startswith(b"glTF")

    json_size, = struct.unpack_from("<I", preview.content, 12)
    tree = json.loads(preview.content[20:20 + json_size])
    primitive = tree["meshes"][0]["primitives"][0]
    assert "TEXCOORD_0" in primitive["attributes"]
    material = tree["materials"][primitive["material"]]
    texture = tree["textures"][material["pbrMetallicRoughness"]["baseColorTexture"]["index"]]
    image = tree["images"][texture["source"]]
    assert image["mimeType"] == "image/png"
    view = tree["bufferViews"][image["bufferView"]]
    start = 28 + json_size + view["byteOffset"]
    assert preview.content[start:start + view["byteLength"]].startswith(b"\x89PNG\r\n\x1a\n")


@pytest.mark.parametrize("provider_succeeds", [True, False])
def test_configured_stable_diffusion(api, monkeypatch, provider_succeeds):
    client, exports = api
    monkeypatch.setenv("SD_BASE_URL", "https://sd.example.test")
    monkeypatch.setenv("SD_USERNAME", "test-user")
    monkeypatch.setenv("SD_PASSWORD", "test-password")
    monkeypatch.setenv("SD_MODEL", "test-checkpoint")
    requests = []

    def transport(_self, request):
        requests.append(request)
        assert request.mesh_path.read_text(encoding="utf-8") == OBJ
        if not provider_succeeds:
            raise TimeoutError("private upstream failure")
        return DeterministicTestProvider().generate(request)

    monkeypatch.setattr(StableDiffusionHTTPTransport, "__call__", transport)
    assert client.get(f"{GENERATE}/providers").json() == ["demo", "stable-diffusion"]
    response = client.post(GENERATE, json=dict(PAYLOAD, provider="stable-diffusion"))
    assert len(requests) == 1
    assert requests[0].prompt == "blue ceramic"
    assert not requests[0].mesh_path.parent.exists()
    if provider_succeeds:
        assert response.status_code == 201, response.text
        assert response.json()["provider"] == "remote-stable-diffusion"
        assert response.json()["is_demo"] is False
    else:
        assert response.status_code == 502
        assert "private upstream failure" not in response.text
        assert not exports.exists()


@pytest.mark.parametrize("updates, status", [
    ({"obj_source": "v 0 0 0\nf 1 1 1"}, 422),
    ({"prompt": "   "}, 422),
    ({"provider": "unknown"}, 422),
    ({"provider": "stable-diffusion"}, 503),
    ({"mesh_path": "../secret.obj"}, 422),
])
def test_invalid_requests_leave_no_exports(api, updates, status):
    client, exports = api
    assert client.post(GENERATE, json=dict(PAYLOAD, **updates)).status_code == status
    assert not exports.exists()


def test_request_and_obj_size_limits(api, monkeypatch):
    client, exports = api
    monkeypatch.setattr(main, "MAX_TEXTURE_REQUEST_BYTES", 64)
    assert client.post(GENERATE, json=PAYLOAD).status_code == 413
    monkeypatch.setattr(main, "MAX_TEXTURE_REQUEST_BYTES", 1024)
    monkeypatch.setattr(main, "MAX_OBJ_BYTES", 16)
    assert client.post(GENERATE, json=PAYLOAD).status_code == 413
    assert client.post(GENERATE, content=OBJ).status_code == 415
    assert not exports.exists()
