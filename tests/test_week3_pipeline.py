import base64
import json
from time import monotonic, sleep

from fastapi.testclient import TestClient
import numpy as np
import pytest
import trimesh

from backend import image_provider, main
from mesh_processing import load_uv_mesh
from scripts.evaluate_reconstruction import score
from texture_engine import MaterialEngine


TETRAHEDRON = """v 0 0 0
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


def wait_for_job(client, accepted):
    assert accepted.status_code == 202
    deadline = monotonic() + 10
    while monotonic() < deadline:
        outcome = client.get(accepted.json()["status_url"]).json()
        if outcome["status"] in {"failed", "succeeded"}:
            return outcome
        sleep(.02)
    pytest.fail("Generation job did not reach a terminal state.")


def test_unconfigured_image_providers_return_503(monkeypatch):
    monkeypatch.setattr(image_provider.settings, "triposr_python", None)
    monkeypatch.setattr(image_provider.settings, "multiview_adapter", None)
    with TestClient(main.app) as client:
        assert client.get("/generation/image/status").json()["available"] is False
        for views in [["abc"], ["abc", "abc"]]:
            response = client.post("/generation/image/jobs", json={"views": views})
            assert response.status_code == 503
            assert "unavailable" in response.json()["detail"]


@pytest.mark.parametrize("format_header, extension", [
    (b"\x89PNG\r\n\x1a\n", ".png"),
    (b"\xff\xd8\xff", ".jpg"),
    (b"RIFF\0\0\0\0WEBP", ".webp"),
])
def test_image_admission_classifies_formats(format_header, extension):
    encoded = base64.b64encode(format_header).decode()
    assert image_provider.unpack_views([encoded]) == [(extension, format_header)]


@pytest.mark.parametrize("planar", [False, True])
def test_image_adapter_round_trip(monkeypatch, tmp_path, planar):
    adapter = tmp_path / "adapter.py"
    texture = MaterialEngine().generate("blue metal", width=24, height=24).base_color
    fixture = TETRAHEDRON.replace("v 0 0 1", "v 1 1 0") if planar else TETRAHEDRON
    # Test only: a deterministic stub checks the ordered multi-view subprocess contract.
    adapter.write_text(
        "import sys\nfrom pathlib import Path\n"
        "assert [Path(p).name for p in sys.argv[2:]] == ['view-0.png', 'view-1.png']\n"
        f"(Path(sys.argv[1]) / 'mesh.obj').write_text({fixture!r}, encoding='ascii')\n"
        f"(Path(sys.argv[1]) / 'texture.png').write_bytes({texture!r})\n",
        encoding="ascii",
    )
    monkeypatch.setattr(image_provider.settings, "multiview_adapter", adapter)
    monkeypatch.setattr(main, "GLB_EXPORT_DIR", tmp_path / "exports")
    view = base64.b64encode(texture).decode()
    with TestClient(main.app) as client:
        outcome = wait_for_job(client, client.post("/generation/image/jobs", json={"views": [view, view]}))
        if planar:
            assert outcome["status"] == "failed"
            assert outcome["error"]["status_code"] == 502
            assert client.get("/artifacts/glb").json() == []
            return
        assert outcome["status"] == "succeeded", outcome
        assert outcome["result"]["provider"] == "local-multiview"
        glb = client.get(outcome["result"]["download_url"])
        assert glb.content[:4] == b"glTF"
        size = int.from_bytes(glb.content[12:16], "little")
        header = json.loads(glb.content[20:20 + size])
        assert header["images"][0]["mimeType"] == "image/png"
        image_view = header["bufferViews"][header["images"][0]["bufferView"]]
        offset = 28 + size + image_view["byteOffset"]
        assert glb.content[offset:offset+image_view["byteLength"]] == texture


def test_text_job_exports_existing_mesh_with_labeled_pbr(monkeypatch, tmp_path):
    def generate_fixture(_prompt, directory):
        filename = "shape_01234567.obj"
        (directory / filename).write_text(TETRAHEDRON, encoding="ascii")
        return filename

    monkeypatch.setattr(main.text_provider, "availability", lambda: (True, "Test fixture"))
    monkeypatch.setattr(main.text_provider, "generate", generate_fixture)
    monkeypatch.setattr(main, "GLB_EXPORT_DIR", tmp_path / "exports")
    with TestClient(main.app) as client:
        accepted = client.post("/generation/text/glb/jobs", json={"prompt": "wooden shape"})
        outcome = wait_for_job(client, accepted)
        assert outcome["status"] == "succeeded", outcome
        assert outcome["result"]["provider"] == "Shap-E + procedural PBR"
        data = client.get(outcome["result"]["preview_url"]).content
        size = int.from_bytes(data[12:16], "little")
        header = json.loads(data[20:20 + size])
        material = header["materials"][0]
        assert "normalTexture" in material
        assert "metallicRoughnessTexture" in material["pbrMetallicRoughness"]


def test_qem_applies_before_uv_generation(tmp_path):
    path = tmp_path / "sphere.obj"
    sphere = trimesh.creation.icosphere(subdivisions=3)
    sphere.export(path)
    result = load_uv_mesh(path, target_triangles=900)
    assert len(result.faces) == 900
    assert np.asarray(result.visual.uv).shape == (len(result.vertices), 2)
    path.write_text(TETRAHEDRON, encoding="ascii")
    with pytest.raises(ValueError, match="authored UV"):
        load_uv_mesh(path, target_triangles=3)


def test_reconstruction_score_for_aligned_arrays():
    reference = np.eye(8)
    result = score(reference, reference, reference, reference, embeddings=[[1, 2], [1, 2]])
    assert result == pytest.approx({"ssim": 1.0, "silhouette_iou": 1.0, "clip_cosine": 1.0})
    changed = np.fliplr(reference)
    result = score(reference, changed, reference, changed, embeddings=[[0, 1], [1, 0]])
    assert result["ssim"] < 1
    assert result["silhouette_iou"] == result["clip_cosine"] == 0
