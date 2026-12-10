import json
from hashlib import sha256
from time import monotonic, sleep

from fastapi.testclient import TestClient
import numpy as np
import pytest

from backend import main
from native_engine.engine import GenerationBudget, GenerationSpec, NativeProvider, cache_key, catalog, prepare_material_mesh


def test_all_presets_are_distinct_and_valid():
    provider = NativeProvider()
    signatures = set()
    for asset_id in catalog():
        result = provider.generate(GenerationSpec(asset_id))
        digest = sha256()
        for part in result.parts:
            assert part.is_volume
            digest.update(np.round(part.vertices, 7).tobytes())
            digest.update(part.faces.tobytes())
        signatures.add(digest.hexdigest())
    assert len(catalog()) == len(signatures) == 100


def test_dimension_shape_material_and_budget():
    provider = NativeProvider()
    spec = GenerationSpec("native-pot-1", width=2.3, height=1.2, depth=.95, shape="flared",
                          color="#335577", material="metal")
    generated = provider.generate(spec)
    assert generated.extents == pytest.approx((2.3, 1.2, .95))
    assert set(generated.colors) == {"#335577"}
    prepared, maps = prepare_material_mesh(generated, spec.material)
    assert len(prepared.faces) == generated.source_triangles
    assert np.isfinite(prepared.visual.uv).all()
    assert ((0 <= prepared.visual.uv) & (prepared.visual.uv <= 1)).all()
    maps.validate()
    assert cache_key(spec) != cache_key(GenerationSpec(spec.asset_id))
    with pytest.raises(ValueError, match="source geometry budget"):
        provider.generate(spec, GenerationBudget(max_triangles=8))


def test_qem_before_uv_preserves_volume():
    result = NativeProvider().generate(GenerationSpec("native-rocks-1", target_triangles=240))
    assert result.source_triangles == 320
    assert len(result.parts[0].faces) == 240
    assert result.parts[0].is_volume
    assert 0 < result.deviation_fraction < .01


def test_durable_native_job_exports_pbr(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "GLB_EXPORT_DIR", tmp_path)
    with TestClient(main.app) as client:
        assert len(client.get("/generation/native/catalog").json()) == 100
        route = "/generation/native/jobs"
        assert client.post(route, json={"asset_id": "unknown"}).status_code == 422
        assert client.post(route, json={"asset_id": "chair", "color": "url(foo)"}).status_code == 422
        assert client.post(route, json={"asset_id": "chair", "width": 51}).status_code == 422
        accepted = client.post(route, json={"asset_id": "native-rocks-1", "target_triangles": 240})
        assert accepted.status_code == 202
        deadline = monotonic() + 10
        while monotonic() < deadline:
            status = client.get(accepted.json()["status_url"]).json()
            if status["status"] in {"succeeded", "failed"}:
                break
            sleep(.02)
        assert status["status"] == "succeeded", status
        assert status["result"]["provider"] == "Native procedural"
        glb = client.get(status["result"]["download_url"]).content
        assert glb[:4] == b"glTF"
        length = int.from_bytes(glb[12:16], "little")
        tree = json.loads(glb[20:20 + length])
        material = tree["materials"][0]
        assert "normalTexture" in material
        assert "metallicRoughnessTexture" in material["pbrMetallicRoughness"]
        assert all(image["mimeType"] == "image/png" and "bufferView" in image for image in tree["images"])
