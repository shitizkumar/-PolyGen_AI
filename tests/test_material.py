from dataclasses import replace
import json
import struct
from time import monotonic, sleep
import zlib

from fastapi.testclient import TestClient
import numpy as np
import pytest
import trimesh

from backend import main
from backend.jobs import GenerationJobs
from backend.texture_pipeline import generate_textured_asset
from mesh_processing import decimate_mesh
from texture_engine import MaterialEngine, RemoteStableDiffusionProvider, TextureValidationError
from texture_engine.engine import TextureProviderError
from texture_engine.http_transport import StableDiffusionHTTPTransport
from texture_engine.providers import DeterministicTestProvider


OBJ = "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"


def png_chunks(png):
    offset = 8
    while offset < len(png):
        size, kind = struct.unpack_from(">I4s", png, offset)
        yield kind, png[offset + 8:offset + 8 + size]
        offset += size + 12


def generated_pixels(png):
    chunks = dict(png_chunks(png))
    width, height = struct.unpack_from(">II", chunks[b"IHDR"])
    rows = np.frombuffer(zlib.decompress(chunks[b"IDAT"]), dtype=np.uint8).reshape(height, -1)
    assert (rows[:, 0] == 1).all()
    return np.cumsum(rows[:, 1:].reshape(height, width, 3), axis=1, dtype=np.uint8)


def glb_material(data):
    size, = struct.unpack_from("<I", data, 12)
    tree = json.loads(data[20:20 + size])
    primitive = tree["meshes"][0]["primitives"][0]
    assert {"NORMAL", "TEXCOORD_0"} <= primitive["attributes"].keys()
    material = tree["materials"][primitive["material"]]
    pbr = material["pbrMetallicRoughness"]
    embedded = {}
    for name in ("baseColorTexture", "metallicRoughnessTexture", "normalTexture"):
        binding = material[name] if name == "normalTexture" else pbr[name]
        image = tree["images"][tree["textures"][binding["index"]]["source"]]
        view = tree["bufferViews"][image["bufferView"]]
        assert view["byteOffset"] % 4 == 0
        start = 28 + size + view["byteOffset"]
        embedded[name] = data[start:start + view["byteLength"]]
    return material, embedded


def test_deterministic_prompt_properties_packing_and_normal_vectors():
    engine = MaterialEngine()
    size = dict(width=71, height=39)
    steel = engine.generate("Polished Blue Steel", **size)
    assert steel == engine.generate(" polished blue steel ", **size)
    stone = engine.generate("rough stone", **size)
    for maps, metalness in ((steel, 255), (stone, 0)):
        maps.validate()
        assert (maps.width, maps.height) == (71, 39)
        assert (generated_pixels(maps.metalness) == metalness).all()
        packed = generated_pixels(maps.metallic_roughness)
        assert (packed[..., 0] == 255).all()
        np.testing.assert_array_equal(packed[..., 1], generated_pixels(maps.roughness)[..., 0])
        assert (packed[..., 2] == metalness).all()
        assert b"sRGB" in dict(png_chunks(maps.base_color))
        for data in (maps.roughness, maps.metalness, maps.normal, maps.metallic_roughness):
            assert b"sRGB" not in dict(png_chunks(data))
        normals = generated_pixels(maps.normal) / 127.5 - 1
        np.testing.assert_allclose(np.linalg.norm(normals, axis=-1), 1, atol=.007)
        assert (normals[..., 2] > 0).all()
        assert np.ptp(normals[..., :2], axis=(0, 1)).min() > .04
        assert set(maps.sources.values()) == {"procedural"}
    assert generated_pixels(steel.roughness).max() < generated_pixels(stone.roughness).min()
    rgb = generated_pixels(steel.base_color)
    assert (rgb[..., 2] > rgb[..., 0]).all()


def test_normal_slopes_follow_gltf_uv_axes_across_row_bands():
    maps = MaterialEngine().generate("rough stone", width=129, height=143)
    roughness = generated_pixels(maps.roughness)[..., 0].astype(float)
    normals = generated_pixels(maps.normal) / 127.5 - 1
    for channel, axis in ((0, 1), (1, 0)):
        slope = np.roll(roughness, -1, axis=axis) - np.roll(roughness, 1, axis=axis)
        assert np.corrcoef(slope.ravel(), normals[..., channel].ravel())[0, 1] < -.97


@pytest.mark.parametrize("size", [(0, 1), (1, 2049), (True, 16), (32.5, 32)])
def test_dimension_limits(size):
    with pytest.raises(TextureValidationError, match="dimensions"):
        MaterialEngine().generate("matte ceramic", width=size[0], height=size[1])


def test_mismatched_map_rejected():
    engine = MaterialEngine()
    maps = engine.generate("stone", width=1, height=1)
    maps.validate()
    other = engine.generate("wood", width=1, height=2)
    with pytest.raises(TextureValidationError, match="matching"):
        replace(maps, normal=other.normal).validate()


def test_remote_invalid_png_and_provider_errors_propagate(tmp_path):
    def fail(_request):
        raise TimeoutError("upstream")

    for transport, error in ((lambda _: b"bad png", TextureValidationError),
                             (fail, TextureProviderError)):
        with pytest.raises(error):
            MaterialEngine().generate_with_stable_diffusion(
                "rough metal", tmp_path / "mesh.obj", RemoteStableDiffusionProvider(transport),
            )


@pytest.mark.parametrize("remote", [False, True])
def test_pbr_durable_job_and_embedded_provenance(tmp_path, monkeypatch, remote):
    monkeypatch.setattr(main, "generation_jobs", GenerationJobs(1, 1, 4, path=tmp_path / "jobs.db"))
    monkeypatch.setattr(main, "GLB_EXPORT_DIR", tmp_path / "exports")
    calls = []

    def transport(_self, request):
        assert request.prompt.endswith("polished copper")
        assert request.mesh_path.read_text() == OBJ
        png = MaterialEngine().generate("generic test color", width=13, height=9).base_color
        calls.append(png)
        return png

    monkeypatch.setattr(StableDiffusionHTTPTransport, "__call__", transport)
    for key, value in {"BASE_URL": "https://sd.example.test", "USERNAME": "test",
                       "PASSWORD": "test", "MODEL": "test"}.items():
        monkeypatch.setenv(f"SD_{key}", value)
    with TestClient(main.app) as client:
        response = client.post("/generation/texture/jobs", json={
            "prompt": "polished copper", "obj_source": OBJ, "pbr": True,
            "provider": "stable-diffusion" if remote else "demo",
        })
        assert response.status_code == 202
        url = response.json()["status_url"]
        deadline = monotonic() + 5
        while monotonic() < deadline:
            status = client.get(url).json()
            if status["status"] in ("succeeded", "failed"):
                break
            sleep(.01)
        assert status["status"] == "succeeded", status
        result = status["result"]
        assert result["provider"] == ("remote-stable-diffusion" if remote else "procedural-pbr")
        assert result["is_demo"] is (not remote)
        material, embedded = glb_material(client.get(result["download_url"]).content)
    assert material["extras"]["polygenMapSources"] == {
        "baseColor": "stable-diffusion" if remote else "procedural",
        "roughness": "procedural", "metalness": "procedural", "normal": "procedural",
    }
    pbr = material["pbrMetallicRoughness"]
    assert pbr["metallicFactor"] == pbr["roughnessFactor"] == 1
    assert len(calls) == int(remote)
    width, height = (13, 9) if remote else (512, 512)
    expected = MaterialEngine().generate("polished copper", width=width, height=height)
    assert embedded == {
        "baseColorTexture": calls[0] if remote else expected.base_color,
        "metallicRoughnessTexture": expected.metallic_roughness,
        "normalTexture": expected.normal,
    }


def test_decimation_then_uv_and_pbr_export(tmp_path):
    source = trimesh.creation.icosphere(subdivisions=2)
    simplified = decimate_mesh(source, target_triangles=240, max_deviation_fraction=.1)
    assert len(simplified.mesh.faces) < len(source.faces)
    obj = simplified.mesh.export(file_type="obj").encode("ascii")
    provider = DeterministicTestProvider()
    job_id = "b" * 32
    name = generate_textured_asset(obj, "polished ceramic", provider, tmp_path, job_id, pbr=True)
    material, _ = glb_material((tmp_path / name).read_bytes())
    assert material["extras"]["polygenMapSources"]["normal"] == "procedural"
    assert generate_textured_asset(b"invalid retry", "polished ceramic", provider, tmp_path,
                                   job_id, pbr=True) == name
