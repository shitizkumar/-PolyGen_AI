from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import struct
from time import monotonic, sleep
import zlib

from fastapi.testclient import TestClient
import numpy as np
import pytest

from backend import main
from native_engine.composition import compose, overlaps
from native_engine.composition_cache import fingerprint, publish
from native_engine.engine import GenerationBudget
from native_engine.prompt import UnsupportedPrompt, parse_prompt


def test_catalog_names_and_component_synonyms():
    plan = parse_prompt(
        "Please build a small oak bookshelf beside a blue metal ball rotated 45 degrees.",
        seed=12,
    )
    assert [(part.asset_id, part.material, part.scale, part.yaw) for part in plan.objects] == [
        ("native-shelves-4", "wood", .65, 0), ("sphere", "metal", 1, 45),
    ]
    assert plan.relations == ("beside",)


@pytest.mark.parametrize("prompt", [
    "a hyperrealistic dragon", "a table with animated gears", "small large cone",
    "a table and a chair and a lamp and a box and a stone platform",
    "red blue box", "a beam 90 metres wide",
])
def test_unsupported_prompt_is_explicit(prompt):
    with pytest.raises(UnsupportedPrompt):
        parse_prompt(prompt)


def test_attachment_scaling_and_collision_correction():
    stacked = compose(parse_prompt("a ceramic lamp on a 2 m wide wooden platform"))
    lamp, platform = stacked.objects
    assert lamp.bounds[0, 1] == pytest.approx(platform.bounds[1, 1])
    assert platform.bounds[1, 0] - platform.bounds[0, 0] == pytest.approx(2)
    attached = compose(parse_prompt("steel panel attached to a wood post"))
    panel, post = attached.objects
    assert panel.bounds[0, 2] == pytest.approx(post.bounds[1, 2])
    scene = compose(parse_prompt("box beside platform right of box"))
    assert scene.corrections == 1
    assert all(not overlaps(a.bounds, b.bounds) for i, a in enumerate(scene.objects) for b in scene.objects[i+1:])
    with pytest.raises(UnsupportedPrompt, match="larger than"):
        compose(parse_prompt("large chair on a tiny platform"))

    beam = compose(parse_prompt("beam scaled 2x rotated 90 degrees")).objects[0]
    assert np.diff(beam.bounds, axis=0)[0] == pytest.approx([.48, .48, 3.2])


def test_seed_and_qem_are_deterministic():
    budget = GenerationBudget()
    first = parse_prompt("sphere beside box", seed=1, target_triangles=280)
    second = parse_prompt("sphere beside box", seed=2, target_triangles=280)
    assert fingerprint(first, budget) != fingerprint(second, budget)
    a, b, c = compose(first), compose(first), compose(second)
    assert sum(len(part.faces) for obj in a.objects for part in obj.parts) <= 280
    assert a.max_sampled_deviation_fraction < .01
    assert np.array_equal(a.objects[1].bounds, b.objects[1].bounds)
    a_offset = a.objects[1].bounds.mean(axis=0) - a.objects[0].bounds.mean(axis=0)
    c_offset = c.objects[1].bounds.mean(axis=0) - c.objects[0].bounds.mean(axis=0)
    assert a_offset[2] != pytest.approx(c_offset[2])


def test_same_color_components_have_distinct_pbr_profiles():
    result = compose(parse_prompt("blue metal sphere beside blue ceramic box"))
    mesh, maps = result.prepare()
    png = maps.metallic_roughness
    cursor = 8
    pixels = bytearray()
    while cursor < len(png):
        size, kind = struct.unpack_from(">I4s", png, cursor)
        if kind == b"IDAT":
            pixels.extend(png[cursor+8:cursor+8+size])
        cursor += size + 12
    row = np.frombuffer(zlib.decompress(pixels), dtype=np.uint8)[:1+maps.width*3]
    # Existing encoder uses a PNG Sub filter.
    channels = np.add.accumulate(row[1:].reshape(-1, 3), axis=0).astype(np.uint8)
    assert channels[maps.width//4, 2] == 255
    assert channels[3*maps.width//4, 2] == 0
    assert channels[maps.width//4, 1] != channels[3*maps.width//4, 1]
    assert mesh.visual.uv.min() > 0 and mesh.visual.uv.max() < 1


def test_persistent_cache_and_concurrent_publication(tmp_path):
    plan = parse_prompt("red beam beside blue box")
    budget = GenerationBudget()
    identifiers = [f"{i:032x}" for i in range(3)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        outputs = list(pool.map(lambda identifier: publish(plan, budget, tmp_path, identifier), identifiers[:2]))
    cached, hit = publish(plan, budget, tmp_path, identifiers[2])
    assert hit
    assert all((tmp_path / cached).read_bytes() == (tmp_path / name).read_bytes() for name, _ in outputs)
    assert len(list((tmp_path / ".composition-cache").glob("*.glb"))) == 1


def test_durable_composition_route_reports_errors_and_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "GLB_EXPORT_DIR", tmp_path)
    route = "/generation/text/native/jobs"
    with TestClient(main.app) as client:
        rejected = client.post(route, json={"prompt": "a dragon with real fur"})
        assert rejected.status_code == 422
        assert "Unknown object" in rejected.json()["detail"]
        for expected in (False, True):
            accepted = client.post(route, json={"prompt": "a steel lamp on a table", "seed": 10})
            assert accepted.status_code == 202
            deadline = monotonic() + 10
            while monotonic() < deadline:
                status = client.get(accepted.json()["status_url"]).json()
                if status["status"] in {"succeeded", "failed"}:
                    break
                sleep(.02)
            assert status["status"] == "succeeded", status
            result = status["result"]
            assert result["provider"] == "Native composition"
            assert result["cache_hit"] is expected
            glb = client.get(result["preview_url"]).content
            assert glb[:4] == b"glTF"
            document = json.loads(glb[20:20+int.from_bytes(glb[12:16], "little")])
            assert len(document["images"]) == 3
