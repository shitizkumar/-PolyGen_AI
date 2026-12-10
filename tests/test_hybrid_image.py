import base64
import json
from pathlib import Path
from time import monotonic, sleep

from fastapi.testclient import TestClient
import numpy as np
import pytest
import trimesh

from backend import main
from native_engine.hybrid import run, cameras_for
from native_engine.hybrid_cache import publish
from native_engine.hybrid_glb import SourceGlb
from native_engine.hybrid_image import decode, encode, extract
from native_engine.hybrid_projection import bake
from scripts.benchmark_hybrid import photo, X, Y


def fixture():
    return photo((abs(X)<32)&(abs(Y)<35))


def test_png_read_and_foreground_bounds():
    data = fixture()
    pixels = decode(data)
    assert pixels.shape == (128,128,3)
    assert np.array_equal(decode(encode(pixels)), pixels)
    assert extract(data).aspect == pytest.approx(63/69)
    rgba = np.dstack((pixels, np.where((pixels == 240).all(axis=2), 0,255))).astype(np.uint8)
    assert np.array_equal(decode(encode(rgba)), rgba)
    assert extract(encode(rgba)).aspect == extract(data).aspect


@pytest.mark.parametrize("mask", [
    (X<-20)&(abs(Y)<35),
    ((X-24)**2+Y**2<12**2) | ((X+24)**2+Y**2<12**2),
    (X**2+Y**2<45**2)&(X**2+Y**2>25**2),
])
def test_invalid_foregrounds_and_unsupported_solids(mask):
    with pytest.raises(ValueError):
        run({"front":photo(mask)},"extrusion",None,"wood")


def test_extrusion_vertices_camera_and_texture_quality():
    views = {"front":fixture(),"back":photo((abs(X)<32)&(abs(Y)<35),8),
             "side":photo((abs(X)<18)&(abs(Y)<35),2)}
    mesh,before,after,report = run(views,"extrusion",None,"ceramic")
    assert mesh.extents[2] / mesh.extents[1] == pytest.approx(35/69)
    assert set(report["after"]) == set(views)
    assert all(view["silhouette_iou"] > .9 for view in report["after"].values())
    assert report["after"]["front"]["colour_similarity"] > report["before"]["front"]["colour_similarity"]
    assert before.base_color != after.base_color
    assert before.normal == after.normal
    assert (mesh.area_faces > 0).all()


def test_unseen_uv_texels_and_glb_data_maps_are_preserved(tmp_path):
    reference = fixture()
    name,_,_,_ = publish({"front":reference},"extrusion",None,"ceramic",None,None,None,
                         tmp_path,"1"*32,lambda:None)
    original_path = tmp_path / name
    original = SourceGlb(original_path.read_bytes(), lambda:None)
    refs = {"front":extract(reference)}
    cameras = cameras_for(original.mesh,refs,lambda:None)
    expected,painted,_ = bake(original.mesh,cameras,refs,original.original,lambda:None)
    mesh,before,after,report = run({"front":reference},"auto",None,"metal",original_path)
    result = SourceGlb(after,lambda:None)
    assert report["method"] == "refinement"
    assert before == original_path.read_bytes()
    assert np.array_equal(original.original[~painted],result.original[~painted])
    assert np.array_equal(expected,result.original)
    assert np.array_equal(original.mesh.vertices,mesh.vertices)
    assert result.binary.startswith(original.binary)
    old_material = original.tree["materials"][0]
    new_material = result.tree["materials"][0]
    assert old_material["normalTexture"] == new_material["normalTexture"]
    assert (old_material["pbrMetallicRoughness"]["metallicRoughnessTexture"]
            == new_material["pbrMetallicRoughness"]["metallicRoughnessTexture"])


def test_obj_refinement_preserves_source_atlas(tmp_path):
    mesh = trimesh.creation.box(extents=[.9,1,.5])
    # Write per-face triangle-chart UVs so the source does not share an atlas island.
    from mesh_processing.uv import generate_triangle_uvs
    mapped = generate_triangle_uvs(mesh)
    obj = tmp_path / "model.obj"
    obj.write_text(
        "".join(f"v {x} {y} {z}\n" for x,y,z in mapped.vertices) +
        "".join(f"vt {u} {v}\n" for u,v in mapped.visual.uv) +
        "".join("f " + " ".join(f"{i+1}/{i+1}" for i in face) + "\n" for face in mapped.faces),
        encoding="ascii",
    )
    atlas = np.full((128,128,3),(70,128,170),np.uint8)
    _,before,after,report = run({"front":fixture()},"auto",None,"ceramic",obj,encode(atlas))
    assert report["method"] == "refinement"
    original, painted = decode(before.base_color), decode(after.base_color)
    assert np.array_equal(original,atlas)
    assert 0 < np.count_nonzero((original!=painted).any(axis=2)) < atlas.shape[0]*atlas.shape[1]//2


def test_checkpoint_aborts_work(tmp_path):
    class Interrupted(Exception):
        pass

    def stop():
        raise Interrupted

    with pytest.raises(Interrupted):
        publish({"front":fixture()},"auto",None,"wood",None,None,None,tmp_path,"3"*32,stop)
    assert not list(tmp_path.glob("*.glb"))


def test_queued_hybrid_job_can_be_cancelled(monkeypatch,tmp_path):
    from backend.jobs import GenerationJobs

    monkeypatch.setattr(main,"generation_jobs",GenerationJobs(0,4,16,path=tmp_path / "queue.sqlite3"))
    with TestClient(main.app) as client:
        job = client.post("/generation/image/hybrid/jobs",json={"front":base64.b64encode(fixture()).decode()})
        assert job.status_code == 202
        assert client.delete(f"/generation/image/jobs/{job.json()['id']}").status_code == 202
        assert client.get(job.json()["status_url"]).json() == {"status":"cancelled"}


def test_hybrid_durable_job_and_cache(monkeypatch,tmp_path):
    monkeypatch.setattr(main,"GLB_EXPORT_DIR",tmp_path)
    payload = {"front":base64.b64encode(fixture()).decode(),"method":"extrusion"}
    route = "/generation/image/hybrid/jobs"
    with TestClient(main.app) as client:
        for hit in (False,True):
            job = client.post(route,json=payload)
            assert job.status_code == 202, job.text
            deadline = monotonic()+10
            while monotonic()<deadline:
                status = client.get(job.json()["status_url"]).json()
                if status["status"] in ("succeeded","failed"):
                    break
                sleep(.03)
            assert status["status"] == "succeeded", status
            result = status["result"]
            assert result["cache_hit"] is hit
            for url in (result["preview_url"],result["before_url"]):
                assert client.get(url).content.startswith(b"glTF")
