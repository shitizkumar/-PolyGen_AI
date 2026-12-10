import base64
from concurrent.futures import ThreadPoolExecutor
from time import monotonic,sleep

from fastapi.testclient import TestClient
from pydantic import SecretStr
import numpy as np
import pytest

from backend import main, remote_triposr
from backend.job_store import JobInput, JobStore
from backend.routing_store import RoutingLimit
from native_engine.hybrid_image import encode, extract
from scripts.benchmark_hybrid import photo,X,Y


def completed(client, response):
    assert response.status_code == 202, response.text
    deadline = monotonic()+15
    while monotonic() < deadline:
        state = client.get(response.json()["status_url"]).json()
        if state["status"] in ("succeeded","failed","cancelled"):
            return state
        sleep(.02)
    pytest.fail("Routed job did not finish.")


def test_offline_routing_reuses_result_and_rejects_unknown(monkeypatch,tmp_path):
    monkeypatch.setattr(main,"GLB_EXPORT_DIR",tmp_path)
    def forbidden(*_args,**_kwargs):
        pytest.fail("Offline routing must not call a remote worker.")
    monkeypatch.setattr(remote_triposr,"request",forbidden)
    with TestClient(main.app) as client:
        route = "/generation/router/jobs"
        body = {"text":{"prompt":"a red metal chair"}}
        first = completed(client,client.post(route,json=body))
        assert first["result"]["engine"] == "native"
        second = completed(client,client.post(route,json=body))
        assert second["result"]["filename"] == first["result"]["filename"]
        assert second["result"]["cache_hit"]
        combination = completed(client,client.post(route,json={"text":{"prompt":"a steel lamp on a table"}}))
        assert combination["result"]["engine"] == "composition"
        unsupported = completed(client,client.post(route,json={"text":{"prompt":"a flying unicorn"}}))
        assert unsupported["error"]["status_code"] == 422
        assert client.get("/generation/router/usage").json()["api_calls"] == 0


def test_dedup_and_generation_quota_are_atomic(tmp_path):
    store = JobStore(tmp_path / "jobs.sqlite3",20,20,10,2)
    store.initialize()
    request = JobInput("routed-native","fixture")
    def submit(_):
        return store.enqueue_routed(request,"alice","same",1,"native")
    with ThreadPoolExecutor(max_workers=8) as workers:
        outcomes = list(workers.map(submit,range(12)))
    assert len({identifier for identifier,_ in outcomes}) == 1
    assert sum(duplicate for _,duplicate in outcomes) == 11
    with pytest.raises(RoutingLimit,match="generation quota"):
        store.enqueue_routed(request,"alice","different",1,"native")
    assert store.enqueue_routed(request,"bob","different",1,"native")[1] is False


def test_budget_reservations_and_expired_claim_accounting(tmp_path):
    store = JobStore(tmp_path / "jobs.sqlite3",22,22,10,3)
    store.initialize()
    claims = []
    for _ in range(12):
        store.enqueue(JobInput("image-remote","fixture"))
        claims.append(store.claim())
    def reserve(claim):
        try:
            return claim,store.reserve(claim,"owner","remote-triposr",100,300,10)
        except RoutingLimit:
            return claim,None
    with ThreadPoolExecutor(max_workers=6) as workers:
        reserved = [pair for pair in workers.map(reserve,claims) if pair[1]]
    assert len(reserved) == 3
    assert store.usage("owner",100)["reserved_paise"] == 300
    first,key = reserved[0]
    store.record_send(first,key,"PUT")
    assert store.cancel_remote_image(first.id)
    assert store.usage("owner",100)["spent_paise"] == 100
    second,key = reserved[1]
    assert store.cancel_remote_image(second.id)
    assert store.usage("owner",100)["reserved_paise"] == 100
    third,key = reserved[2]
    store.record_send(third,key,"PUT")
    # Recovery receives a new claim token. Its dispatch reserves and charges
    # separately while the interrupted attempt remains charged.
    with store._database() as db:
        db.execute("UPDATE jobs SET expires=0 WHERE id=?",(third.id,))
    retry = store.claim()
    assert retry.id == third.id and retry.token != third.token
    key = store.reserve(retry,"owner","remote-triposr",100,300,10)
    store.record_send(retry,key,"PUT")
    usage = store.usage("owner",100)
    assert usage["spent_paise"] == 300 and usage["remote_attempts"] == 3
    assert usage["api_calls"] == 3


def test_remote_fallback_consent_and_charge_without_network(monkeypatch,tmp_path):
    monkeypatch.setattr(main,"GLB_EXPORT_DIR",tmp_path)
    monkeypatch.setattr(main.settings,"remote_triposr_url","https://worker.hf.space")
    monkeypatch.setattr(main.settings,"remote_triposr_token",SecretStr("x"*32))
    monkeypatch.setattr(main.settings,"monthly_budget_paise",2000)
    calls = []
    ring = ((X*X+Y*Y)<42**2)&((X*X+Y*Y)>22**2)
    reference = photo(ring)
    def fixture(_config,_identifier,method,_deadline,_active,body=None):
        calls.append(method)
        if method == "GET":
            return {"status":"failed"}
        return {"status":"queued"}
    monkeypatch.setattr(remote_triposr,"request",fixture)
    with TestClient(main.app) as client:
        route = "/generation/router/jobs"
        body = {"image":{"front":base64.b64encode(reference).decode()}}
        result = completed(client,client.post(route,json=body))
        assert result["error"]["status_code"] == 422 and not calls
        body["remote_consent"] = True
        result = completed(client,client.post(route,json=body))
        assert result["error"]["status_code"] == 502
        assert calls == ["PUT","GET","DELETE"]
        blocked = completed(client,client.post(route,json=body))
        assert blocked["error"]["status_code"] == 402
        assert calls == ["PUT","GET","DELETE"]
        usage = client.get("/generation/router/usage").json()
        assert usage["spent_paise"] == 2000 and usage["api_calls"] == 3
        assert usage["remote_attempts"] == 1


def test_smooth_background_does_not_reduce_fit_requirements():
    y,x = np.mgrid[:100,:100]
    image = np.broadcast_to((140+x)[...,None],(100,100,3)).astype(np.uint8).copy()
    mask = (abs(x-50)<23)&(abs(y-48)<31)
    image[mask] = [70,48,46]
    reference = extract(encode(image))
    assert reference.aspect == pytest.approx(45/61)


def test_proxy_principal_isolation(monkeypatch,tmp_path):
    monkeypatch.setattr(main,"GLB_EXPORT_DIR",tmp_path)
    monkeypatch.setattr(main.settings,"auth_at_proxy",True)
    with TestClient(main.app) as client:
        alice = {"X-PolyGen-User":"alice"}
        bob = {"X-PolyGen-User":"bob"}
        job = client.post("/generation/router/jobs",headers=alice,json={"native":{"asset_id":"chair"}})
        assert job.status_code == 202
        assert client.get(job.json()["status_url"],headers=bob).status_code == 404
        assert client.delete(f"/generation/router/jobs/{job.json()['id']}",headers=bob).status_code == 409
        assert client.get("/generation/router/usage",headers=bob).json()["engines"] == []
