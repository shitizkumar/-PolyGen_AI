"""Exercise the actual routed HTTP/job path without any external calls."""

from argparse import ArgumentParser
import base64
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from statistics import median,quantiles
from tempfile import TemporaryDirectory
from time import perf_counter,sleep

from fastapi.testclient import TestClient

from backend import main,remote_triposr
from backend.jobs import GenerationJobs
from backend.job_store import JobInput,JobStore
from backend.routing_store import RoutingLimit
from native_engine.engine import catalog
from scripts.benchmark_hybrid import cases
from scripts.benchmark_load import peak_rss

ROUTE = "/generation/router/jobs"


def summary(values):
    return {"median":round(median(values),2),"p95":round(quantiles(values,n=100)[94],2)}


def references():
    for case in cases():
        payload = {name:base64.b64encode(data).decode() for name,data in case.views.items()}
        payload.update(method=case.method,preset=case.preset)
        yield case.name, {"image":payload}, "hybrid" if case.accepted else "unsupported"


def inputs(examples):
    items = [(name,{"native":{"asset_id":name}},"native") for name in list(catalog())[:18]]
    items.extend([
        ("material chair",{"text":{"prompt":"a blue steel chair"}},"native"),
        ("wooden colored desk",{"text":{"prompt":"a red oak writing desk"}},"native"),
        ("lamp on table",{"text":{"prompt":"a ceramic lamp on a wooden table"}},"composition"),
        ("sphere beside box",{"text":{"prompt":"a metal sphere beside a ceramic box"}},"composition"),
        ("unknown animal",{"text":{"prompt":"a two-headed dragon"}},"unsupported"),
        ("unknown detail",{"text":{"prompt":"a chair with animated wheels"}},"unsupported"),
    ])
    items.extend(references())
    if examples:
        for filename in ("chair.png","flamingo.png","horse.png","robot.png"):
            data = (examples / filename).read_bytes()
            items.append((filename,{"image":{"front":base64.b64encode(data).decode()}},"unsupported"))
    return items


def request(client, item, repeated=False):
    name,payload,expected = item
    started = perf_counter()
    submission = client.post(ROUTE,json=payload)
    submission.raise_for_status()
    endpoint = submission.json()["status_url"]
    while perf_counter()-started < 35:
        state = client.get(endpoint).json()
        if state["status"] in ("succeeded","failed","cancelled"):
            break
        sleep(.02)
    else:
        raise RuntimeError(f"Job timed out: {name}")
    result = state.get("result",{})
    actual = result.get("engine") or ("unsupported" if state.get("error",{}).get("status_code")==422 else "failure")
    return {"name":name,"expected":expected,"actual":actual,"repeat":repeated,
            "cache_hit":result.get("cache_hit",False),"quality":result.get("quality"),
            "latency_ms":round((perf_counter()-started)*1000,3)}


def concurrent_limits(root):
    store = JobStore(root / "limits.sqlite3",32,32,30,2)
    store.initialize()
    claims = []
    for _ in range(16):
        store.enqueue(JobInput("image-remote","simulated"))
        claims.append(store.claim())
    def dispatch(claim):
        try:
            reservation = store.reserve(claim,"benchmark-simulation","remote-triposr",2000,6000,16)
        except RoutingLimit:
            return False
        store.record_send(claim,reservation,"PUT")
        return True
    with ThreadPoolExecutor(max_workers=8) as workers:
        admitted = sum(workers.map(dispatch,claims))
    usage = store.usage("benchmark-simulation",2000)
    return {"requests":16,"allowed":admitted,"denied":16-admitted,
            "simulated_cap_paise":6000,"simulated_spend_paise":usage["spent_paise"]}


def main_benchmark():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--examples",type=Path,help="Folder containing the four already-local public example PNGs")
    args = parser.parse_args()
    def forbidden(*_a,**_kw):
        raise AssertionError("External calls are disabled in this benchmark.")
    remote_triposr.request = forbidden
    first = inputs(args.examples)
    repeated = (first * 3)[:60]
    with TemporaryDirectory(prefix="polygen-router-") as folder:
        root = Path(folder)
        main.GLB_EXPORT_DIR = root / "exports"
        main.generation_jobs = GenerationJobs(1,8,160,path=root / "jobs.sqlite3")
        with TestClient(main.app) as client:
            cold = [request(client,item) for item in first]
            warm = [request(client,item,True) for item in repeated]
            usage = client.get("/generation/router/usage").json()
        limits = concurrent_limits(root)
    results = cold + warm
    reconstruction = [item for item in cold if item["expected"]=="hybrid"]
    quality = [view for item in reconstruction if item["quality"] for view in item["quality"]["after"].values()]
    print(json.dumps({
        "routed_requests":len(results),"routing_matches":sum(item["expected"]==item["actual"] for item in results),
        "first_request_ms":summary([item["latency_ms"] for item in cold]),
        "cached_request_ms":summary([item["latency_ms"] for item in warm if item["cache_hit"]]),
        "repeat_requests":len(warm),"cache_hits":sum(item["cache_hit"] for item in results),
        "external_api_calls":usage["api_calls"],"requests_without_remote_dispatch":len(results)-usage["remote_attempts"],
        "spent_paise":usage["spent_paise"],"estimated_savings_paise":usage["estimated_savings_paise"],
        "budget_paise":usage["budget_paise"],"concurrency_test":limits,
        "supported_synthetic_images":len(reconstruction),
        "supported_synthetic_successes":sum(item["actual"]=="hybrid" for item in reconstruction),
        "median_image_quality":{key:round(median(view[key] for view in quality),4)
                                for key in ("silhouette_iou","ssim","colour_similarity")},
        "peak_process_rss_mib":peak_rss(os.getpid()),
        "real_references":[item for item in cold if item["name"].endswith(".png")],
        "mismatches":[item for item in results if item["expected"]!=item["actual"]],
    },indent=2))


if __name__ == "__main__":
    main_benchmark()
