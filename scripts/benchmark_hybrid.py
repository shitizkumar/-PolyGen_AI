"""Measure constrained hybrid reconstruction on labeled synthetic references."""

from argparse import ArgumentParser
from dataclasses import dataclass
from tempfile import TemporaryDirectory
from pathlib import Path
from time import perf_counter
from statistics import median, quantiles
import json
import os

import numpy as np
import trimesh

from native_engine.engine import NativeProvider, GenerationSpec
from native_engine.hybrid_cache import publish
from native_engine.hybrid_image import Reference, VIEW_SIZE, encode
from native_engine.hybrid_projection import Camera
from scripts.benchmark_load import peak_rss

Y,X = np.mgrid[-64:64,-64:64]


@dataclass(frozen=True)
class Case:
    name: str
    views: dict
    method: str
    accepted: bool = True
    preset: str | None = None


def photo(mask, palette=0):
    image = np.full((*mask.shape,3),240,dtype=np.uint8)
    hue = (np.indices(mask.shape)[1] + palette * 19) % 125
    row = np.indices(mask.shape)[0]
    image[mask] = np.column_stack((58+hue[mask], 42+row[mask], 50+(hue[mask]*2)%143))
    return encode(image)


def polygon(points):
    points = np.asarray(points)
    # All fixtures supplied here are convex with counterclockwise point order.
    inside = np.ones(X.shape,bool)
    for a,b in zip(points,np.roll(points,-1,axis=0),strict=True):
        inside &= (b[0]-a[0])*(Y-a[1])-(b[1]-a[1])*(X-a[0]) >= 0
    return inside


def profile(radius):
    vertical = (Y+41)/82
    return (vertical >= 0) & (vertical <= 1) & (abs(X) <= radius(np.clip(vertical,0,1)))


def native_reference(identifier, orientations):
    parts = NativeProvider().generate(GenerationSpec(identifier)).parts
    mesh = trimesh.util.concatenate(parts)
    dummy = Reference(np.zeros((VIEW_SIZE,VIEW_SIZE,3),np.uint8), np.zeros(X.shape,bool),1)
    return {orientation:photo(Camera(mesh,orientation,dummy,lambda:None).mask,i)
            for i,orientation in enumerate(orientations)}


def cases():
    drawings = [
        ("square tile", (abs(X)<35)&(abs(Y)<35)),
        ("rectangular panel", (abs(X)<43)&(abs(Y)<28)),
        ("diamond plaque", abs(X)+abs(Y)<50),
        ("triangle sign", polygon([(-42,31),(0,-43),(42,31)])),
        ("trapezoid block", polygon([(-44,-30),(44,-30),(26,31),(-26,31)])),
        ("hexagonal token", polygon([(-42,0),(-22,-36),(22,-36),(42,0),(22,36),(-22,36)])),
        ("octagonal emblem", polygon([(-31,-43),(31,-43),(43,-31),(43,31),(31,43),(-31,43),(-43,31),(-43,-31)])),
        ("oval badge", (X/42)**2+(Y/31)**2<1),
    ]
    for index,(name,mask) in enumerate(drawings):
        extra = {"back":photo(mask[:,::-1],index+1)} if index in (0,1) else {}
        if index in (0,1):
            extra["side"] = photo((abs(X)<19)&(abs(Y)<(35 if index==0 else 28)),6)
        yield Case(name,{"front":photo(mask,index),**extra},"extrusion")
    curves = [
        ("bottle",lambda t: np.where(t<.25,13,30)),
        ("pear",lambda t: 10+26*np.sin(np.pi*t)**2*t**.5),
        ("vase",lambda t: 10+20*np.sin(np.pi*t)**2),
        ("cone",lambda t: 4+31*t),
        ("spindle",lambda t: 8+26*np.sin(np.pi*t)),
        ("bulb",lambda t: 8+29*np.sin(np.pi*t)**1.5),
    ]
    for index,(name,curve) in enumerate(curves):
        mask = profile(curve)
        extra = {"side":photo(mask,8)} if index in (2,4) else {}
        yield Case(name,{"front":photo(mask,index+2),**extra},"rotational")
    for name,identifier in (("wooden stool","native-stool-1"),("utility pickup","pickup"),
                            ("camp lantern","lantern"),("club armchair","armchair")):
        yield Case(name,native_reference(identifier,("front","side")),"preset",True,identifier)

    ring = (X*X+Y*Y<42**2)&(X*X+Y*Y>22**2)
    yield Case("ring with a large hole",{"front":photo(ring)},"auto",False)
    disconnected = ((X+25)**2+Y**2<16**2)|((X-25)**2+Y**2<16**2)
    yield Case("two separated spheres",{"front":photo(disconnected)},"auto",False)
    yield Case("cropped foreground",{"front":photo((X<-18)&(abs(Y)<42))},"auto",False)
    yield Case("misaligned front and back",{"front":photo(drawings[0][1]),"back":photo(ring)},"extrusion",False)
    yield Case("lopsided profile",{"front":photo(polygon([(-10,-40),(25,-33),(42,35),(-42,35)]))},"rotational",False)
    unseen = np.repeat(np.asarray([[[145,145,145]]],np.uint8),128,axis=0).repeat(128,axis=1)
    yield Case("missing foreground",{"front":encode(unseen)},"auto",False)


def summarise(values):
    return {"median":round(median(values),4),"p95":round(quantiles(values,n=100)[94],4)}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--examples",type=Path,help="Optional local folder of public TripoSR example images")
    options = parser.parse_args()
    timings, hits, outcomes, matched = [], [], [], 0
    examples = []
    with TemporaryDirectory(prefix="polygen-hybrid-bench-") as folder:
        root = Path(folder)
        for i,case in enumerate(cases()):
            start = perf_counter()
            try:
                after,_,report,_ = publish(case.views,case.method,case.preset,"ceramic",None,None,None,
                                           root,f"{i*2:032x}",lambda:None)
            except ValueError as exc:
                matched += not case.accepted
                outcomes.append({"subject":case.name,"expected":case.accepted,"error":str(exc),
                                 "latency_ms":round((perf_counter()-start)*1000,2)})
                continue
            elapsed = (perf_counter()-start)*1000
            start = perf_counter()
            cached,_,_,hit = publish(case.views,case.method,case.preset,"ceramic",None,None,None,
                                      root,f"{i*2+1:032x}",lambda:None)
            if hit and (root / after).samefile(root / cached):
                hits.append((perf_counter()-start)*1000)
            timings.append(elapsed)
            matched += case.accepted
            outcomes.append({"subject":case.name,"expected":case.accepted,"latency_ms":round(elapsed,2),**report})
        if options.examples:
            for i,name in enumerate(("chair.png","flamingo.png","horse.png","robot.png"),100):
                started = perf_counter()
                data = (options.examples / name).read_bytes()
                try:
                    _,_,report,_ = publish({"front":data},"auto",None,"ceramic",None,None,None,
                                           root,f"{i:032x}",lambda:None)
                except ValueError as exc:
                    report = {"error":str(exc)}
                examples.append({"subject":name,"latency_ms":round((perf_counter()-started)*1000,2),**report})
    success = [row for row in outcomes if "after" in row]
    keys = ("ssim","silhouette_iou","colour_similarity")
    scores = {phase:{metric:round(median(view[metric] for row in success for view in row[phase].values()),4)
                    for metric in keys} for phase in ("before","after")}
    rejections = len(outcomes)-len(success)
    summary = {"objects":len(outcomes),"matched_expected_accept_or_reject":matched,
               "accepted":len(success),"rejected":rejections,"failure_rate":round(rejections/len(outcomes),4),
               "false_accepts":sum(not row["expected"] for row in success),
               "false_rejects":sum(row["expected"] for row in outcomes if "error" in row),
               "cold_ms":summarise(timings),"cache_hits":len(hits),"warm_ms":summarise(hits),
               "peak_process_rss_mib":peak_rss(os.getpid()),"median_quality":scores,"cases":outcomes,
               "public_examples":examples}
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    main()
