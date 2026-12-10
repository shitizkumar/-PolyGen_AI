"""Benchmark offline composition against authored intent labels."""

import json
import os
from pathlib import Path
from statistics import median, quantiles
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from native_engine.composition import compose, overlaps
from native_engine.composition_cache import publish
from native_engine.engine import GenerationBudget
from native_engine.prompt import UnsupportedPrompt, parse_prompt
from scripts.benchmark_load import peak_rss

# Intended object identifiers and normalized relations are hand-labeled.
CASES = [
    ("a red wooden chair", "chair", ""),
    ("create a blue metal sphere", "sphere", ""),
    ("a white ceramic planter", "native-pot-3", ""),
    ("large steel desktop lamp", None, ""),
    ("tiny orange cone", "cone", ""),
    ("make a gray stone lighthouse", "lighthouse", ""),
    ("a green cactus", "cactus", ""),
    ("a purple mushroom", "mushroom", ""),
    ("a white helicopter", "helicopter", ""),
    ("a blue pickup truck", "pickup", ""),
    ("a copper robot with chrome claws", None, ""),
    ("a 2 metres wide writing desk", "native-desk-1", ""),
    ("a cedar dragon", None, ""),
    ("a 1.5 m tall plastic post", "post", ""),
    ("a small wooden box", "box", ""),
    ("a blue park slat bench rotated 90 degrees", "native-bench-5", ""),
    ("a pink studio planter", "native-pot-3", ""),
    ("a stone citadel lookout", "native-tower-5", ""),
    ("a red cargo barrel", "native-barrel-5", ""),
    ("a white octagon gazebo", "native-pavilion-5", ""),
    ("a tapered temple altar", "native-altar-5", ""),
    ("a flared patio urn", "native-pot-4", ""),
    ("a black fort portcullis", "native-gate-4", ""),
    ("a tiny green grove crown", "native-tree-5", ""),
    ("a landscape with a mountain and a waterfall", None, ""),
    ("a large armchair right of a bookshelf", "armchair native-shelves-4", "right"),
    ("a yellow lamp on a wooden table", "lamp table", "on"),
    ("a wood platform with a blue ceramic pot", "platform native-pot-2", "supports"),
    ("a steel sphere beside a red cone", "sphere cone", "beside"),
    ("a white gate in front of a cabin", "native-gate-1 cabin", "front"),
    ("a pine tree behind a blue crate", "pine crate", "behind"),
    ("a lamp under a wooden beam", "lamp beam", "under"),
    ("a box beneath a small sphere", "box sphere", "under"),
    ("a panel attached to a post", "panel post", "attached"),
    ("blue ceramic pot left of a red metal barrel", "native-pot-2 native-barrel-3", "left"),
    ("a chair next to a desk and a bookshelf", "chair native-desk-1 native-shelves-4", "beside beside"),
    ("a teapot on an elephant", None, ""),
    ("a #1133ee sphere atop a wooden platform", "sphere platform", "on"),
    ("a ball rotated -45 degrees beside a cone", "sphere cone", "beside"),
    ("a platform scaled 1.5x with a yellow lamp", "platform lamp", "supports"),
    ("a sailor on a submarine", None, ""),
    ("a table with a lamp and a pillar", "table lamp post", "supports beside"),
    ("a chair with wheels", None, ""),
    ("a red plank and a blue rectangle", None, ""),
    ("a pillar beside a platform left of a beam", "post platform beam", "beside left"),
    ("a white plastic shelf on a tan wood platform", "shelf platform", "on"),
    ("a stone platform with a red box with a small blue cone", "platform box cone", "supports supports"),
    ("a silver spacecraft with animated engines", None, ""),
    ("a stone boulder pair right of a yellow rescue helicopter", "native-rocks-2 helicopter", "right"),
    ("a white club armchair left of a dark bedside shelf", None, ""),
    ("a concrete lighthouse made of translucent glass", None, ""),
    ("a red wooden stool and a blue wooden stool", "native-stool-1 native-stool-1", "beside"),
    ("a 1 m deep vegetable garden", None, ""),
    ("a blue table with a white sphere scaled 3x", "table sphere", "supports"),
    ("a large crate atop a tiny box", None, ""),
    ("a black panel attached to a green gate and a steel cylinder", "panel native-gate-1 cylinder", "attached beside"),
    ("a green aloe pot on a red harbor walkway", None, ""),
    ("a flared red supply ship", None, ""),
    ("a matte red plane", None, ""),
    ("a stone garden footbridge beside a copper kettle", None, ""),
    ("a box beside a platform right of a box", "box platform box", "beside right"),
    ("a steel wheel attached to a white panel", "wheel panel", "attached"),
]
APPEARANCE_CHECKS = {
    0: (0, ("#c44d40", "wood")), 1: (0, ("#406bb0", "metal")),
    2: (0, ("#ebe9df", "ceramic")), 7: (0, ("#8264ad", "wood")),
}


def measurements(values):
    return {"median": round(median(values), 3), "p95": round(quantiles(values, n=100)[94], 3)}


def placement_matches(scene, relations):
    for a, b, relation in zip(scene.objects, scene.objects[1:], relations):
        low_a, high_a = a.bounds
        low_b, high_b = b.bounds
        paired = {
            "beside": (high_a[0], low_b[0]), "left": (high_a[0], low_b[0]),
            "right": (high_b[0], low_a[0]), "front": (high_b[2], low_a[2]),
            "behind": (high_a[2], low_b[2]), "attached": (high_b[2], low_a[2]),
            "on": (high_b[1], low_a[1]), "supports": (high_a[1], low_b[1]),
            "under": (high_a[1], low_b[1]), "above": (high_b[1], low_a[1]),
        }[relation]
        if relation in ("attached", "on", "supports"):
            if not np.isclose(*paired, atol=1e-7):
                return False
        elif paired[0] >= paired[1]:
            return False
    return True


def main():
    correct = valid = hits = rejected = corrections = 0
    cold, warm, parse_times, issues = [], [], [], []
    budget = GenerationBudget()
    with TemporaryDirectory(prefix="polygen-composition-") as folder:
        path = Path(folder)
        for index, (text, expected, relations) in enumerate(CASES):
            try:
                start = perf_counter()
                plan = parse_prompt(text, seed=47)
                parse_times.append((perf_counter()-start)*1000)
                start = perf_counter()
                name, miss = publish(plan, budget, path, f"{2*index:032x}")
                duration = (perf_counter()-start)*1000
            except UnsupportedPrompt as exc:
                if expected is None:
                    correct += 1
                    rejected += 1
                else:
                    issues.append({"prompt": text, "error": str(exc)})
                continue
            cold.append(duration)
            start = perf_counter()
            cached, hit = publish(plan, budget, path, f"{2*index+1:032x}")
            warm.append((perf_counter()-start)*1000)
            hits += bool(hit and not miss and (path / name).samefile(path / cached))
            scene = compose(plan, budget)
            geometry_ok = all(part.is_volume for item in scene.objects for part in item.parts)
            clear = all(not overlaps(a.bounds, b.bounds) for i, a in enumerate(scene.objects) for b in scene.objects[i+1:])
            valid += geometry_ok and clear
            corrections += scene.corrections
            styles_ok = True
            if index in APPEARANCE_CHECKS:
                subject, style = APPEARANCE_CHECKS[index]
                styles_ok = set(scene.objects[subject].appearances) == {style}
            if (" ".join(subject.asset_id for subject in plan.objects) == expected and
                    " ".join(plan.relations) == relations and placement_matches(scene, plan.relations) and styles_ok):
                correct += 1
            else:
                issues.append({"prompt": text, "predicted": [subject.asset_id for subject in plan.objects]})
    print(json.dumps({
        "prompts": len(CASES), "intent_matches": correct, "expected_rejections_matched": rejected,
        "valid_exports": valid, "successful_exports": len(cold), "aabb_corrections": corrections,
        "verified_cache_hits": hits, "parse_ms": measurements(parse_times),
        "cold_ms": measurements(cold), "warm_ms": measurements(warm),
        "peak_rss_mib": peak_rss(os.getpid()), "mismatches": issues,
    }, indent=2))
    if issues or valid != len(cold) or hits != len(cold):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
