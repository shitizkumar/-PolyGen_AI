"""Score baked reconstructions inside the provisioned Linux notebook runtime."""

import argparse
import base64
import json
import os
from pathlib import Path
import subprocess
import sys

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import numpy as np
from PIL import Image
import pyrender
import torch
from transformers import CLIPModel, CLIPProcessor
import trimesh

from export_engine.glb import export_prepared_glb
from mesh_processing import load_uv_mesh
from scripts.evaluate_reconstruction import score

CLIP = "openai/clip-vit-base-patch32"
SUBJECTS = ("chair", "hamburger", "teapot")
SIZE = 256
ANGLES = tuple(range(0, 360, 45))


def camera_pose(degrees):
    angle = np.deg2rad(degrees)
    eye = np.array([np.cos(angle), np.sin(angle), .20]) * 1.9
    backward = eye / np.linalg.norm(eye)
    right = np.cross([0, 0, 1], backward)
    right /= np.linalg.norm(right)
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack((right, np.cross(backward, right), backward))
    pose[:3, 3] = eye
    return pose


def views(path, destination, reference_mask):
    geometry = trimesh.load_scene(path, process=False)
    scene = pyrender.Scene.from_trimesh_scene(geometry, bg_color=[.5, .5, .5, 1])
    camera = scene.add(pyrender.PerspectiveCamera(yfov=np.deg2rad(40)), pose=camera_pose(0))
    renderer = pyrender.OffscreenRenderer(SIZE, SIZE)
    candidates = []
    try:
        for angle in ANGLES:
            scene.set_pose(camera, camera_pose(angle))
            color, depth = renderer.render(scene, flags=pyrender.RenderFlags.FLAT)
            mask = depth > 0
            if not mask.any():
                raise RuntimeError(f"Empty GLB render at {angle} degrees.")
            color = color[:, :, :3].copy()
            color[~mask] = 128
            Image.fromarray(color).save(destination / f"view_{angle:03}.png")
            Image.fromarray(mask).save(destination / f"mask_{angle:03}.png")
            iou = np.count_nonzero(mask & reference_mask) / np.count_nonzero(mask | reference_mask)
            candidates.append((iou, angle, color, mask))
    finally:
        renderer.delete()
    return max(candidates, key=lambda candidate: candidate[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if os.environ.get("POLYGEN_CLOUD_RUNTIME") != "1":
        parser.error("Use the provisioned cloud notebook.")
    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    for name in SUBJECTS:
        destination = args.output / name
        destination.mkdir(exist_ok=True)
        subprocess.run([
            sys.executable, "-m", "cloud.run_triposr", str(args.root.resolve()), str(args.weights.resolve()),
            str(destination.resolve()), str((args.root / "examples" / f"{name}.png").resolve()),
        ], env={**os.environ, "POLYGEN_CLOUD_EVALUATION": "1"}, check=True, timeout=300)
        baked = destination / "0"
        mesh = load_uv_mesh(baked / "mesh.obj", require_uv=True)
        asset = export_prepared_glb(mesh, baked / "texture.png", destination).glb_path
        (destination / "polygen-import.json").write_text(json.dumps({
            "obj": base64.b64encode((baked / "mesh.obj").read_bytes()).decode("ascii"),
            "texture": base64.b64encode((baked / "texture.png").read_bytes()).decode("ascii"),
        }))
        reference = Image.open(baked / "input.png").convert("RGB").resize((SIZE, SIZE))
        mask = np.asarray(Image.open(destination / "reference_mask.png").resize((SIZE, SIZE), Image.Resampling.NEAREST)) > 127
        _, angle, image, view_mask = views(asset, destination, mask)
        results.append((name, destination, mesh, reference, mask, angle, image, view_mask))

    # Load CLIP after the TripoSR subprocesses release their memory.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(CLIP).to(device).eval()
    processor = CLIPProcessor.from_pretrained(CLIP)
    report = {}
    for name, destination, mesh, reference, mask, angle, image, view_mask in results:
        inputs = processor(images=[reference, Image.fromarray(image)], return_tensors="pt")
        with torch.inference_mode():
            features = model.get_image_features(pixel_values=inputs.pixel_values.to(device)).cpu().numpy()
        metrics = score(np.asarray(reference) / 255.0, image / 255.0, mask, view_mask, embeddings=features)
        report[name] = {**json.loads((destination / "metrics.json").read_text()), **metrics,
                        "reference_alignment": "maximum silhouette IoU of eight fixed yaw views",
                        "selected_yaw_deg": angle, "triangles": len(mesh.faces),
                        "bounds_extents": mesh.extents.tolist(), "verified_render_yaws": ANGLES}
    (args.output / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
