"""Run upstream TripoSR in the hosted worker, recording its resource use."""

import json
import os
from pathlib import Path
import resource
import runpy
import sys
from time import perf_counter

import moderngl
import numpy as np
import torch

create_context = moderngl.create_context


def egl_context(*args, **kwargs):
    kwargs.setdefault("backend", "egl")
    return create_context(*args, **kwargs)


def bake_colors(model, scene_code, atlas, resolution):
    positions = torch.as_tensor(atlas.reshape(-1, 4)[:, :3], device=scene_code.device)
    with torch.inference_mode():
        colors = model.renderer.query_triplane(model.decoder, positions, scene_code)["color"]
    rgba = np.concatenate((colors.detach().cpu().numpy().reshape(-1, 3), atlas.reshape(-1, 4)[:, 3:]), axis=1)
    rgba[rgba[:, 3] == 0] = 0
    return rgba.reshape(resolution, resolution, 4)


def reference_mask(resize, output):
    def save_mask(image, ratio):
        resized = resize(image, ratio)
        resized.getchannel("A").save(output / "reference_mask.png")
        return resized
    return save_mask


def main():
    if os.environ.get("POLYGEN_CLOUD_RUNTIME") != "1":
        raise RuntimeError("This entry point is for the provisioned hosted runtime.")
    root, weights, output, photo = map(Path, sys.argv[1:])
    sys.path.insert(0, str(root))
    import tsr.bake_texture as baking
    import tsr.utils as utils

    moderngl.create_context = egl_context
    baking.positions_to_colors = bake_colors
    if os.environ.get("POLYGEN_CLOUD_EVALUATION") == "1":
        utils.resize_foreground = reference_mask(utils.resize_foreground, output)
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    sys.argv = [str(Path(__file__).resolve().parents[1] / "backend" / "triposr_runner.py"),
                str(root), str(weights), str(output), str(photo)]
    runpy.run_path(sys.argv[0], run_name="__main__")
    if cuda:
        torch.cuda.synchronize()
    (output / "metrics.json").write_text(json.dumps({
        "inference_and_baking_seconds": perf_counter() - started,
        "peak_process_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "peak_torch_reserved_vram_mib": torch.cuda.max_memory_reserved() / 1024**2 if cuda else None,
        "device": torch.cuda.get_device_name() if cuda else "cpu",
    }, indent=2))


if __name__ == "__main__":
    main()
