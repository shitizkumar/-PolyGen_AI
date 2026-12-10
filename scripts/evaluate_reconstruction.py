"""Score already-aligned reference and render arrays without extra dependencies."""

import argparse
import json
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def score(reference, render, reference_mask=None, render_mask=None, embeddings=None):
    reference, render = (np.asarray(image, dtype=np.float64) for image in (reference, render))
    if reference.shape != render.shape or reference.ndim not in (2, 3):
        raise ValueError("Reference and render must have matching HxW or HxWx3 shapes.")
    if reference.ndim == 3 and reference.shape[2] != 3:
        raise ValueError("Color images must have three RGB channels.")
    if min(reference.shape[:2]) < 7 or max(reference.shape[:2]) > 2048:
        raise ValueError("Image dimensions must be between 7 and 2048 pixels.")
    if not all(np.isfinite(image).all() and image.min() >= 0 and image.max() <= 1
               for image in (reference, render)):
        raise ValueError("Images must contain finite values in [0, 1].")

    def local_mean(image):
        # A separable 7x7 uniform window, with valid borders.
        rows = sliding_window_view(image, 7, axis=0).mean(axis=-1)
        return sliding_window_view(rows, 7, axis=1).mean(axis=-1)

    a, b = map(local_mean, (reference, render))
    var_a = np.maximum(local_mean(reference ** 2) - a ** 2, 0)
    var_b = np.maximum(local_mean(render ** 2) - b ** 2, 0)
    cov = local_mean(reference * render) - a * b
    ssim = ((2*a*b + .01**2)*(2*cov + .03**2))/((a*a + b*b + .01**2)*(var_a + var_b + .03**2))
    result = {"ssim": float(np.clip(ssim.mean(), -1, 1)), "silhouette_iou": None, "clip_cosine": None}
    if reference_mask is not None and render_mask is not None:
        masks = [np.asarray(mask) for mask in (reference_mask, render_mask)]
        if not all(mask.shape == reference.shape[:2] and np.isin(mask, [0, 1]).all() for mask in masks):
            raise ValueError("Masks must be binary and match the image size.")
        union = np.count_nonzero(np.logical_or(*masks))
        if union:
            result["silhouette_iou"] = np.count_nonzero(np.logical_and(*masks)) / union
    if embeddings is not None:
        vectors = np.asarray(embeddings, dtype=np.float64)
        if vectors.ndim != 2 or vectors.shape[0] != 2 or not np.isfinite(vectors).all():
            raise ValueError("Provide two finite CLIP image embeddings from the same model.")
        norms = np.linalg.norm(vectors, axis=1)
        if not np.isfinite(norms).all() or not (norms > 0).all():
            raise ValueError("Embeddings must have finite nonzero norms.")
        first, second = vectors / norms[:, None]
        result["clip_cosine"] = float(np.clip(np.dot(first, second), -1, 1))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="Aligned RGB or grayscale float .npy in [0, 1]")
    parser.add_argument("render", type=Path, help="Rendered RGB or grayscale float .npy in [0, 1]")
    parser.add_argument("--masks", type=Path, nargs=2, metavar=("REFERENCE", "RENDER"))
    parser.add_argument("--clip-embeddings", type=Path, help="Two image embeddings in a single 2xD .npy")
    args = parser.parse_args()
    masks = [np.load(path, allow_pickle=False) for path in args.masks] if args.masks else [None, None]
    embeddings = np.load(args.clip_embeddings, allow_pickle=False) if args.clip_embeddings else None
    result = score(np.load(args.reference, allow_pickle=False), np.load(args.render, allow_pickle=False),
                   *masks, embeddings=embeddings)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
