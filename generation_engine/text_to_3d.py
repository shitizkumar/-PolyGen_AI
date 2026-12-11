import re
from pathlib import Path
from uuid import uuid4

from mesh_processing.validation import validate_mesh_file as validate_mesh_file
from polygen_core import ARTIFACTS_DIR, normalize_prompt as normalize_prompt

def load_shap_e_models():
    """Retain the legacy decoder's injection point for compatibility."""
    raise RuntimeError("Local Shap-E model loading has been retired.")


def build_output_path(prompt: str, output_dir: Path = ARTIFACTS_DIR) -> Path:
    """Create a unique, filesystem-safe OBJ output path."""
    slug = re.sub(r"[^a-z0-9]+", "_", prompt.lower()).strip("_")
    slug = slug[:40] or "generated_asset"
    filename = f"{slug}_{uuid4().hex[:8]}.obj"
    return Path(output_dir) / filename


def generate_mesh(prompt: str, output_dir: Path = ARTIFACTS_DIR) -> Path:
    """Generate and validate a 3D mesh from text using OpenAI Shap-E."""
    prompt = normalize_prompt(prompt)

    models = load_shap_e_models()

    from shap_e.diffusion.sample import sample_latents
    from shap_e.util.notebooks import decode_latent_mesh

    latents = sample_latents(
        batch_size=1,
        model=models.text_model,
        diffusion=models.diffusion,
        guidance_scale=15.0,
        model_kwargs={"texts": [prompt]},
        progress=False,
        clip_denoised=True,
        use_fp16=models.device.type == "cuda",
        use_karras=True,
        karras_steps=64,
        sigma_min=1e-3,
        sigma_max=160,
        s_churn=0,
    )

    if len(latents) == 0:
        raise RuntimeError("Shap-E did not return a generated latent.")

    mesh = decode_latent_mesh(models.transmitter, latents[0]).tri_mesh()

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = build_output_path(prompt, output_dir)

    try:
        with output_path.open("w", encoding="utf-8") as output_file:
            mesh.write_obj(output_file)

        validate_mesh_file(output_path)

    except Exception:
        output_path.unlink(missing_ok=True)
        raise

    return output_path
