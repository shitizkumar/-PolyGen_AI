"""Opt-in local text-to-3D provider."""

from importlib.util import find_spec
from pathlib import Path
import re
from threading import Lock

from backend.settings import settings
from generation_engine.text_to_3d import generate_mesh

OBJ_FILENAME = re.compile(r"[a-z0-9_]{1,40}_[0-9a-f]{8}\.obj")
_inference = Lock()


def availability() -> tuple[bool, str]:
    if not settings.text_to_3d:
        return False, "Model inference is not configured for this environment."
    if any(find_spec(package) is None for package in ("torch", "shap_e")):
        return False, "Install the optional PyTorch and Shap-E dependencies."
    return True, "Local Shap-E is configured. The first job initializes the model."


def generate(prompt: str, output_dir: Path) -> str:
    with _inference:
        return generate_mesh(prompt, output_dir).name
