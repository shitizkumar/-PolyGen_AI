"""Compatibility for retired OBJ generation routes and existing OBJ artifacts."""

from pathlib import Path
import re

OBJ_FILENAME = re.compile(r"[a-z0-9_]{1,40}_[0-9a-f]{8}\.obj")


def availability() -> tuple[bool, str]:
    return False, "Legacy OBJ inference is unavailable. Use native text generation for GLB output."


def generate(prompt: str, output_dir: Path) -> str:
    raise RuntimeError(availability()[1])
