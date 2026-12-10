"""Run inside the operator's TripoSR environment, which supplies Pillow."""

from pathlib import Path
import runpy
import sys

from PIL import Image, ImageOps

root, weights, output, image = sys.argv[1:]
try:
    with Image.open(image, formats=("JPEG", "PNG", "WEBP")) as source:
        if source.width * source.height > 16_000_000 or getattr(source, "is_animated", False):
            sys.exit(3)
        source = ImageOps.exif_transpose(source).convert("RGBA")
        source.thumbnail((2048, 2048))
        normalized = str(Path(output) / "source.png")
        source.save(normalized)
except (OSError, ValueError, Image.DecompressionBombError):
    sys.exit(3)

script = str(Path(root) / "run.py")
sys.path.insert(0, root)
sys.argv = [script, normalized, "--pretrained-model-name-or-path", weights, "--output-dir", output,
            "--bake-texture", "--model-save-format", "obj", "--mc-resolution", "128",
            "--texture-resolution", "1024"]
runpy.run_path(script, run_name="__main__")
