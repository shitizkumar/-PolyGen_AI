"""Package cloud notebook source files with no local model or account data."""

from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = ("cloud", "backend", "export_engine", "mesh_processing", "texture_engine")
EXTRA = ("polygen_core.py", "scripts/evaluate_reconstruction.py")


def main():
    destination = ROOT / "artifacts" / "polygen-cloud-source.zip"
    files = [ROOT / name for name in EXTRA]
    for folder in FOLDERS:
        files.extend(sorted((ROOT / folder).glob("*.py")))
    files.extend((ROOT / "cloud" / name for name in ("requirements.txt", "evaluate_triposr.ipynb")))
    with ZipFile(destination, "w", compression=ZIP_DEFLATED) as bundle:
        for path in files:
            bundle.write(path, path.relative_to(ROOT).as_posix())
    print(destination)


if __name__ == "__main__":
    main()
