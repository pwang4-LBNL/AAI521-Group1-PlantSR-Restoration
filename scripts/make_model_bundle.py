"""Pack the four fine-tuned models into one PlantSR_models.zip for the team Google Drive.

    python scripts/make_model_bundle.py            # uses what scripts/install_checkpoints.py installed

Layout (read by `install_checkpoints.py --bundle` / `--download-bundle`):
  PlantSR_models/denoise/{best.pth,LICENSE.txt}, colorize/{best.pth,LICENSE.txt},
  super_resolution/plantsr_sr/{weights,manifest.json,*.py}, inpainting/lora/, LICENSES.md, SHA256SUMS.txt
Upload the ZIP to Drive, share it as "Anyone with the link", then set BUNDLE_DRIVE_ID in
scripts/install_checkpoints.py.
"""
from __future__ import annotations

import argparse
import hashlib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ROOT / "PlantSR_models.zip")
    args = parser.parse_args()

    files: dict[str, Path] = {
        "denoise/best.pth": ROOT / "checkpoints/denoise/best.pth",
        "colorize/best.pth": ROOT / "checkpoints/colorize/best.pth",
        "LICENSES.md": ROOT / "docs/model_licenses.md",
        "denoise/LICENSE.txt": ROOT / "docs/licenses/Restormer_LICENSE.txt",
        "colorize/LICENSE.txt": ROOT / "docs/licenses/DDColor_LICENSE.txt",
    }
    for path in sorted((ROOT / "plantsr_sr").rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            files[f"super_resolution/{path.relative_to(ROOT).as_posix()}"] = path
    for path in sorted((ROOT / "checkpoints/inpaint/lora").glob("*")):
        files[f"inpainting/lora/{path.name}"] = path

    missing = [name for name, path in files.items() if not path.is_file()]
    if missing:
        raise SystemExit("Missing, install them first with install_checkpoints.py: " + ", ".join(missing))
    sums = "".join(f"{sha256(path)}  {name}\n" for name, path in files.items())
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_STORED) as archive:  # weights are already compressed
        for name, path in files.items():
            archive.write(path, f"PlantSR_models/{name}")
        archive.writestr("PlantSR_models/SHA256SUMS.txt", sums)
    print(f"{args.out}  {args.out.stat().st_size / 2**20:.0f} MB, {len(files)} files")


if __name__ == "__main__":
    main()
