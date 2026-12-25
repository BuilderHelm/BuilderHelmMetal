"""Prepares the converted models for publishing on Hugging Face.

    uv run release.py

Writes one folder for each model to `Models/release/`, with the weights, the model card, the license
and the checksums of all files. It doesn't upload anything.
"""

import json
import shutil
from pathlib import Path

from archive import Archive, file_sha256
from sources import MODELS, converted_folder

CARDS = Path(__file__).resolve().parent.parent / "ModelCards"
PRECISION = "int8-int4"
NAMES = {
    "cohere-transcribe-2.0": "Cohere-Transcribe-2-Metal",
    "cohere-transcribe-2.0-nano": "Cohere-Transcribe-2-Nano-Metal",
}


def assemble(model_folder: Path, name: str, output: Path) -> Path:
    """Copies everything a published model needs to `output/name`, after checking the weights."""
    archive = Archive(model_folder)
    archive.verify()
    tokenizer = json.loads((model_folder / "manifest.json").read_text())["metadata"]["tokenizer"]
    if file_sha256(model_folder / tokenizer["file"]) != tokenizer["sha256"]:
        raise ValueError(f"{tokenizer['file']} doesn't match the manifest")

    folder = output / name
    shutil.rmtree(folder, ignore_errors=True)
    (folder / "assets").mkdir(parents=True)
    for file in ("manifest.json", "tensors.bin", tokenizer["file"]):
        shutil.copy2(model_folder / file, folder / file)
    shutil.copy2(CARDS / f"{name}.md", folder / "README.md")
    shutil.copy2(CARDS / "builderhelm.png", folder / "assets")
    for file in ("LICENSE", "NOTICE.md"):
        shutil.copy2(CARDS / file, folder)

    files = sorted(path for path in folder.rglob("*") if path.is_file())
    sums = [f"{file_sha256(path)}  {path.relative_to(folder)}\n" for path in files]
    (folder / "SHA256SUMS").write_text("".join(sums))
    return folder


if __name__ == "__main__":
    for model, name in NAMES.items():
        folder = assemble(converted_folder(model, PRECISION), name, MODELS / "release")
        size = sum(path.stat().st_size for path in folder.rglob("*") if path.is_file())
        print(f"{name}: {size / 1e9:.2f} GB in {folder}")
