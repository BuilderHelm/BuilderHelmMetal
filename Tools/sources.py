"""The official checkpoints this project converts, pinned to exact revisions."""

import sys
from pathlib import Path

from archive import file_sha256

MODELS = Path(__file__).resolve().parent.parent / "Models"

SOURCES = {
    "cohere-transcribe-2.0": {
        "repository": "CohereLabs/cohere-transcribe-2.0",
        "revision": "e7a14c47621a0b2f905fe22e42f601ac0e218201",
        "sha256": "fa297096a0ca09110b7d21c89a8987ed5e8bfbd377809221dd45f0da11319e30",
        "license": "Apache-2.0",
    },
    "cohere-transcribe-2.0-nano": {
        "repository": "CohereLabs/cohere-transcribe-2.0-nano",
        "revision": "d99838e261282b5198596c33d7a106ca66230ff0",
        "sha256": "4b59b6cec716eb988ac7e2e519293d42c5ddd6c615f58914849508f6d2bedc14",
        "license": "Apache-2.0",
    },
}


def source_folder(model: str) -> Path:
    return MODELS / "source" / model


def converted_folder(model: str, precision: str) -> Path:
    return MODELS / "converted" / f"{model}-{precision}"


def fetch(model: str) -> None:
    from huggingface_hub import snapshot_download

    source = SOURCES[model]
    folder = source_folder(model)
    snapshot_download(source["repository"], revision=source["revision"], local_dir=folder)
    if file_sha256(folder / "model.safetensors") != source["sha256"]:
        sys.exit(f"{model}: the downloaded weights don't match the pinned checksum")
    print(f"{model}: verified in {folder}")


if __name__ == "__main__":
    names = sys.argv[1:] or list(SOURCES)
    if unknown := set(names) - set(SOURCES):
        sys.exit(f"unknown model {', '.join(sorted(unknown))}; choose from {', '.join(SOURCES)}")
    for name in names:
        fetch(name)
