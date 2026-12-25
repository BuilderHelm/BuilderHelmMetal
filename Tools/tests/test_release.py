import json

import numpy as np
import pytest

import release
from archive import ArchiveWriter, file_sha256


def test_release_folder_is_complete_and_checked(tmp_path):
    model, name = tmp_path / "model", "Cohere-Transcribe-2-Nano-Metal"
    writer = ArchiveWriter(model)
    writer.add("weight", np.ones(4), "float32")
    tokenizer = model / "tokenizer.json"
    tokenizer.write_text("{}")
    writer.finish({"tokenizer": {"file": tokenizer.name, "sha256": file_sha256(tokenizer)}})

    folder = release.assemble(model, name, tmp_path)
    sums = dict(reversed(line.split("  ")) for line in (folder / "SHA256SUMS").read_text().splitlines())
    assert sums.keys() == {
        "LICENSE", "NOTICE.md", "README.md", "assets/builderhelm.png", "manifest.json", "tensors.bin", "tokenizer.json"}
    assert all(file_sha256(folder / file) == checksum for file, checksum in sums.items())
    assert json.loads((folder / "manifest.json").read_text())["data"]["sha256"] == sums["tensors.bin"]

    tokenizer.write_text("[]")
    with pytest.raises(ValueError, match="tokenizer.json"):
        release.assemble(model, name, tmp_path)


def test_every_model_has_a_card():
    assert all((release.CARDS / f"{name}.md").exists() for name in release.NAMES.values())
