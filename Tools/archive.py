"""Reads and writes tensor archives: a folder with `manifest.json` and `tensors.bin`.

The format is described in Documentation/WeightFormat.md. MetalRuntime reads the same files.
"""

import hashlib
import json
import math
from pathlib import Path

import numpy as np

FORMAT = "builderhelm-tensor-archive"
VERSION = 1
MANIFEST = "manifest.json"
DATA = "tensors.bin"
# Tensors start on a multiple of ALIGNMENT, and the file ends on a page boundary so that it can be
# mapped straight into a Metal buffer.
ALIGNMENT = 256
PAGE = 16384

BITS = {"float32": 32, "float16": 16, "int32": 32, "int8": 8, "int4": 4, "int2": 2}
NUMPY_TYPES = {"float32": "<f4", "float16": "<f2", "int32": "<i4", "int8": "i1", "int4": "i1", "int2": "i1"}


def byte_count(shape: list[int], element_type: str) -> int:
    if not shape or any(dimension <= 0 for dimension in shape):
        raise ValueError(f"dimensions must be positive, got {shape}")
    if shape[-1] * BITS[element_type] % 8:
        raise ValueError(f"{element_type} rows must fill whole bytes, got {shape}")
    return math.prod(shape) * BITS[element_type] // 8


def pack_int4(values: np.ndarray) -> np.ndarray:
    """Packs two signed values per byte, the lower-indexed one in the low four bits."""
    if values.min() < -8 or values.max() > 7:
        raise ValueError("int4 values must be between -8 and 7")
    nibbles = values.astype(np.int8).reshape(-1, 2).view(np.uint8) & 0x0F
    return nibbles[:, 0] | (nibbles[:, 1] << 4)


def unpack_int4(packed: np.ndarray) -> np.ndarray:
    pairs = np.stack([packed << 4, packed & 0xF0], axis=1).view(np.int8) >> 4
    return pairs.reshape(-1)


def pack_int2(values: np.ndarray) -> np.ndarray:
    """Packs four values per byte, the lowest-indexed one in the low two bits."""
    if not np.isin(values, (-3, -1, 1, 3)).all():
        raise ValueError("int2 values must be -3, -1, 1 or 3")
    codes = ((values + 3) // 2).astype(np.uint8).reshape(-1, 4)
    return codes[:, 0] | (codes[:, 1] << 2) | (codes[:, 2] << 4) | (codes[:, 3] << 6)


def unpack_int2(packed: np.ndarray) -> np.ndarray:
    codes = np.stack([packed >> shift & 3 for shift in (0, 2, 4, 6)], axis=1)
    return codes.reshape(-1).astype(np.int8) * 2 - 3


def file_sha256(path: Path) -> str:
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


PACKING = {"int4": (pack_int4, unpack_int4), "int2": (pack_int2, unpack_int2)}


class ArchiveWriter:
    """Writes tensors one at a time, so a model never has to fit in memory twice.

    The manifest is written last: a folder without one is an unfinished archive.
    """

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / MANIFEST).unlink(missing_ok=True)
        self._file = open(self.folder / DATA, "wb")
        self._digest = hashlib.sha256()
        self._offset = 0
        self._tensors: dict[str, dict] = {}

    def add(self, name: str, values: np.ndarray, element_type: str) -> None:
        if name in self._tensors:
            raise ValueError(f"{name} was added twice")
        size = byte_count(list(values.shape), element_type)
        if element_type in PACKING:
            pack, _ = PACKING[element_type]
            data = pack(values).tobytes()
        else:
            converted = np.ascontiguousarray(values, dtype=NUMPY_TYPES[element_type])
            data = converted.tobytes()
        assert len(data) == size
        self._pad(ALIGNMENT)
        self._tensors[name] = {
            "type": element_type,
            "shape": list(values.shape),
            "offset": self._offset,
            "byteCount": size,
        }
        self._write(data)

    def finish(self, metadata: dict) -> None:
        self._pad(PAGE)
        self._file.close()
        manifest = {
            "format": FORMAT,
            "version": VERSION,
            "metadata": metadata,
            "data": {"file": DATA, "byteCount": self._offset, "sha256": self._digest.hexdigest()},
            "tensors": self._tensors,
        }
        text = json.dumps(manifest, indent=1, ensure_ascii=False) + "\n"
        (self.folder / MANIFEST).write_text(text, encoding="utf-8")

    def _pad(self, multiple: int) -> None:
        self._write(bytes(-self._offset % multiple))

    def _write(self, data: bytes) -> None:
        self._file.write(data)
        self._digest.update(data)
        self._offset += len(data)


class Archive:
    """Reads an archive written by `ArchiveWriter`."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.manifest = json.loads((self.folder / MANIFEST).read_text(encoding="utf-8"))
        if (self.manifest["format"], self.manifest["version"]) != (FORMAT, VERSION):
            raise ValueError(f"{folder} is not a version {VERSION} tensor archive")
        self.metadata = self.manifest["metadata"]
        self.tensors = self.manifest["tensors"]
        self._data = np.memmap(self.folder / self.manifest["data"]["file"], dtype=np.uint8, mode="r")
        if len(self._data) != self.manifest["data"]["byteCount"]:
            raise ValueError(f"{folder} is incomplete")

    def verify(self) -> None:
        if file_sha256(self.folder / self.manifest["data"]["file"]) != self.manifest["data"]["sha256"]:
            raise ValueError(f"{self.folder} is damaged: its checksum doesn't match")

    def __getitem__(self, name: str) -> np.ndarray:
        """The stored values. int4 and int2 are returned unpacked, one value per int8."""
        tensor = self.tensors[name]
        data = self._data[tensor["offset"] : tensor["offset"] + tensor["byteCount"]]
        if tensor["type"] in PACKING:
            _, unpack = PACKING[tensor["type"]]
            return unpack(np.asarray(data)).reshape(tensor["shape"])
        return data.view(NUMPY_TYPES[tensor["type"]]).reshape(tensor["shape"])

    def matrix(self, name: str) -> np.ndarray:
        """A weight matrix as the engine sees it: stored values times their scales."""
        weight, scale = self[f"{name}.weight"].astype(np.float32), self[f"{name}.scale"].astype(np.float32)
        # One scale per row, or one for each group of consecutive weights in the row.
        scale = scale.reshape(len(weight), -1)
        return weight * np.repeat(scale, weight.shape[1] // scale.shape[1], axis=1)
