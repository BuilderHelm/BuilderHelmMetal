from pathlib import Path

import numpy as np
import pytest

from archive import Archive, ArchiveWriter, pack_int4, unpack_int4

FIXTURE = Path(__file__).parents[2] / "Tests/MetalRuntimeTests/Fixtures/archive"


def write_fixture(folder: Path) -> None:
    writer = ArchiveWriter(folder)
    writer.add("float32", np.array([0.5, -1.25, 3]), "float32")
    writer.add("float16", np.array([1, -2, 0.5, 65504]), "float16")
    writer.add("int32", np.array([13764, -1]), "int32")
    writer.add("int8", np.array([[-127, 0, 127], [1, 2, 3]]), "int8")
    writer.add("int4", np.array([[-8, 7], [1, -1]]), "int4")
    writer.add("int2", np.array([-3, -1, 1, 3]), "int2")
    writer.finish({"name": "fixture"})


def test_matches_the_archive_that_the_swift_tests_read(tmp_path):
    write_fixture(tmp_path)
    for name in ("manifest.json", "tensors.bin"):
        assert (tmp_path / name).read_bytes() == (FIXTURE / name).read_bytes()


def test_reads_back_what_it_wrote(tmp_path):
    write_fixture(tmp_path)
    archive = Archive(tmp_path)
    archive.verify()
    assert archive["float32"].tolist() == [0.5, -1.25, 3]
    assert archive["float16"].tolist() == [1, -2, 0.5, 65504]
    assert archive["int32"].tolist() == [13764, -1]
    assert archive["int8"].tolist() == [[-127, 0, 127], [1, 2, 3]]
    assert archive["int4"].tolist() == [[-8, 7], [1, -1]]
    assert archive["int2"].tolist() == [-3, -1, 1, 3]


def test_int4_puts_the_first_value_in_the_low_bits():
    values = np.arange(-8, 8, dtype=np.int8)
    assert pack_int4(np.array([1, -1])).tolist() == [0xF1]
    assert np.array_equal(unpack_int4(pack_int4(values)), values)


def test_rejects_what_it_cannot_store(tmp_path):
    writer = ArchiveWriter(tmp_path)
    with pytest.raises(ValueError, match="whole bytes"):
        writer.add("odd", np.zeros((2, 3)), "int4")
    with pytest.raises(ValueError, match="between"):
        writer.add("large", np.array([8, 0]), "int4")
    with pytest.raises(ValueError, match="-3, -1, 1 or 3"):
        writer.add("even", np.array([0, 1, 1, 1]), "int2")
    writer.add("once", np.zeros(2), "float32")
    with pytest.raises(ValueError, match="twice"):
        writer.add("once", np.zeros(2), "float32")


def test_notices_damage(tmp_path):
    write_fixture(tmp_path)
    data = bytearray((tmp_path / "tensors.bin").read_bytes())
    data[300] ^= 1
    (tmp_path / "tensors.bin").write_bytes(data)
    with pytest.raises(ValueError, match="damaged"):
        Archive(tmp_path).verify()


def test_an_unfinished_archive_cannot_be_opened(tmp_path):
    write_fixture(tmp_path)
    ArchiveWriter(tmp_path)
    with pytest.raises(FileNotFoundError):
        Archive(tmp_path)
