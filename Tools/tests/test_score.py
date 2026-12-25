import json

import pytest

pytest.importorskip("jiwer", reason="needs the validation group")

import score


def test_units_count_words_or_characters():
    assert score.units("Hello, it's TEN past two!", "en") == "hello it is 10 past 2".split()
    assert score.units("Größe: ja!", "de") == ["größe", "ja"]
    assert score.units("今日は、晴れ。", "ja") == list("今日は晴れ")
    assert score.units("Two (or three) words", "en") == "2 or 3 words".split()
    assert score.units("eins [zwei] (drei) <vier>", "de") == "eins zwei drei vier".split()


@pytest.mark.parametrize(
    "reference, hypothesis, expected",
    [("a b c", "a b c", 0), ("a b c", "a x c", 1), ("a b c", "a c", 1), ("a b", "a b c", 1), ("a b", "", 2), ("", "a", 1)])
def test_errors(reference, hypothesis, expected):
    assert score.errors(reference.split(), hypothesis.split()) == expected


def test_scores_each_part_against_the_first_file(tmp_path, capsys):
    def write(name, entries):
        path = tmp_path / f"{name}.jsonl"
        path.write_text("".join(json.dumps(entry) + "\n" for entry in entries), encoding="utf-8")
        return path

    manifest = write("manifest", [
        {"id": str(i), "language": "de", "set": "de" if i < 2 else "noisy", "group": str(i), "reference": "eins zwei drei vier"}
        for i in range(4)])
    good = write("good", [{"id": str(i), "text": "Eins, zwei, drei, vier."} for i in range(4)])
    bad = write("bad", [{"id": str(i), "text": "eins zwei drei" if i < 2 else "eins zwei"} for i in range(4)])
    score.score(manifest, [good, bad])
    output = capsys.readouterr().out
    assert "de           2    0.00%" in output
    assert "de           2   25.00%  +25.00 (+25.00 to +25.00)" in output
    assert "noisy        2   50.00%  +50.00 (+50.00 to +50.00)" in output
    assert "average          37.50%" in output

    with pytest.raises(SystemExit, match="lacks 1 transcripts"):
        score.score(manifest, [write("short", [{"id": str(i), "text": ""} for i in range(3)])])
