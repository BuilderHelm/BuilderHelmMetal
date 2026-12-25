"""Checks converted weights by running them in Cohere's official implementation.

    uv run check.py cohere-transcribe-2.0-nano float16 int8 int8-int4

Transcribes Cohere's 28 published clips with the original weights and with each converted model,
then counts the differences. `--manifest` adds clips from a JSON Lines file with `id`, `audio` and,
optionally, `language` on each line. `--output` saves the transcripts for scoring.
"""

import argparse
import json
import time
from pathlib import Path

import soundfile

from archive import Archive
from official import Clip, OfficialModel, load_archive, published_clips
from sources import SOURCES, converted_folder


def units(text: str, language: str) -> list[str]:
    """Words, or characters for languages written without spaces."""
    return list(text.replace(" ", "")) if language in ("ja", "zh") else text.split()


def edit_distance(first: list[str], second: list[str]) -> int:
    row = list(range(len(second) + 1))
    for i, a in enumerate(first, 1):
        previous, row[0] = row[0], i
        for j, b in enumerate(second, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (a != b))
    return row[-1]


def read_manifest(path: Path) -> list[Clip]:
    clips = []
    for line in path.read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        clips.append(Clip(entry["id"], path.parent / entry["audio"], entry.get("language", "en")))
    return clips


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", choices=SOURCES)
    parser.add_argument("precision", nargs="*")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path, help="folder for the transcripts, one file per model")
    parser.add_argument("--batch-size", type=int, default=8)
    options = parser.parse_args()

    clips = published_clips(options.model)
    if options.manifest:
        clips += read_manifest(options.manifest)
    clips.sort(key=lambda clip: soundfile.info(clip.audio).frames)

    official = OfficialModel(options.model)
    original: dict[str, str] = {}
    for precision in ["original", *options.precision]:
        started = time.monotonic()
        if precision != "original":
            archive = Archive(converted_folder(options.model, precision))
            archive.verify()
            load_archive(official.network, archive)
        texts = {clip.name: text for clip, text in official.transcribe(clips, options.batch_size)}
        original = original or texts

        published = [clip for clip in clips if clip.expected is not None]
        same_as_published = sum(texts[clip.name] == clip.expected for clip in published)
        same = sum(texts[clip.name] == original[clip.name] for clip in clips)
        changes = total = 0
        for clip in clips:
            before = units(original[clip.name], clip.language)
            changes += edit_distance(before, units(texts[clip.name], clip.language))
            total += len(before)
        print(
            f"{precision:10} published {same_as_published}/{len(published)}"
            f"  same as original {same}/{len(clips)}  words changed {100 * changes / total:.2f}%"
            f"  ({time.monotonic() - started:.0f} s)", flush=True)

        if options.output:
            options.output.mkdir(parents=True, exist_ok=True)
            with open(options.output / f"{options.model}-{precision}.jsonl", "w", encoding="utf-8") as file:
                for clip in clips:
                    file.write(json.dumps({"id": clip.name, "text": texts[clip.name]}, ensure_ascii=False) + "\n")
