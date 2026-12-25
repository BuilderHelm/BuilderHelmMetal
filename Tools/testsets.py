"""Prepares the recordings that validate the engine.

    uv run --group validation testsets.py languages noise talks

Writes one manifest for each set to `Models/testsets/`, for `bhmetal evaluate`, `check.py` and
`score.py`:

- `languages`: the FLEURS test set in the 14 languages of the Cohere models
- `noise`: the English clips of FLEURS mixed with noise from offices and homes, at three levels
- `talks`: the TED talks of TED-LIUM, up to 25 minutes long

The data belongs to its publishers and is downloaded from them. Git ignores it.
"""

import argparse
import csv
import io
import json
import random
import tarfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile

from sources import MODELS

FOLDER = MODELS / "testsets"
SAMPLE_RATE = 16_000
MAXIMUM_SECONDS = 35  # The official implementation can't take longer clips in a batch.

FLEURS = "https://huggingface.co/datasets/google/fleurs/resolve/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data"
LANGUAGES = {
    "ar": "ar_eg", "de": "de_de", "el": "el_gr", "en": "en_us", "es": "es_419", "fr": "fr_fr", "it": "it_it",
    "ja": "ja_jp", "ko": "ko_kr", "nl": "nl_nl", "pl": "pl_pl", "pt": "pt_br", "vi": "vi_vn", "zh": "cmn_hans_cn",
}
NOISES = "https://api.github.com/repos/microsoft/MS-SNSD/contents/noise_test?ref=fe61c4ba0d9ac8dd7e23d719cc79f8947e1dc742"
# How much louder the speech is than the noise, in decibels. At 0 they are equally loud.
NOISE_LEVELS = (10, 5, 0)
TALKS = "https://huggingface.co/datasets/distil-whisper/tedlium-long-form/resolve/ea3a78479fb5337761f359abcd4e883d2d6e3c5b"


def download(url: str) -> bytes:
    with urllib.request.urlopen(url) as response:
        return response.read()


def extract(archive: bytes, folder: Path) -> None:
    """Writes the WAV files of a tar archive into one flat folder."""
    folder.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        for member in tar:
            if member.isfile() and member.name.endswith(".wav"):
                (folder / Path(member.name).name).write_bytes(tar.extractfile(member).read())


def write_manifest(name: str, entries: list[dict]) -> None:
    lines = [json.dumps(entry, ensure_ascii=False) + "\n" for entry in entries]
    (FOLDER / f"{name}.jsonl").write_text("".join(lines), encoding="utf-8")
    print(f"{name}: {len(entries)} recordings, {sum(entry['seconds'] for entry in entries) / 3600:.1f} hours")


def fleurs(language: str) -> list[dict]:
    name = LANGUAGES[language]
    folder = FOLDER / "fleurs" / name
    if not (folder / "test.tsv").exists():
        extract(download(f"{FLEURS}/{name}/audio/test.tar.gz"), folder / "test")
        (folder / "test.tsv").write_bytes(download(f"{FLEURS}/{name}/test.tsv"))
    entries = []
    with open(folder / "test.tsv", encoding="utf-8", newline="") as file:
        # The fourth column is the plain text. The third has words in brackets, which normalizers drop
        # even though the speakers read them.
        for sentence, audio, _, text, *_ in csv.reader(file, delimiter="\t", quoting=csv.QUOTE_NONE):
            path = folder / "test" / audio
            seconds = soundfile.info(path).duration
            if seconds <= MAXIMUM_SECONDS:
                entries.append({
                    "id": f"{language}-{path.stem}", "audio": str(path.relative_to(FOLDER)), "language": language,
                    "reference": text, "group": f"{language}-{sentence}", "set": language, "seconds": seconds,
                })
    return entries


def languages() -> None:
    with ThreadPoolExecutor(4) as pool:
        write_manifest("languages", [entry for entries in pool.map(fleurs, LANGUAGES) for entry in entries])


def noise() -> None:
    folder = FOLDER / "noise"
    if not (folder / "original").exists():
        (folder / "original").mkdir(parents=True)
        for file in json.loads(download(NOISES)):
            if file["name"].endswith(".wav"):
                (folder / "original" / file["name"]).write_bytes(download(file["download_url"]))
    noises = sorted((folder / "original").glob("*.wav"))
    entries = []
    choice = random.Random(1)
    for clip in fleurs("en"):
        speech, _ = soundfile.read(FOLDER / clip["audio"], dtype="float32")
        source = choice.choice(noises)
        background, rate = soundfile.read(source, dtype="float32")
        assert rate == SAMPLE_RATE and background.ndim == 1, source
        start = choice.randrange(len(background))
        background = np.resize(np.roll(background, -start), len(speech))
        for level in NOISE_LEVELS:
            loudness = np.sqrt(np.mean(speech**2) / np.mean(background**2)) * 10 ** (-level / 20)
            mixed = speech + background * loudness
            path = folder / f"{level}dB" / f"{Path(clip['audio']).stem}.wav"
            path.parent.mkdir(exist_ok=True)
            soundfile.write(path, mixed / max(1, np.abs(mixed).max()), SAMPLE_RATE, subtype="FLOAT")
            entries.append(clip | {
                "id": f"{level}dB-{path.stem}", "audio": str(path.relative_to(FOLDER)), "set": f"{level} dB",
                "noise": source.stem.rsplit("_", 1)[0],
            })
    write_manifest("noise", entries)


def talks() -> None:
    import pyarrow.parquet

    folder = FOLDER / "talks"
    folder.mkdir(parents=True, exist_ok=True)
    entries = []
    table = pyarrow.parquet.read_table(io.BytesIO(download(f"{TALKS}/data/test-00000-of-00001-7a1bb92f62e929b8.parquet")))
    for row in table.to_pylist():
        samples, rate = soundfile.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
        assert rate == SAMPLE_RATE and samples.ndim == 1
        path = folder / f"{row['speaker_id']}.wav"
        soundfile.write(path, samples, rate, subtype="PCM_16")
        entries.append({
            "id": path.stem, "audio": str(path.relative_to(FOLDER)), "language": "en", "reference": row["text"],
            "group": path.stem, "set": "talks", "seconds": len(samples) / rate,
        })
    write_manifest("talks", entries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sets = {"languages": languages, "noise": noise, "talks": talks}
    parser.add_argument("sets", nargs="+", choices=sets)
    for name in parser.parse_args().sets:
        sets[name]()
