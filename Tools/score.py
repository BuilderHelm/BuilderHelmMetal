"""Compares transcripts with the reference texts of a test set.

    uv run --group validation score.py ../Models/testsets/languages.jsonl original.jsonl engine.jsonl

Prints the word error rate of each part of the set, or the character error rate for Chinese,
Japanese and Korean, where word boundaries are ambiguous. From the second file on, it adds the
difference to the first one with a 95% interval, resampling whole sentences: FLEURS has the same
sentence from several speakers.
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import jiwer
from whisper_normalizer.basic import BasicTextNormalizer
from whisper_normalizer.english import EnglishTextNormalizer

BY_CHARACTER = {"ja", "ko", "zh"}
ENGLISH, OTHER = EnglishTextNormalizer(), BasicTextNormalizer()
# The normalizers delete text in brackets, as captions use them for sounds. Here they hold spoken
# words, so a transcript would be punished for its punctuation.
BRACKETS = str.maketrans(dict.fromkeys("()[]<>", " "))
RESAMPLES = 1000


def read(path: Path) -> dict[str, dict]:
    return {entry["id"]: entry for entry in map(json.loads, path.read_text(encoding="utf-8").splitlines())}


def units(text: str, language: str) -> list[str]:
    """What is counted: words, or characters without spaces."""
    text = text.translate(BRACKETS)
    text = ENGLISH(text) if language == "en" else OTHER(text)
    return list(text.replace(" ", "")) if language in BY_CHARACTER else text.split()


def errors(reference: list[str], hypothesis: list[str]) -> int:
    if not reference or not hypothesis:
        return len(reference) + len(hypothesis)
    counts = jiwer.process_words(" ".join(reference), " ".join(hypothesis))
    return counts.substitutions + counts.deletions + counts.insertions


def interval(groups: list[tuple[int, int]]) -> tuple[float, float]:
    """The 95% interval of a rate, from the errors and units of each sentence."""
    choice = random.Random(1)
    rates = []
    for _ in range(RESAMPLES):
        sample = choice.choices(groups, k=len(groups))
        rates.append(100 * sum(e for e, _ in sample) / sum(n for _, n in sample))
    rates.sort()
    return rates[RESAMPLES // 40], rates[-RESAMPLES // 40]


def score(manifest: Path, files: list[Path]) -> None:
    entries = read(manifest)
    references = {name: units(entry["reference"], entry["language"]) for name, entry in entries.items()}
    sets = defaultdict(list)
    for name, entry in entries.items():
        sets[entry["set"]].append(name)
    baseline: dict[str, int] = {}
    averages = []
    for file in files:
        transcripts = read(file)
        if missing := entries.keys() - transcripts.keys():
            raise SystemExit(f"{file} lacks {len(missing)} transcripts, such as {min(missing)}")
        counts = {
            name: errors(references[name], units(transcripts[name]["text"], entry["language"]))
            for name, entry in entries.items()
        }
        baseline = baseline or counts
        print(file.stem)
        rates = []
        for label, names in sets.items():
            total = sum(len(references[name]) for name in names)
            rate = 100 * sum(counts[name] for name in names) / total
            rates.append(rate)
            line = f"  {label:8} {len(names):5}  {rate:6.2f}%"
            if counts is not baseline:
                groups = defaultdict(lambda: [0, 0])
                for name in names:
                    group = groups[entries[name]["group"]]
                    group[0] += counts[name] - baseline[name]
                    group[1] += len(references[name])
                difference = 100 * sum(e for e, _ in groups.values()) / total
                low, high = interval([(e, n) for e, n in groups.values()])
                line += f"  {difference:+.2f} ({low:+.2f} to {high:+.2f})"
            print(line)
        averages.append(sum(rates) / len(rates))
        if len(rates) > 1:
            print(f"  average         {averages[-1]:6.2f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("transcripts", type=Path, nargs="+")
    options = parser.parse_args()
    score(options.manifest, options.transcripts)
