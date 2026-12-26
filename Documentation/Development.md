# Development

## Requirements

- Apple silicon with macOS 26 or later
- Xcode 26 or later

If `swift build` reports a missing SDK or tool, point it at Xcode:

```bash
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
```

## Build and test

```bash
swift build -c release
swift test
.build/release/bhmetal info
.build/release/bhmetal benchmark multiply
```

GPU tests are skipped on machines without Metal 4. Run them on a supported Mac before merging kernel changes.

`ReferenceTests` compare the engine with Cohere's official implementation: every stage, all 14 languages, both styles, language detection and long recordings. They need the `float16` conversion and the reference outputs of at least one model (see below), and are skipped without them. They run much faster in release mode:

```bash
swift test -c release -Xswiftc -enable-testing --filter ReferenceTests
```

## Convert the models

The tools in `Tools/` prepare models and test data. They need [uv](https://docs.astral.sh/uv/) and aren't part of the shipped package. Everything they create goes to `Models/`, which Git ignores.

```bash
cd Tools
uv run sources.py                                                       # download both official models (5.2 GB)
uv run convert.py cohere-transcribe-2.0-nano --precision int8-int4      # write Models/converted/…
uv run check.py cohere-transcribe-2.0-nano int8-int4                    # compare it with the original
uv run reference.py cohere-transcribe-2.0-nano                          # save the official intermediate values
uv run pytest                                                           # test the tools themselves
../.build/release/bhmetal inspect ../Models/converted/cohere-transcribe-2.0-nano-int8-int4
../.build/release/bhmetal transcribe ../Models/converted/cohere-transcribe-2.0-nano-int8-int4 clip.wav --language en
```

`check.py` puts the converted weights back into Cohere's official implementation, so it measures the conversion alone, without the Metal engine. See [Weight format](WeightFormat.md).

After changing `archive.py`, update the fixture that the Swift tests read. `Tools/tests/test_archive.py` contains the function that writes it.

## Release

1. Update `CHANGELOG.md`, the results in `README.md` and in `ModelCards/`, and the version in the `README.md` example.
2. Run all tests on a Mac with Metal 4, with both models converted. Run them in release mode too, with the oldest Swift version that apps use, because the optimizer differs between versions and debug builds don't show its faults.
3. If the weights or model cards changed, run `uv run release.py` in `Tools/`. It writes the folders for Hugging Face to `Models/release/`. Upload each one, then download it again and run `bhmetal inspect` on it:

   ```bash
   uvx hf upload BuilderHelm/Cohere-Transcribe-2-Nano-Metal ../Models/release/Cohere-Transcribe-2-Nano-Metal .
   ```

4. Merge to `main`, tag the commit with the version, such as `0.1.0`, and create a GitHub release with the text from the changelog.

## Accuracy

`testsets.py` downloads three public test sets, `bhmetal evaluate` transcribes one, and `score.py` compares the transcripts with the reference texts. `check.py` transcribes the same sets with Cohere's implementation.

```bash
cd Tools
uv run --group validation testsets.py languages noise talks             # 8.5 GB
../.build/release/bhmetal evaluate ../Models/converted/cohere-transcribe-2.0-nano-int8-int4 ../Models/testsets/languages.jsonl engine.jsonl
uv run check.py cohere-transcribe-2.0-nano --manifest ../Models/testsets/languages.jsonl --output .
uv run --group validation score.py ../Models/testsets/languages.jsonl cohere-transcribe-2.0-nano-original.jsonl engine.jsonl
```

The tables show word error rates in verbatim mode, or character error rates for Chinese, Japanese and Korean. "Official" is Cohere's implementation in Transformers with the original weights.

The FLEURS test set in 14 languages, 9,898 clips:

| Language | 2.0, official | `float16` | `int8-int4` | Nano, official | `float16` | `int8-int4` |
|---|---|---|---|---|---|---|
| Arabic | 9.20% | 9.20% | 9.11% | 10.34% | 10.32% | 10.37% |
| Chinese | 6.82% | 6.82% | 6.83% | 8.81% | 8.84% | 8.87% |
| Dutch | 3.54% | 3.55% | 3.57% | 5.11% | 5.11% | 5.13% |
| English | 2.92% | 2.92% | 2.90% | 3.93% | 3.93% | 3.95% |
| French | 3.12% | 3.12% | 3.11% | 4.73% | 4.72% | 4.73% |
| German | 2.71% | 2.71% | 2.71% | 4.10% | 4.09% | 4.06% |
| Greek | 4.38% | 4.37% | 4.41% | 7.72% | 7.71% | 7.73% |
| Italian | 1.36% | 1.36% | 1.37% | 1.92% | 1.89% | 1.89% |
| Japanese | 2.30% | 2.29% | 2.31% | 4.25% | 4.24% | 4.22% |
| Korean | 4.00% | 4.00% | 3.98% | 4.71% | 4.71% | 4.64% |
| Polish | 2.81% | 2.81% | 2.75% | 5.79% | 5.77% | 5.82% |
| Portuguese | 2.87% | 2.87% | 2.90% | 3.72% | 3.72% | 3.79% |
| Spanish | 2.23% | 2.23% | 2.25% | 2.92% | 2.91% | 2.92% |
| Vietnamese | 3.65% | 3.65% | 3.63% | 6.40% | 5.75% | 5.73% |
| **Average** | 3.71% | 3.71% | 3.70% | 5.32% | 5.26% | 5.28% |

The engine matches the official implementation, and the smaller weights change no language by more than 0.10 points. Vietnamese is better with Nano because of one clip on which the official implementation repeats a word more than 150 times. See [When the model gets stuck](Architecture.md#when-the-model-gets-stuck-it-gets-less-audio-at-once).

English FLEURS clips mixed with noise from offices and homes, and 11 TED talks of up to 25 minutes:

| Test | 2.0, `float16` | `int8-int4` | Nano, `float16` | `int8-int4` |
|---|---|---|---|---|
| Speech 10 dB louder than the noise | 3.67% | 3.63% | 5.13% | 5.26% |
| Speech 5 dB louder | 6.49% | 6.49% | 8.93% | 9.04% |
| As loud as the noise | 15.14% | 14.79% | 19.95% | 19.91% |
| TED talks | 1.96% | 1.95% | 2.08% | 2.05% |

Things to know about these numbers:

- **Brackets count.** Both models sometimes put a spoken aside in brackets. The usual normalizers delete text in brackets, so `score.py` removes the brackets first. Published rates that skip this step aren't comparable.
- **Dither changes a few words.** The engine's dither differs from the official one. With dither off on both sides, the `float16` engine produces the official tokens on all 28 clips Cohere publishes.
- **Nano can skip a phrase in long audio.** It left out eight words in the 2.5 hours of talks.

## Benchmarks

Close other GPU-heavy apps and connect the Mac to power.

- `benchmark model` times one clip: each stage, each kernel, and a transcription after a pause of five seconds, with and without keeping the model ready.
- `benchmark multiply` reports GPU time for matrix products alone, so it is an upper bound on what an engine can reach, not a transcription speed.
- `benchmark endurance` dictates random clips for as many minutes as you ask, with pauses and cancellations. It fails when a clip's transcript changes, and reports speed, memory and thermal state.
- `evaluate` reports the speed over a whole set of clips.

Results on an M5 with macOS 27 and the `int8-int4` models:

| | 2.0 | Nano |
|---|---|---|
| Speed, 100 FLEURS English clips | 127 times real time | 360 times real time |
| Median time per clip | 71 ms | 26 ms |
| 10-second clip after a pause of 5 s | 135 ms | 58 ms |
| The same after `prepare()` | 87 ms | 42 ms |
| One hour of audio | 28 s | 10 s |
| GPU memory | 2.18 GB | 0.49 GB |
| Energy for one hour of audio | 0.29 Wh | 0.09 Wh |

Without `prepare()`, the time after a pause varies by several milliseconds between runs. The table shows the median of seven runs.

The energy is what the whole Mac used above its idle power of 13 W. Keeping a model ready with `prepare()` added nothing measurable.

With the `float16` models, the speeds are 69 and 165 times real time. After 15 minutes of `benchmark endurance` with either model, speed was within 2% of the start, memory hadn't grown (225 MB for 2.0, 206 MB for Nano), and no transcript had changed.

## Source policy

Engine code is written for this project. Use these references:

- Cohere's published model configuration, weights and documentation
- the Cohere Transcribe implementation in Hugging Face Transformers (Apache License 2.0), for expected behavior and reference outputs
- Apple's Metal documentation and headers

Don't copy or port code from other Metal, MLX or Core ML implementations of these models. Running them as black-box benchmarks is fine.
