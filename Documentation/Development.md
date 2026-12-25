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

## Accuracy

Word error rate on all 647 clips of the FLEURS English test set, in verbatim mode. "Official" is Cohere's implementation in Transformers with the original weights.

| Model | Official | Engine, `float16` | Engine, `int8` | Engine, `int8-int4` |
|---|---|---|---|---|
| 2.0 | 3.24% | 3.27% | 3.27% | 3.27% |
| Nano | 3.99% | 4.01% | 4.00% | 4.01% |

The 95% interval of every difference includes zero. The engine's dither differs from the official one, which changes a few words either way. With dither off on both sides, the `float16` engine produces the official tokens on all 28 clips Cohere publishes, in 14 languages.

Joined into recordings of ten minutes, the same clips give 3.13% for 2.0 and 4.50% for Nano with the `int8-int4` models. Nano sometimes skips a sentence in them, and the `float16` model skips mostly the same ones, so this isn't caused by the smaller weights. These recordings change speakers every ten seconds, unlike most real ones.

To score another set, run `bhmetal evaluate`, which writes one transcript per line for the scoring tool of your choice.

## Benchmarks

Close other GPU-heavy apps and connect the Mac to power.

- `benchmark model` times one clip: each stage, each kernel, and a transcription after a pause of five seconds, with and without keeping the model ready.
- `benchmark multiply` reports GPU time for matrix products alone, so it is an upper bound on what an engine can reach, not a transcription speed.
- `evaluate` reports the speed over a whole set of clips.

Results on an M5 with macOS 27 and the `int8-int4` models:

| | 2.0 | Nano |
|---|---|---|
| Speed, 100 FLEURS English clips | 130 times real time | 367 times real time |
| Median time per clip | 69 ms | 25 ms |
| 10-second clip after a pause of 5 s | 137 ms | 56 ms |
| The same after `prepare()` | 86 ms | 42 ms |
| One hour of audio | 28 s | 10 s |
| GPU memory | 2.18 GB | 0.49 GB |

Without `prepare()`, the time after a pause varies by several milliseconds between runs. The table shows the median of seven runs.

## Source policy

Engine code is written for this project. Use these references:

- Cohere's published model configuration, weights and documentation
- the Cohere Transcribe implementation in Hugging Face Transformers (Apache License 2.0), for expected behavior and reference outputs
- Apple's Metal documentation and headers

Don't copy or port code from other Metal, MLX or Core ML implementations of these models. Running them as black-box benchmarks is fine.
