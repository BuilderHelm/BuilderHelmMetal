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

`ReferenceTests` compare the engine with Cohere's official implementation. They need the `float16` conversion and the reference outputs of at least one model (see below), and are skipped without them. They run much faster in release mode:

```bash
swift test -c release -Xswiftc -enable-testing --filter ReferenceTests
```

## Convert the models

The tools in `Tools/` prepare models and test data. They need [uv](https://docs.astral.sh/uv/) and aren't part of the shipped package. Everything they create goes to `Models/`, which Git ignores.

```bash
cd Tools
uv run sources.py                                                   # download both official models (5.2 GB)
uv run convert.py cohere-transcribe-2.0-nano --precision int8       # write Models/converted/…
uv run check.py cohere-transcribe-2.0-nano int8                     # compare it with the original
uv run reference.py cohere-transcribe-2.0-nano                      # save the official intermediate values
uv run pytest                                                       # test the tools themselves
../.build/release/bhmetal inspect ../Models/converted/cohere-transcribe-2.0-nano-int8
../.build/release/bhmetal transcribe ../Models/converted/cohere-transcribe-2.0-nano-int8 clip.wav --language en
```

`check.py` puts the converted weights back into Cohere's official implementation, so it measures the conversion alone, without the Metal engine. See [Weight format](WeightFormat.md).

After changing `archive.py`, update the fixture that the Swift tests read. `Tools/tests/test_archive.py` contains the function that writes it.

## Accuracy

Word error rate on all 647 clips of the FLEURS English test set, in verbatim mode. "Official" is Cohere's implementation in Transformers with the original weights.

| Model | Official | Engine, `float16` | Engine, `int8` |
|---|---|---|---|
| 2.0 | 3.24% | 3.27% | 3.27% |
| Nano | 3.99% | 4.01% | 4.01% |

The 95% interval of every difference includes zero. The engine's dither differs from the official one, which changes a few words either way. With dither off on both sides, the `float16` engine produces the official tokens on all 28 clips Cohere publishes, in 14 languages.

To score another set, run `bhmetal evaluate`, which writes one transcript per line for the scoring tool of your choice.

## Benchmarks

Close other GPU-heavy apps and connect the Mac to power. `benchmark multiply` reports GPU time for matrix products alone, so it is an upper bound on what an engine can reach, not a transcription speed.

## Source policy

Engine code is written for this project. Use these references:

- Cohere's published model configuration, weights and documentation
- the Cohere Transcribe implementation in Hugging Face Transformers (Apache License 2.0), for expected behavior and reference outputs
- Apple's Metal documentation and headers

Don't copy or port code from other Metal, MLX or Core ML implementations of these models. Running them as black-box benchmarks is fine.
