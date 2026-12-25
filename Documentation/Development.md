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

## Benchmarks

Close other GPU-heavy apps and connect the Mac to power. `benchmark multiply` reports GPU time for matrix products alone, so it is an upper bound on what an engine can reach, not a transcription speed.

## Source policy

Engine code is written for this project. Use these references:

- Cohere's published model configuration, weights and documentation
- the Cohere Transcribe implementation in Hugging Face Transformers (Apache License 2.0), for expected behavior and reference outputs
- Apple's Metal documentation and headers

Don't copy or port code from other Metal, MLX or Core ML implementations of these models. Running them as black-box benchmarks is fine.
