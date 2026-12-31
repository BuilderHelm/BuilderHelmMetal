# Changelog

Versions follow [Semantic Versioning](https://semver.org). Before 1.0.0, a new minor version can change the API.

## Unreleased

- A model can have separate decoder layers for clean transcripts, beside the ones for verbatim transcripts. Both share one encoder. Existing models work as before.

## 0.1.2

- Fixes a crash when an app built for release with Swift 6.3 (Xcode 26) prepares a model or transcribes. The compiler let a closure overwrite the register that reports errors. Version 0.1.1 also has this crash, so please use 0.1.2.

## 0.1.1

- Fixes a crash when an app built with Xcode 26 opens a model. The app contained the kernel sources, but the package looked for them in the wrong folder.
- Missing kernel sources now give an error instead of ending the process.

## 0.1.0

The first release.

- `CohereTranscribe` runs Cohere Transcribe 2 and Cohere Transcribe 2 Nano on the GPU, in 14 languages, with 8-bit and 4-bit weights.
- Audio of any length, verbatim or clean transcripts, language detection and cancellation.
- `prepare()` keeps a model ready while the user speaks.
- Clips without speech give an empty transcript, and the engine recovers when a model gets stuck in a repetition.
- `bhmetal` transcribes files, checks converted models and runs benchmarks.
- Tools convert Cohere's checkpoints, compare them with the official implementation and measure accuracy.
