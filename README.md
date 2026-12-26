<p align="center">
  <img src="ModelCards/builderhelm.png" width="120" alt="BuilderHelm logo">
</p>

<h1 align="center">BuilderHelmMetal</h1>

<p align="center">Speech recognition for the Mac's GPU, written directly in Metal and Swift.</p>

<p align="center">
  <img alt="macOS 26+" src="https://img.shields.io/badge/macOS-26%2B-1E66D8?logo=apple&logoColor=white">
  <img alt="Swift 6" src="https://img.shields.io/badge/Swift-6-F05138?logo=swift&logoColor=white">
  <img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-0D855E">
  <a href="https://huggingface.co/BuilderHelm"><img alt="Models on Hugging Face" src="https://img.shields.io/badge/Models-Hugging%20Face-111111?logo=huggingface&logoColor=FFD21E"></a>
</p>

BuilderHelmMetal transcribes speech on your Mac, without sending audio anywhere. It has no dependencies besides Apple's frameworks. The first engine runs two models by Cohere Labs, in 14 languages:

| | [Cohere Transcribe 2 Nano](https://huggingface.co/BuilderHelm/Cohere-Transcribe-2-Nano-Metal) | [Cohere Transcribe 2](https://huggingface.co/BuilderHelm/Cohere-Transcribe-2-Metal) |
|---|---:|---:|
| Speed on an M5 | 360 times real time | 127 times real time |
| Median time per clip | 26 ms | 71 ms |
| Error rate, average of 14 languages | 5.28% | 3.70% |
| Error rate, English | 3.95% | 2.90% |
| Download | 427 MB | 2.09 GB |
| GPU memory | 0.49 GB | 2.18 GB |

The accuracy is the same as with Cohere's own implementation and the original weights. [Development](Documentation/Development.md#accuracy) has all results and how to repeat them.

## Requirements

- A Mac with Apple silicon and macOS 26 or later
- Xcode 26 or later to build

So far, everything has been tested on an M5 only. Its GPU has matrix accelerators that earlier chips lack, so expect those to be slower.

The package also builds for macOS 15. An app that supports older systems can depend on it and check `MetalSupport.current` at run time.

## Try it

Download a model with the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli), then transcribe a file of any length and format:

```bash
git clone https://github.com/BuilderHelm/BuilderHelmMetal.git
cd BuilderHelmMetal
hf download BuilderHelm/Cohere-Transcribe-2-Nano-Metal --local-dir Models/Nano
swift run -c release bhmetal inspect Models/Nano      # checks the download
swift run -c release bhmetal transcribe Models/Nano recording.m4a --language en
```

`bhmetal help` lists the other commands.

## Use it in an app

Add the package to `Package.swift`, or in Xcode with File › Add Package Dependencies:

```swift
.package(url: "https://github.com/BuilderHelm/BuilderHelmMetal.git", from: "0.1.2")
```

Your app downloads the model and passes its folder:

```swift
import BuilderHelmMetal

let recognizer = try await CohereTranscribe(modelFolder: folder)

// When recording starts, so that the model is ready when it ends:
try await recognizer.prepare()

// 16 kHz mono samples of any length. Leave out the language to detect it.
let transcript = try await recognizer.transcribe(samples, language: .english, style: .clean)
print(transcript.text)
```

- **Languages:** Arabic, Chinese, Dutch, English, French, German, Greek, Italian, Japanese, Korean, Polish, Portuguese, Spanish and Vietnamese. Name the language for clips under four seconds, where detection is unreliable.
- **Styles:** `.verbatim` keeps fillers and repetitions, `.clean` leaves them out.
- **Cancellation:** cancel the task that waits for the transcript.
- **Short and empty clips:** an accidental press of a key gives an empty transcript instead of invented words.
- **Repetitions:** the models can get stuck and repeat a word until they run out of space. The engine notices and recovers.

There are no word timestamps and no live captions yet.

## Documentation

- [Architecture](Documentation/Architecture.md): how the engine works and why
- [Weight format](Documentation/WeightFormat.md): the files of a converted model
- [Development](Documentation/Development.md): building, testing, converting models and benchmarks
- [Contributing](CONTRIBUTING.md)
- [Changelog](CHANGELOG.md)

## License

The code is available under the [MIT License](LICENSE).

Cohere Labs created the Cohere Transcribe models and released them under the [Apache License 2.0](ModelCards/LICENSE), which also applies to the converted weights. This project isn't affiliated with or endorsed by Cohere.
