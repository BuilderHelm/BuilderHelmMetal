# BuilderHelmMetal

Speech recognition engines for Apple silicon, written directly in Metal and Swift.

BuilderHelmMetal runs speech models on the Mac's GPU. The engine code uses only Apple's frameworks. The first engine targets [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) and [Cohere Transcribe 2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano).

> **Status: in development.** The Cohere engine works, but there is no release yet and the API may change.

## Usage

```swift
import BuilderHelmMetal

let recognizer = try await CohereTranscribe(modelFolder: folder)

// When recording starts, so that the model is ready when it ends:
try await recognizer.prepare()

// 16 kHz mono samples of any length. Leave out the language to detect it.
let transcript = try await recognizer.transcribe(samples, language: .english, style: .clean)
print(transcript.text)
```

- **14 languages:** Arabic, Chinese, Dutch, English, French, German, Greek, Italian, Japanese, Korean, Polish, Portuguese, Spanish and Vietnamese.
- **Two styles:** `.verbatim` keeps fillers and repetitions, `.clean` leaves them out.
- **Cancellation:** cancel the task that waits for the transcript.

Models have to be converted first. See [Development](Documentation/Development.md#convert-the-models).

## Requirements

- Apple silicon with macOS 26 or later to run the engines
- Xcode 26 or later to build

The package also builds for macOS 15, so apps can depend on it and check `MetalSupport.current` at run time.

## Documentation

- [Architecture](Documentation/Architecture.md)
- [Weight format](Documentation/WeightFormat.md)
- [Development](Documentation/Development.md)

## License

The code is available under the [MIT License](LICENSE).

Cohere Labs created the Cohere Transcribe models and released them under the Apache License 2.0. This project isn't affiliated with or endorsed by Cohere.
