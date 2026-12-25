# BuilderHelmMetal

Speech recognition engines for Apple silicon, written directly in Metal and Swift.

BuilderHelmMetal runs speech models on the Mac's GPU. The engine code uses only Apple's frameworks. The first engine targets [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) and [Cohere Transcribe 2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano).

> **Status: in development.** The Cohere engine works from the command line, but it has no public API or release yet.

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
