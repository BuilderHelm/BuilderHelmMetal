# Architecture

![Architecture diagram](Images/architecture.png)

The diagram shows the planned design. Edit it by opening [architecture.excalidraw](Images/architecture.excalidraw) at [excalidraw.com](https://excalidraw.com).

## Modules

| Module | Responsibility | Status |
|---|---|---|
| `MetalRuntime` | GPU device, memory, weight files, kernels, command recording and timing, and operations such as attention and convolution. Shared by every engine and unaware of any model. | Working |
| `BuilderHelmMetal` | Public Swift API and the engines, one folder each under `Engines/`. | The Cohere engine transcribes clips of up to 35 seconds. No public API yet |
| `bhmetal` | Command-line tool for transcription and benchmarks. | `transcribe`, `evaluate`, `inspect`, `info` and `benchmark multiply` |
| `Tools/` | Python scripts that convert models and create reference outputs. Never shipped. | Done for both models |

`MetalRuntime` isn't public. Its declarations use Swift's `package` access level, so it can change without breaking apps.

## Decisions

### Kernels ship as source

Metal's tensor operations need a macOS 26 deployment target. Swift Package Manager compiles `.metal` files for the package's own minimum, macOS 15, where they don't build. The package therefore copies kernel sources into its resources and compiles each file on first use. macOS caches the result, so later launches skip most of that work.

### The package builds for macOS 15 but runs on macOS 26

An app that supports macOS 15 can depend on the package and check `MetalSupport.current` before loading an engine.

### Matrix products use Metal Performance Primitives

`matmul2d` runs on the GPU's neural accelerators on chips that have them. It accepts float16, int8 and int4 weights directly, so quantized weights don't need unpacking first. Integer products accumulate in float32 because they can overflow float16 before scaling.

### The Cohere engine follows the official model step by step

`CohereEncoder` turns audio features into one vector per 80 ms, and `CohereDecoder` writes the transcript one token at a time. Activations are float16. Sums, normalization, softmax and biases use float32 inside the kernels, because the model's activations span a wide range.

Each encoder stage can run on its own, so `ReferenceTests` compares every layer with the values Cohere's official implementation computes.

### Weight layout

A weight matrix holds one row per output feature, the order used by PyTorch linear layers. int4 stores two values per byte, with the lower-indexed value in the low four bits. Each output feature has one float32 scale. See [Weight format](WeightFormat.md).

### Weight files are mapped, not loaded

The GPU reads weights straight from the mapped file, so opening a model takes milliseconds and nothing is copied. macOS can drop those pages when memory is short and read them again later.
