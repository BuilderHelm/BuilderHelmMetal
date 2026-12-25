# Architecture

![Architecture diagram](Images/architecture.png)

The diagram shows the planned design. Edit it by opening [architecture.excalidraw](Images/architecture.excalidraw) at [excalidraw.com](https://excalidraw.com).

## Modules

| Module | Responsibility | Status |
|---|---|---|
| `MetalRuntime` | GPU device, memory, weight files, kernels, command recording and timing, and operations such as attention and convolution. Shared by every engine and unaware of any model. | Working |
| `BuilderHelmMetal` | Public Swift API and the engines, one folder each under `Engines/`. | `CohereTranscribe` transcribes audio of any length |
| `bhmetal` | Command-line tool for transcription and benchmarks. | `transcribe`, `evaluate`, `inspect`, `info`, `benchmark model` and `benchmark multiply` |
| `Tools/` | Python scripts that convert models and create reference outputs. Never shipped. | Done for both models |

`MetalRuntime` isn't public. Its declarations use Swift's `package` access level, so it can change without breaking apps.

## Decisions

### Kernels ship as source

Metal's tensor operations need a macOS 26 deployment target. Swift Package Manager compiles `.metal` files for the package's own minimum, macOS 15, where they don't build. The package therefore copies kernel sources into its resources and compiles each file on first use. macOS caches the result, so later launches skip most of that work.

### The package builds for macOS 15 but runs on macOS 26

An app that supports macOS 15 can depend on the package and check `MetalSupport.current` before loading an engine.

### The encoder's matrix products use Metal Performance Primitives

`matmul2d` runs on the GPU's neural accelerators on chips that have them. It accepts float16 and int8 weights directly, so quantized weights don't need unpacking first. Integer products accumulate in float32 because they can overflow float16 before scaling.

Each threadgroup computes a tile of the output. On an M5 the time for a tile grows in steps of 32 rows, and tiles of 64 rows are the fastest for their size. `MatrixMultiply` splits the rows accordingly.

### The decoder has its own kernels

The decoder writes one token at a time, so each step multiplies one row by every weight matrix. The time goes into reading weights from memory and into moving from one kernel to the next, about 4 microseconds each time. That leads to three choices:

- **Small weights.** `VectorMultiply` reads int4 weights and goes through them once, for up to eight rows.
- **Few kernels.** Normalization, the product, the gate and the residual connection are one kernel. So is self-attention for a new token, including its position embedding and the update of the stored keys and values.
- **A shortlist of tokens.** Scoring all 16,384 tokens with int8 weights would be a large part of each step. The engine scores them with a 2-bit copy of the embedding first, then compares the 64 best candidates with the int8 weights. In 13,755 steps on test clips, the shortlist always contained the token that the int8 weights choose.

### The GPU doesn't wait for the CPU

- The encoder's first layer starts while the CPU records the others.
- Two decoder steps are always queued. Each reads its input token from the memory where the step before it wrote it. When the transcript ends, the queued step is wasted.
- An idle GPU takes milliseconds to get going. `GPUWaker` starts a trivial kernel as soon as a clip arrives, while the CPU computes the audio features.
- Within three seconds of a model's last use, macOS unmaps its weights from the GPU. Mapping them again takes 14 ms for Nano and about 45 ms for 2.0 on an M5. After `prepare()`, the engine touches the weights once a second, which keeps them mapped until the transcription. About 12 ms remain, because the GPU also lowers its clock speed when it has nothing to do.

### Long audio is split like in the official implementation

The model takes up to 35 seconds. `CohereLongAudio` ends each part at the quietest 100 ms of its last five seconds, and joins the transcripts with a space, or without one in Chinese and Japanese. There is one difference: the last part is never shorter than two seconds, because the model does badly on tiny clips.

### Very short clips are checked for speech

The model invents words for short clips without speech, such as "Thank you." after an accidental press of a key. With silence added up to one second it rarely does, but then it gets fewer real words right. For clips of less than a second, the engine therefore runs the model on the padded clip first, only to see whether it finds speech, and takes the words from the original clip. Clips of less than 0.2 seconds are never transcribed.

This was tuned on 331 single words and 728 snippets without speech, cut from the published clips or generated. On 190 other snippets, the quiet start of FLEURS clips, invented text went from 121 (Nano) and 131 (2.0) to none. The check cost one of the 100 words each model had right.

### When the model gets stuck, it gets less audio at once

Both models can get stuck and write the same few words until they reach the token limit, for example when somebody says a word 30 times. Cohere's implementation does the same. The engine stops once a repetition has more than 10 tokens per second of audio, which is faster than people speak. It then divides the clip at a quiet place near the middle and transcribes each half, which the models usually manage. Clips under four seconds aren't divided: there it keeps what is repeated once. Repetitions that somebody could have said stay as the model wrote them.

In 78 synthetic recordings of words and phrases said 6 to 30 times, Nano got stuck in 19 and 2.0 in 12, and lost everything said afterwards. With this step, all of them kept the sentence at the end. In 4,908 clips with loud noise or no speech, it replaced 28 stuck transcripts of Nano and 21 of 2.0. It changed 1 of 11,850 other transcripts of Nano and none of 2.0. Repetitions slower than the limit still get through, mostly in clips without speech.

### The public API runs one transcription at a time

`CohereTranscribe` does all work on its own serial queue, because waiting for the GPU would block Swift's shared threads. Cancelling the task stops the transcription at the next token. Work the GPU has already started finishes first: at most 129 ms in 30 tries with 2.0 on an M5, and 28 ms with Nano.

### The Cohere engine follows the official model step by step

`CohereEncoder` turns audio features into one vector per 80 ms, and `CohereDecoder` writes the transcript one token at a time. Activations are float16. Sums, normalization, softmax and biases use float32 inside the kernels, because the model's activations span a wide range.

Each encoder stage can run on its own, so `ReferenceTests` compares every layer with the values Cohere's official implementation computes.

### Weight layout

A weight matrix holds one row per output feature, the order used by PyTorch linear layers. Quantized weights are stored with scales, one for each row or for each group of 32 weights. See [Weight format](WeightFormat.md).

### Weight files are mapped, not loaded

The GPU reads weights straight from the mapped file, so opening a model takes milliseconds and nothing is copied. macOS can drop those pages when memory is short and read them again later.
