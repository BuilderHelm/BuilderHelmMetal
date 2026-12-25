---
license: apache-2.0
base_model: CohereLabs/cohere-transcribe-2.0-nano
base_model_relation: quantized
pipeline_tag: automatic-speech-recognition
library_name: builderhelm-metal
language: [ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh]
datasets: [google/fleurs]
tags: [metal, Apple-Silicon, Speech-To-Text, On-Device, Multilingual, INT8, INT4, Cohere-Transcribe]
---
# Cohere Transcribe 2 Nano · Multilingual · Metal

<div align="center">
  <img src="assets/builderhelm.png" width="160" alt="BuilderHelm"/>
</div>

<div align="center">
  <a href="https://huggingface.co/BuilderHelm"><img alt="Hugging Face: BuilderHelm" src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-BuilderHelm-ffc107?labelColor=555"/></a>
  <a href="https://github.com/BuilderHelm/BuilderHelmMetal"><img alt="GitHub: BuilderHelmMetal" src="https://img.shields.io/badge/GitHub-BuilderHelmMetal-24292f?labelColor=555&logo=github&logoColor=white"/></a>
  <a href="LICENSE"><img alt="License: Apache 2.0" src="https://img.shields.io/badge/License-Apache%202.0-blue?labelColor=555"/></a>
  <a href="https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano"><img alt="Base: Cohere Transcribe 2 Nano" src="https://img.shields.io/badge/Base-Cohere%20Transcribe%202%20Nano-39594d?labelColor=555"/></a>
</div>

Cohere Labs' [Cohere Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (450M parameters), converted for [BuilderHelmMetal](https://github.com/BuilderHelm/BuilderHelmMetal), a speech recognition engine that runs on the Mac's GPU. It transcribes 14 languages offline. The encoder has 8-bit weights and the decoder layers have 4-bit weights, so the model takes **427 MB** instead of 0.91 GB, without a measurable loss of accuracy.

[Cohere Transcribe 2](https://huggingface.co/BuilderHelm/Cohere-Transcribe-2-Metal) is larger and more accurate.

## Use it

You need a Mac with Apple silicon, macOS 26 or later, and Xcode 26 or later to build the engine.

```bash
hf download BuilderHelm/Cohere-Transcribe-2-Nano-Metal --local-dir Cohere-Transcribe-2-Nano-Metal
git clone https://github.com/BuilderHelm/BuilderHelmMetal.git
cd BuilderHelmMetal
swift run -c release bhmetal transcribe ../Cohere-Transcribe-2-Nano-Metal recording.m4a --language en
```

In an app, add the [Swift package](https://github.com/BuilderHelm/BuilderHelmMetal) and open the folder:

```swift
import BuilderHelmMetal

let recognizer = try await CohereTranscribe(modelFolder: folder)
let transcript = try await recognizer.transcribe(samples, language: .english, style: .clean)
```

The files don't work with Transformers, Core ML or MLX.

## Accuracy

Error rates on the FLEURS test set, 9,898 clips, in verbatim mode with the language given. They are word error rates, or character error rates for Chinese, Japanese and Korean. "Official" is Cohere's implementation in Transformers with the original weights. Lower is better.

| Language | Official | This model |
|---|---:|---:|
| Arabic | 10.34% | 10.37% |
| Chinese | 8.81% | 8.87% |
| Dutch | 5.11% | 5.13% |
| English | 3.93% | 3.95% |
| French | 4.73% | 4.73% |
| German | 4.10% | 4.06% |
| Greek | 7.72% | 7.73% |
| Italian | 1.92% | 1.89% |
| Japanese | 4.25% | 4.22% |
| Korean | 4.71% | 4.64% |
| Polish | 5.79% | 5.82% |
| Portuguese | 3.72% | 3.79% |
| Spanish | 2.92% | 2.92% |
| Vietnamese | 6.40% | 5.73% |
| **Average** | 5.32% | 5.28% |

Before scoring, both texts are normalized and brackets are removed, but not the words in them. Rates that were scored differently aren't comparable.

Vietnamese is better here because of one clip on which the official implementation gets stuck and repeats a word more than 150 times. The engine recovers from that.

| Other English tests | This model |
|---|---:|
| Speech 10 dB louder than background noise | 5.26% |
| Speech 5 dB louder | 9.04% |
| Speech as loud as the noise | 19.91% |
| 11 TED talks, 2.5 hours | 2.05% |

## Speed

On a Mac with an M5 and 24 GB of memory, with macOS 27:

| | |
|---|---:|
| Speed, 100 FLEURS English clips | 360 times real time |
| Median time per clip | 26 ms |
| 10-second clip after a pause, with `prepare()` | 42 ms |
| One hour of audio | 10 s |
| GPU memory | 0.49 GB |

No other chip has been measured. The M5 has matrix accelerators in its GPU that earlier chips lack, so expect those to be slower.

## Limits

- **No word timestamps.** Those parts of the original model aren't included.
- **No streaming.** The engine transcribes finished recordings of any length.
- **Short clips.** Name the language if you know it. Detection is unreliable for clips under four seconds.
- **Clips without speech.** Loud noise or background voices can still produce text.
- **Long recordings.** Rarely, the model leaves out a phrase: eight words in 2.5 hours of talks.

## Files

| File | Contents |
|---|---|
| `tensors.bin` | The weights |
| `manifest.json` | Names, types and positions of the tensors, dimensions of the model, checksum |
| `tokenizer.json` | Cohere's tokenizer, unchanged |
| `SHA256SUMS` | Checksums of all files |

The [weight format](https://github.com/BuilderHelm/BuilderHelmMetal/blob/main/Documentation/WeightFormat.md) is documented. The conversion is reproducible: with [`convert.py`](https://github.com/BuilderHelm/BuilderHelmMetal/blob/main/Tools/convert.py) you get the same files from Cohere's checkpoint at revision [`d99838e26128`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano/tree/d99838e261282b5198596c33d7a106ca66230ff0), whose `model.safetensors` has the SHA-256 `4b59b6cec716eb988ac7e2e519293d42c5ddd6c615f58914849508f6d2bedc14`.

## License

Cohere Labs created the model and released it under the [Apache License 2.0](LICENSE), which also applies to these files. [NOTICE.md](NOTICE.md) lists the changes. BuilderHelm isn't affiliated with Cohere.
