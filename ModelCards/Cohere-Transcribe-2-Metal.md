---
license: apache-2.0
base_model: CohereLabs/cohere-transcribe-2.0
base_model_relation: quantized
pipeline_tag: automatic-speech-recognition
library_name: builderhelm-metal
language: [ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh]
datasets: [google/fleurs]
tags: [metal, Apple-Silicon, Speech-To-Text, On-Device, Multilingual, INT8, INT4, Cohere-Transcribe]
---
# Cohere Transcribe 2 · Multilingual · Metal

<div align="center">
  <img src="assets/builderhelm.png" width="160" alt="BuilderHelm"/>
</div>

<div align="center">
  <a href="https://huggingface.co/BuilderHelm"><img alt="Hugging Face: BuilderHelm" src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-BuilderHelm-ffc107?labelColor=555"/></a>
  <a href="https://github.com/BuilderHelm/BuilderHelmMetal"><img alt="GitHub: BuilderHelmMetal" src="https://img.shields.io/badge/GitHub-BuilderHelmMetal-24292f?labelColor=555&logo=github&logoColor=white"/></a>
  <a href="LICENSE"><img alt="License: Apache 2.0" src="https://img.shields.io/badge/License-Apache%202.0-blue?labelColor=555"/></a>
  <a href="https://huggingface.co/CohereLabs/cohere-transcribe-2.0"><img alt="Base: Cohere Transcribe 2" src="https://img.shields.io/badge/Base-Cohere%20Transcribe%202-39594d?labelColor=555"/></a>
</div>

Cohere Labs' [Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (2B parameters), converted for [BuilderHelmMetal](https://github.com/BuilderHelm/BuilderHelmMetal), a speech recognition engine that runs on the Mac's GPU. It transcribes 14 languages offline. The encoder has 8-bit weights and the decoder layers have 4-bit weights, so the model takes **2.09 GB** instead of 4.29 GB, without a measurable loss of accuracy.

[Cohere Transcribe 2 Nano](https://huggingface.co/BuilderHelm/Cohere-Transcribe-2-Nano-Metal) is almost three times as fast and a fifth of the size.

## Use it

You need a Mac with Apple silicon, macOS 26 or later, and Xcode 26 or later to build the engine.

```bash
hf download BuilderHelm/Cohere-Transcribe-2-Metal --local-dir Cohere-Transcribe-2-Metal
git clone https://github.com/BuilderHelm/BuilderHelmMetal.git
cd BuilderHelmMetal
swift run -c release bhmetal transcribe ../Cohere-Transcribe-2-Metal recording.m4a --language en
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
| Arabic | 9.20% | 9.11% |
| Chinese | 6.82% | 6.83% |
| Dutch | 3.54% | 3.57% |
| English | 2.92% | 2.90% |
| French | 3.12% | 3.11% |
| German | 2.71% | 2.71% |
| Greek | 4.38% | 4.41% |
| Italian | 1.36% | 1.37% |
| Japanese | 2.30% | 2.31% |
| Korean | 4.00% | 3.98% |
| Polish | 2.81% | 2.75% |
| Portuguese | 2.87% | 2.90% |
| Spanish | 2.23% | 2.25% |
| Vietnamese | 3.65% | 3.63% |
| **Average** | 3.71% | 3.70% |

Before scoring, both texts are normalized and brackets are removed, but not the words in them. Rates that were scored differently aren't comparable.

| Other English tests | This model |
|---|---:|
| Speech 10 dB louder than background noise | 3.63% |
| Speech 5 dB louder | 6.49% |
| Speech as loud as the noise | 14.79% |
| 11 TED talks, 2.5 hours | 1.95% |

## Speed

On a Mac with an M5 and 24 GB of memory, with macOS 27:

| | |
|---|---:|
| Speed, 100 FLEURS English clips | 127 times real time |
| Median time per clip | 71 ms |
| 10-second clip after a pause, with `prepare()` | 87 ms |
| One hour of audio | 28 s |
| GPU memory | 2.18 GB |

No other chip has been measured. The M5 has matrix accelerators in its GPU that earlier chips lack, so expect those to be slower.

## Limits

- **No word timestamps.** Those parts of the original model aren't included.
- **No streaming.** The engine transcribes finished recordings of any length.
- **Short clips.** Name the language if you know it. Detection is unreliable for clips under four seconds.
- **Clips without speech.** Loud noise or background voices can still produce text.

## Files

| File | Contents |
|---|---|
| `tensors.bin` | The weights |
| `manifest.json` | Names, types and positions of the tensors, dimensions of the model, checksum |
| `tokenizer.json` | Cohere's tokenizer, unchanged |
| `SHA256SUMS` | Checksums of all files |

The [weight format](https://github.com/BuilderHelm/BuilderHelmMetal/blob/main/Documentation/WeightFormat.md) is documented. The conversion is reproducible: with [`convert.py`](https://github.com/BuilderHelm/BuilderHelmMetal/blob/main/Tools/convert.py) you get the same files from Cohere's checkpoint at revision [`e7a14c47621a`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0/tree/e7a14c47621a0b2f905fe22e42f601ac0e218201), whose `model.safetensors` has the SHA-256 `fa297096a0ca09110b7d21c89a8987ed5e8bfbd377809221dd45f0da11319e30`.

## License

Cohere Labs created the model and released it under the [Apache License 2.0](LICENSE), which also applies to these files. [NOTICE.md](NOTICE.md) lists the changes. BuilderHelm isn't affiliated with Cohere.
