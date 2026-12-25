"""Runs Cohere's official implementation, from Transformers, as the reference for this project."""

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile
import torch
from transformers import AutoProcessor, CohereAsrV2ForConditionalGeneration
from transformers.utils import logging

from archive import Archive
from sources import source_folder

logging.disable_progress_bar()

SAMPLE_RATE = 16_000
BATCH_NORM_EPSILON = 1e-5


@dataclass
class Clip:
    name: str
    audio: Path
    language: str
    expected: str | None = None  # Cohere's published transcript, where there is one

    def samples(self) -> np.ndarray:
        samples, rate = soundfile.read(self.audio, dtype="float32")
        if rate != SAMPLE_RATE or samples.ndim != 1:
            raise ValueError(f"{self.audio} must be 16 kHz mono")
        return samples


def published_clips(model: str) -> list[Clip]:
    """The 28 clips in 14 languages that Cohere publishes with each model."""
    folder = source_folder(model) / "tests"
    samples = json.loads((folder / "samples.json").read_text(encoding="utf-8"))["samples"]
    return [
        Clip(s["sample_id"], folder / s["audio"], s["language"], s["outputs"]["verbatim"]["transcript"])
        for s in samples
    ]


class OfficialModel:
    def __init__(self, model: str):
        folder = source_folder(model)
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.processor = AutoProcessor.from_pretrained(folder)
        self.network = CohereAsrV2ForConditionalGeneration.from_pretrained(folder, dtype=torch.float32)
        self.network.to(self.device).eval()

    def inputs(self, clips: list[Clip]) -> dict[str, torch.Tensor]:
        audio, languages = [clip.samples() for clip in clips], [clip.language for clip in clips]
        prompts = self.processor.apply_transcription_request(audio, languages, tokenize=False)
        batch = self.processor(audio=audio, text=prompts, sampling_rate=SAMPLE_RATE)
        if len(batch["audio_chunk_index"]) != len(clips):
            raise ValueError("clips must be short enough to transcribe in one piece")
        return {
            name: batch[name].to(self.device)
            for name in ("input_features", "attention_mask", "decoder_input_ids")
        }

    def inputs_for(self, samples: np.ndarray, language: str | None, mode: str = "verbatim") -> dict[str, torch.Tensor]:
        """The network's inputs for one piece of audio in any mode. Without a language, the model detects it."""
        request = self.processor.apply_transcription_request(samples, language=language, transcript_mode=mode)
        return {
            name: request[name].to(self.device)
            for name in ("input_features", "attention_mask", "decoder_input_ids")
        }

    @torch.no_grad()
    def transcribe(self, clips: list[Clip], batch_size: int) -> Iterator[tuple[Clip, str]]:
        for start in range(0, len(clips), batch_size):
            batch = clips[start : start + batch_size]
            tokens = self.network.generate(**self.inputs(batch))
            texts = self.processor.tokenizer.batch_decode(tokens, skip_special_tokens=True)
            yield from zip(batch, [text.strip() for text in texts])


@torch.no_grad()
def load_archive(network: CohereAsrV2ForConditionalGeneration, archive: Archive) -> None:
    """Replaces every weight of the network with the converted ones.

    The weights are cleared first, so one that is missing from the archive makes the output NaN
    instead of passing unnoticed. This mapping is written against the official module names,
    separately from the converter's, so a mistake in either shows up as a wrong transcript.
    """
    model = network.model
    for tensor in [*model.parameters(), *(b for n, b in model.named_buffers() if ".norm.running" in n)]:
        tensor.fill_(torch.nan)

    def vector(parameter, name):
        values = torch.from_numpy(np.array(archive[name]))
        assert parameter.shape == values.shape, name
        parameter.copy_(values)

    def matrices(name, *layers):
        rows = torch.from_numpy(archive.matrix(name)).split([len(layer.weight) for layer in layers])
        for layer, values in zip(layers, rows):
            layer.weight.copy_(values.view_as(layer.weight))

    def biases(name, *layers):
        values = torch.from_numpy(np.array(archive[name])).split([len(layer.bias) for layer in layers])
        for layer, value in zip(layers, values):
            layer.bias.copy_(value)

    encoder, name = model.encoder, "encoder.subsampling"
    layers = encoder.subsampler.layers
    for part, layer in [("input", layers[0]), ("depthwise1", layers[2]), ("depthwise2", layers[5])]:
        kernel = torch.from_numpy(np.array(archive[f"{name}.{part}.kernel"]))
        layer.weight.copy_(kernel.permute(2, 0, 1)[:, None])
        biases(f"{name}.{part}.bias", layer)
    for part, layer in [("pointwise1", layers[3]), ("pointwise2", layers[6])]:
        matrices(f"{name}.{part}", layer)
        biases(f"{name}.{part}.bias", layer)
    projection = encoder.subsampler.linear
    channels = layers[6].out_channels
    columns = torch.from_numpy(archive.matrix(f"{name}.projection"))
    projection.weight.copy_(columns.unflatten(1, (-1, channels)).transpose(1, 2).flatten(1))
    biases(f"{name}.projection.bias", projection)

    for index, layer in enumerate(encoder.layers):
        name = f"encoder.layers.{index}"
        for part, module, norm in [
            ("feedForward1", layer.feed_forward1, layer.norm_feed_forward1),
            ("feedForward2", layer.feed_forward2, layer.norm_feed_forward2),
        ]:
            vector(norm.weight, f"{name}.{part}.norm")
            matrices(f"{name}.{part}.input", module.gate_proj, module.up_proj)
            biases(f"{name}.{part}.input.bias", module.gate_proj, module.up_proj)
            matrices(f"{name}.{part}.output", module.down_proj)
            biases(f"{name}.{part}.output.bias", module.down_proj)
        attention = layer.self_attn
        vector(layer.norm_self_att.weight, f"{name}.attention.norm")
        matrices(f"{name}.attention.input", attention.q_proj, attention.k_proj, attention.v_proj)
        vector(attention.q_norm.weight, f"{name}.attention.queryNorm")
        vector(attention.k_norm.weight, f"{name}.attention.keyNorm")
        matrices(f"{name}.attention.output", attention.o_proj)
        biases(f"{name}.attention.output.bias", attention.o_proj)
        convolution = layer.conv
        vector(layer.norm_conv.weight, f"{name}.convolution.norm")
        matrices(f"{name}.convolution.input", convolution.pointwise_conv1)
        biases(f"{name}.convolution.input.bias", convolution.pointwise_conv1)
        kernel = torch.from_numpy(np.array(archive[f"{name}.convolution.depthwise.kernel"]))
        convolution.depthwise_conv.weight.copy_(kernel.T[:, None])
        biases(f"{name}.convolution.depthwise.bias", convolution.depthwise_conv)
        matrices(f"{name}.convolution.output", convolution.pointwise_conv2)
        biases(f"{name}.convolution.output.bias", convolution.pointwise_conv2)
        # The archive has batch normalization built into the depthwise convolution.
        convolution.norm.weight.fill_(1)
        convolution.norm.bias.fill_(0)
        convolution.norm.running_mean.fill_(0)
        convolution.norm.running_var.fill_(1 - BATCH_NORM_EPSILON)
    vector(encoder.out_norm.weight, "encoder.outputNorm")

    decoder = model.decoder
    matrices("decoder.encoderProjection", model.multi_modal_projector.linear)
    matrices("decoder.embedding", decoder.embed_tokens)
    for index, layer in enumerate(decoder.layers):
        name = f"decoder.layers.{index}"
        own, cross, feed_forward = layer.self_attn, layer.encoder_attn, layer.mlp
        vector(layer.input_layernorm.weight, f"{name}.selfAttention.norm")
        matrices(f"{name}.selfAttention.input", own.q_proj, own.k_proj, own.v_proj)
        vector(own.q_norm.weight, f"{name}.selfAttention.queryNorm")
        vector(own.k_norm.weight, f"{name}.selfAttention.keyNorm")
        matrices(f"{name}.selfAttention.output", own.o_proj)
        vector(layer.post_attention_layernorm.weight, f"{name}.crossAttention.norm")
        matrices(f"{name}.crossAttention.query", cross.q_proj)
        matrices(f"{name}.crossAttention.memory", cross.k_proj, cross.v_proj)
        vector(cross.q_norm.weight, f"{name}.crossAttention.queryNorm")
        vector(cross.k_norm.weight, f"{name}.crossAttention.keyNorm")
        matrices(f"{name}.crossAttention.output", cross.o_proj)
        vector(layer.final_layernorm.weight, f"{name}.feedForward.norm")
        matrices(f"{name}.feedForward.input", feed_forward.gate_proj, feed_forward.up_proj)
        matrices(f"{name}.feedForward.output", feed_forward.down_proj)
    vector(decoder.norm.weight, "decoder.outputNorm")

    if missing := [n for n, p in model.named_parameters() if p.isnan().any()]:
        raise ValueError(f"the archive has no weights for {missing}")
