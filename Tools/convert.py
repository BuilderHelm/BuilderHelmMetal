"""Converts an official Cohere Transcribe 2 checkpoint into a tensor archive for the engine.

    uv run convert.py cohere-transcribe-2.0-nano --precision int8

Matrices that always see the same input are joined, so the engine multiplies once: query, key and
value, and the two halves of each gated feed-forward layer. Batch normalization is folded into the
convolution before it. Every checkpoint tensor must be converted or listed in `UNUSED`; anything
unexpected stops the conversion.
"""

import argparse
import json
import re
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from archive import ArchiveWriter, file_sha256
from sources import SOURCES, converted_folder, source_folder

# Element types of (encoder matrices, decoder layer matrices, embedding and encoder projection).
# The embedding also produces the output logits, which makes it the most sensitive decoder matrix.
PRECISIONS = {
    "float16": ("float16", "float16", "float16"),
    "int8": ("int8", "int8", "int8"),
    "int8-int4": ("int8", "int4", "int8"),
}

BATCH_NORM_EPSILON = 1e-5  # PyTorch's default, which the checkpoint relies on

UNUSED = [
    r"aux_ctc\..*",  # word timestamp heads
    r"preprocessor\.featurizer\.(fb|window)",  # computed by the audio front end
    r"encoder\.layers\.\d+\.conv\.batch_norm\.num_batches_tracked",  # training only
]


# int4 weights share a scale in groups of this size. One scale for a whole row is too coarse for them.
INT4_GROUP = 32


def quantize(matrix: torch.Tensor, element_type: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Rounds a matrix to integers. Returns them with one scale per row, or per group for int4."""
    if element_type == "int4":
        values, scale = quantize_int4(matrix.reshape(-1, INT4_GROUP))
        return values.view_as(matrix), scale.view(len(matrix), -1)
    if element_type == "int2":
        return quantize_int2(matrix)
    return quantize_rows(matrix, 127)


def quantize_int4(groups: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Rounds each group to integers between -8 and 7 times the scale with the least squared error.

    There is one more step below zero than above it. A negative scale turns that around, for groups
    whose largest weight is positive.
    """
    largest = groups.gather(1, groups.abs().argmax(dim=1, keepdim=True))
    best_error = torch.full_like(largest, torch.inf)
    best_scale = best_values = None
    for fraction in torch.linspace(1.15, 0.5, 66).tolist():
        for sign in (-1, 1):
            # The engine stores these scales as float16, so round with exactly those.
            scale = (largest * fraction / 8 * sign).half().float()
            scale = torch.where(scale.abs() < 2.0**-24, 2.0**-24, scale)
            values = (groups / scale).round().clamp(-8, 7)
            error = (values * scale - groups).square().sum(dim=1, keepdim=True)
            if best_scale is None:
                best_scale, best_values = scale, values
            better = error < best_error
            best_error = torch.where(better, error, best_error)
            best_scale = torch.where(better, scale, best_scale)
            best_values = torch.where(better, values, best_values)
    return best_values.to(torch.int8), best_scale[:, 0]


def quantize_int2(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Rounds each row to -3, -1, 1 or 3 times one scale, starting from a guess and refining it."""
    magnitude = matrix.abs()
    scale = magnitude.mean(dim=1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny) / 2
    for _ in range(20):
        steps = torch.where(magnitude > 2 * scale, 3.0, 1.0)
        scale = (steps * magnitude).sum(dim=1, keepdim=True) / steps.square().sum(dim=1, keepdim=True)
    return torch.where(matrix < 0, -steps, steps).to(torch.int8), scale[:, 0]


def quantize_rows(matrix: torch.Tensor, limit: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Rounds each row to integers between -limit and limit and returns them with one scale per row.

    The largest value alone gives a poor scale when a row has outliers, so this tries smaller ones
    that clip them and keeps the scale with the least squared error.
    """
    largest = matrix.abs().amax(dim=1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny)
    best_error = torch.full_like(largest, torch.inf)
    best_scale = largest / limit
    for fraction in torch.linspace(1.0, 0.3, 57).tolist():
        scale = largest * fraction / limit
        rounded = (matrix / scale).round().clamp(-limit, limit)
        error = (rounded * scale - matrix).square().sum(dim=1, keepdim=True)
        better = error < best_error
        best_error = torch.where(better, error, best_error)
        best_scale = torch.where(better, scale, best_scale)
    return (matrix / best_scale).round().clamp(-limit, limit).to(torch.int8), best_scale[:, 0]


class Converter:
    def __init__(self, checkpoint, writer: ArchiveWriter, precision: str):
        self._checkpoint = checkpoint
        self._writer = writer
        self._encoder_type, self._decoder_type, self._embedding_type = PRECISIONS[precision]
        self._remaining = set(checkpoint.keys())
        self._device = "mps" if torch.backends.mps.is_available() else "cpu"

    def convert(self, encoder_layers: int, decoder_layers: int) -> None:
        self._subsampling()
        for index in range(encoder_layers):
            self._encoder_layer(f"encoder.layers.{index}")
        self._vector("encoder.outputNorm", "encoder.final_norm.weight")

        decoder = "transf_decoder._decoder"
        self._matrix("decoder.encoderProjection", [f"{decoder}.encoder_bridge.weight"], self._embedding_type)
        embedding = self._take(f"{decoder}.embedding.token_embedding.weight")
        self._write_matrix("decoder.embedding", embedding, self._embedding_type)
        if self._embedding_type == "int8":
            # A small copy for finding likely tokens quickly. The other one decides between them.
            self._write_matrix("decoder.embedding.shortlist", embedding, "int2")
        for index in range(decoder_layers):
            self._decoder_layer(f"decoder.layers.{index}", f"{decoder}.layers.{index}")
        self._vector("decoder.outputNorm", f"{decoder}.final_norm.weight")
        self._finish()

    def convert_clean_layers(self, decoder_layers: int) -> None:
        """Adds decoder layers for clean transcripts, from a checkpoint that holds nothing else."""
        for index in range(decoder_layers):
            self._decoder_layer(f"decoder.cleanLayers.{index}", f"transf_decoder._decoder.layers.{index}")
        self._finish()

    def _finish(self) -> None:
        unexpected = [name for name in self._remaining if not any(re.fullmatch(p, name) for p in UNUSED)]
        if unexpected:
            raise ValueError(f"unexpected checkpoint tensors: {sorted(unexpected)}")

    def _subsampling(self) -> None:
        source, target = "encoder.pre_encode", "encoder.subsampling"
        # Kernels are stored height x width x channels: the engine keeps channels contiguous.
        for name, index in [("input", 0), ("depthwise1", 2), ("depthwise2", 5)]:
            kernel = self._take(f"{source}.conv.{index}.weight")
            self._write_vector(f"{target}.{name}.kernel", kernel.squeeze(1).permute(1, 2, 0))
            self._vector(f"{target}.{name}.bias", f"{source}.conv.{index}.bias")
        for name, index in [("pointwise1", 3), ("pointwise2", 6)]:
            self._matrix(f"{target}.{name}", [f"{source}.conv.{index}.weight"], self._encoder_type)
            self._vector(f"{target}.{name}.bias", f"{source}.conv.{index}.bias")
        # The checkpoint flattens channels x frequencies. Reorder the columns to frequencies x
        # channels, which is how the engine's activations already lie in memory.
        projection = self._take(f"{source}.out.weight")
        channels = kernel.shape[0]
        projection = projection.unflatten(1, (channels, -1)).transpose(1, 2).flatten(1)
        self._write_matrix(f"{target}.projection", projection, self._encoder_type)
        self._vector(f"{target}.projection.bias", f"{source}.out.bias")

    def _encoder_layer(self, name: str) -> None:
        for source, target in [("feed_forward1", "feedForward1"), ("feed_forward2", "feedForward2")]:
            self._vector(f"{name}.{target}.norm", f"{name}.norm_{source}.weight")
            inputs = [f"{name}.{source}.gate_proj", f"{name}.{source}.up_proj"]
            self._matrix(f"{name}.{target}.input", [f"{i}.weight" for i in inputs], self._encoder_type)
            self._vector(f"{name}.{target}.input.bias", *[f"{i}.bias" for i in inputs])
            self._matrix(f"{name}.{target}.output", [f"{name}.{source}.down_proj.weight"], self._encoder_type)
            self._vector(f"{name}.{target}.output.bias", f"{name}.{source}.down_proj.bias")

        attention = f"{name}.self_attn"
        self._vector(f"{name}.attention.norm", f"{name}.norm_self_att.weight")
        self._matrix(
            f"{name}.attention.input", [f"{attention}.linear_{p}.weight" for p in "qkv"], self._encoder_type)
        self._vector(f"{name}.attention.queryNorm", f"{attention}.q_norm.weight")
        self._vector(f"{name}.attention.keyNorm", f"{attention}.k_norm.weight")
        self._matrix(f"{name}.attention.output", [f"{attention}.linear_out.weight"], self._encoder_type)
        self._vector(f"{name}.attention.output.bias", f"{attention}.linear_out.bias")

        convolution, target = f"{name}.conv", f"{name}.convolution"
        self._vector(f"{target}.norm", f"{name}.norm_conv.weight")
        self._matrix(f"{target}.input", [f"{convolution}.pointwise_conv1.weight"], self._encoder_type)
        self._vector(f"{target}.input.bias", f"{convolution}.pointwise_conv1.bias")
        kernel, bias = self._folded_depthwise(convolution)
        self._write_vector(f"{target}.depthwise.kernel", kernel.squeeze(1).transpose(0, 1))
        self._write_vector(f"{target}.depthwise.bias", bias)
        self._matrix(f"{target}.output", [f"{convolution}.pointwise_conv2.weight"], self._encoder_type)
        self._vector(f"{target}.output.bias", f"{convolution}.pointwise_conv2.bias")

    def _folded_depthwise(self, convolution: str) -> tuple[torch.Tensor, torch.Tensor]:
        """The depthwise convolution with the batch normalization that follows it built in."""
        kernel = self._take(f"{convolution}.depthwise_conv.weight").double()
        bias = self._take(f"{convolution}.depthwise_conv.bias").double()
        norm = f"{convolution}.batch_norm"
        mean = self._take(f"{norm}.running_mean").double()
        variance = self._take(f"{norm}.running_var").double()
        gain = self._take(f"{norm}.weight").double() / (variance + BATCH_NORM_EPSILON).sqrt()
        offset = self._take(f"{norm}.bias").double()
        return kernel * gain[:, None, None], (bias - mean) * gain + offset

    def _decoder_layer(self, name: str, source: str) -> None:
        for attention, norm, target in [
            ("self_attention", "self_norm", "selfAttention"),
            ("cross_attention", "cross_norm", "crossAttention"),
        ]:
            weights = {p: f"{source}.{attention}.{p}_proj.weight" for p in "qkvo"}
            self._vector(f"{name}.{target}.norm", f"{source}.{norm}.weight")
            if attention == "self_attention":
                self._matrix(f"{name}.{target}.input", [weights[p] for p in "qkv"], self._decoder_type)
            else:
                # Keys and values come from the encoder and are computed once per clip.
                self._matrix(f"{name}.{target}.query", [weights["q"]], self._decoder_type)
                memory_type = "int8" if self._decoder_type == "int4" else self._decoder_type
                self._matrix(f"{name}.{target}.memory", [weights["k"], weights["v"]], memory_type)
            self._vector(f"{name}.{target}.queryNorm", f"{source}.{attention}.q_norm.weight")
            self._vector(f"{name}.{target}.keyNorm", f"{source}.{attention}.k_norm.weight")
            self._matrix(f"{name}.{target}.output", [weights["o"]], self._decoder_type)

        feed_forward = f"{source}.ffn"
        self._vector(f"{name}.feedForward.norm", f"{source}.ffn_norm.weight")
        self._matrix(
            f"{name}.feedForward.input",
            [f"{feed_forward}.gate_proj.weight", f"{feed_forward}.up_proj.weight"], self._decoder_type)
        self._matrix(f"{name}.feedForward.output", [f"{feed_forward}.down_proj.weight"], self._decoder_type)

    def _take(self, name: str) -> torch.Tensor:
        self._remaining.remove(name)
        return self._checkpoint.get_tensor(name).float()

    def _vector(self, target: str, *sources: str) -> None:
        self._write_vector(target, torch.cat([self._take(name) for name in sources]))

    def _write_vector(self, target: str, values: torch.Tensor) -> None:
        self._write(target, values.float(), "float32")

    def _matrix(self, target: str, sources: list[str], element_type: str) -> None:
        # flatten drops the width-1 kernel of pointwise convolutions, which are matrix products.
        self._write_matrix(target, torch.cat([self._take(name).flatten(1) for name in sources]), element_type)

    def _write_matrix(self, target: str, matrix: torch.Tensor, element_type: str) -> None:
        if element_type == "float16":
            values, scale = matrix.half(), torch.ones(len(matrix))
        else:
            values, scale = quantize(matrix.to(self._device), element_type)
        self._write(f"{target}.weight", values, element_type)
        self._write(f"{target}.scale", scale, "float16" if element_type == "int4" else "float32")

    def _write(self, name: str, values: torch.Tensor, element_type: str) -> None:
        array = values.cpu().numpy()
        if not np.isfinite(array).all():
            raise ValueError(f"{name} has values that {element_type} can't hold")
        self._writer.add(name, array, element_type)


def architecture(config: dict) -> dict:
    """The dimensions the engine needs, read from the official configuration."""
    encoder, decoder = config["encoder_config"], config["decoder_config"]
    if (encoder["qk_norm"], encoder["hidden_act"], decoder["hidden_act"]) != (True, "silu", "silu"):
        raise ValueError("this checkpoint uses an architecture the engine doesn't support")
    return {
        "melBins": encoder["num_mel_bins"],
        "subsamplingFactor": encoder["subsampling_factor"],
        "subsamplingChannels": encoder["subsampling_conv_channels"],
        "normEpsilon": encoder["rms_norm_eps"],
        "encoder": {
            "layers": encoder["num_hidden_layers"],
            "width": encoder["hidden_size"],
            "feedForwardWidth": encoder["intermediate_size"],
            "heads": encoder["num_attention_heads"],
            "headWidth": encoder["hidden_size"] // encoder["num_attention_heads"],
            "convolutionKernel": encoder["conv_kernel_size"],
            "ropeTheta": encoder["rope_parameters"]["rope_theta"],
        },
        "decoder": {
            "layers": decoder["num_hidden_layers"],
            "width": decoder["hidden_size"],
            "feedForwardWidth": decoder["intermediate_size"],
            "heads": decoder["num_attention_heads"],
            "keyValueHeads": decoder["num_key_value_heads"],
            "headWidth": decoder["head_dim"],
            "ropeTheta": decoder["rope_parameters"]["rope_theta"],
            "vocabularySize": decoder["vocab_size"],
            "maximumTokens": decoder["max_position_embeddings"],
        },
        "tokens": {
            "start": config["decoder_start_token_id"],
            "end": config["eos_token_id"],
            "padding": config["pad_token_id"],
        },
    }


def convert(model: str, precision: str, output: Path) -> None:
    started = time.monotonic()
    source, folder = SOURCES[model], source_folder(model)
    weights = folder / "model.safetensors"
    # A fine-tuned model can have separate decoder layers for clean transcripts.
    clean_layers = folder / "clean-layers.safetensors" if "cleanLayersSHA256" in source else None
    for file, checksum in [(weights, source["sha256"]), (clean_layers, source.get("cleanLayersSHA256"))]:
        if file and file_sha256(file) != checksum:
            raise SystemExit(f"{file} doesn't match the pinned checksum; run sources.py again")

    config = json.loads((folder / "config.json").read_text())
    shape = architecture(config)
    writer = ArchiveWriter(output)
    with safe_open(weights, "pt") as checkpoint, torch.no_grad():
        Converter(checkpoint, writer, precision).convert(shape["encoder"]["layers"], shape["decoder"]["layers"])
    if clean_layers:
        with safe_open(clean_layers, "pt") as checkpoint, torch.no_grad():
            Converter(checkpoint, writer, precision).convert_clean_layers(shape["decoder"]["layers"])
    tokenizer = output / "tokenizer.json"
    shutil.copyfile(folder / "tokenizer.json", tokenizer)
    writer.finish({
        "model": model,
        "precision": precision,
        "source": source,
        "architecture": shape,
        "tokenizer": {"file": tokenizer.name, "sha256": file_sha256(tokenizer)},
    })
    size = sum(file.stat().st_size for file in output.iterdir())
    print(f"{output.name}: {size / 1e9:.2f} GB in {time.monotonic() - started:.0f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", choices=SOURCES)
    parser.add_argument("--precision", choices=PRECISIONS, required=True)
    parser.add_argument("--output", type=Path, help="default: Models/converted/<model>-<precision>")
    options = parser.parse_args()
    convert(options.model, options.precision, options.output or converted_folder(options.model, options.precision))
