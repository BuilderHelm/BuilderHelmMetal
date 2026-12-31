import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import CohereAsrV2Config, CohereAsrV2ForConditionalGeneration

from archive import Archive, ArchiveWriter
from convert import Converter, quantize
from official import load_archive

LAYERS = 2


@pytest.fixture(scope="module")
def network() -> CohereAsrV2ForConditionalGeneration:
    """The official architecture, small and with random weights. Every width differs, so mixing two up fails."""
    torch.manual_seed(1)
    config = CohereAsrV2Config(
        encoder_config={
            "model_type": "cohere_asr_v2_encoder", "hidden_size": 48, "num_hidden_layers": LAYERS,
            "num_attention_heads": 4, "num_key_value_heads": 4, "intermediate_size": 80,
            "subsampling_conv_channels": 20, "num_mel_bins": 32, "attention_bias": False, "mlp_bias": True,
            "convolution_bias": True, "conv_kernel_size": 9,
        },
        decoder_config={
            "model_type": "cohere_asr_v2_decoder", "vocab_size": 100, "hidden_size": 64,
            "num_hidden_layers": LAYERS, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
            "intermediate_size": 96, "encoder_hidden_size": 48,
        },
        alignment_head_config={
            "model_type": "cohere_asr_v2_alignment_head", "word_timestamp_layer": 0, "word_boundary_layer": 1,
            "vocab_size": 30, "hidden_size": 16,
        },
        vocab_size=100, decoder_start_token_id=5,
    )
    network = CohereAsrV2ForConditionalGeneration(config).eval()
    with torch.no_grad():
        for parameter in network.model.parameters():
            parameter.add_(torch.randn_like(parameter) * 0.05)
        for layer in network.model.encoder.layers:
            layer.conv.norm.running_mean.normal_()
            layer.conv.norm.running_var.uniform_(0.01, 4)
    return network


@pytest.fixture(scope="module")
def checkpoint(network, tmp_path_factory):
    folder = tmp_path_factory.mktemp("checkpoint")
    network.save_pretrained(folder)
    # A network that wasn't loaded from a checkpoint is saved with a prefix that Cohere's files don't have.
    path = folder / "model.safetensors"
    save_file({name.removeprefix("model."): tensor for name, tensor in load_file(path).items()}, path)
    return path


def convert(checkpoint, folder, precision) -> Archive:
    writer = ArchiveWriter(folder)
    with safe_open(checkpoint, "pt") as tensors:
        Converter(tensors, writer, precision).convert(LAYERS, LAYERS)
    writer.finish({})
    return Archive(folder)


def outputs(network) -> torch.Tensor:
    generator = torch.Generator().manual_seed(2)
    features = torch.randn(1, 96, 32, generator=generator)
    with torch.no_grad():
        return network(
            input_features=features, attention_mask=torch.ones(1, 96, dtype=torch.long),
            decoder_input_ids=torch.tensor([[5, 17, 60, 99]])).logits


@pytest.mark.parametrize("precision, tolerance", [("float16", 1e-2), ("int8", 1e-1), ("int8-int4", 2e-1)])
def test_converted_weights_give_the_original_output(network, checkpoint, tmp_path, precision, tolerance):
    expected = outputs(network)
    copy = CohereAsrV2ForConditionalGeneration(network.config).eval()
    load_archive(copy, convert(checkpoint, tmp_path, precision))
    actual = outputs(copy)
    error = (actual - expected).norm() / expected.norm()
    assert error < tolerance


def test_stops_at_tensors_it_does_not_know(checkpoint, tmp_path):
    tensors = load_file(checkpoint)
    tensors["encoder.surprise.weight"] = torch.zeros(2)
    save_file(tensors, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="surprise"):
        convert(tmp_path / "model.safetensors", tmp_path / "archive", "float16")


def test_clean_layers_are_added_beside_the_others(checkpoint, tmp_path):
    prefix = "transf_decoder._decoder.layers."
    layers = {name: tensor * 1.5 for name, tensor in load_file(checkpoint).items() if name.startswith(prefix)}
    tuned = tmp_path / "clean-layers.safetensors"
    save_file(layers, tuned)
    save_file({**load_file(checkpoint), **layers}, tmp_path / "whole.safetensors")

    writer = ArchiveWriter(tmp_path / "both")
    with safe_open(checkpoint, "pt") as tensors:
        Converter(tensors, writer, "int8-int4").convert(LAYERS, LAYERS)
    with safe_open(tuned, "pt") as tensors:
        Converter(tensors, writer, "int8-int4").convert_clean_layers(LAYERS)
    writer.finish({})
    both = Archive(tmp_path / "both")

    # Each style gets exactly what a model of its own would have.
    verbatim = convert(checkpoint, tmp_path / "verbatim", "int8-int4")
    clean = convert(tmp_path / "whole.safetensors", tmp_path / "clean", "int8-int4")
    added = {name for name in both.tensors if name.startswith("decoder.cleanLayers.")}
    assert both.tensors.keys() - added == verbatim.tensors.keys()
    assert {name.replace("cleanLayers", "layers") for name in added} == {
        name for name in clean.tensors if name.startswith("decoder.layers.")}
    assert all((both[name] == verbatim[name]).all() for name in verbatim.tensors)
    assert all((both[name] == clean[name.replace("cleanLayers", "layers")]).all() for name in added)


def test_clean_layers_come_alone(checkpoint, tmp_path):
    with safe_open(checkpoint, "pt") as tensors, pytest.raises(ValueError, match="unexpected"):
        Converter(tensors, ArchiveWriter(tmp_path), "float16").convert_clean_layers(LAYERS)


@pytest.mark.parametrize("element_type, limit", [("int8", 127), ("int4", 8)])
def test_quantize_keeps_every_row_close(element_type, limit):
    torch.manual_seed(3)
    matrix = torch.randn(32, 256) * torch.logspace(-3, 1, 32)[:, None]
    values, scale = quantize(matrix, element_type)
    assert values.abs().max() <= limit
    scale = scale.reshape(32, -1).repeat_interleave(256 // scale.reshape(32, -1).shape[1], dim=1)
    plain_scale = matrix.abs().amax(1) / {"int8": 127, "int4": 7}[element_type]
    plain = (matrix / plain_scale[:, None]).round() * plain_scale[:, None]
    error = (values * scale - matrix).norm(dim=1)
    assert (error <= (plain - matrix).norm(dim=1) * 1.0001).all()


def test_int4_uses_the_extra_step_on_either_side():
    # One value is as large as the others together, so its sign decides which way the range points.
    for largest in (-8.0, 8.0):
        group = torch.tensor([[largest] + [1.0, -2.0, 3.0, -4.0] * 7 + [0.0, 5.0, -6.0]])
        values, scale = quantize(group, "int4")
        assert torch.equal(values * scale, group) and values.min() == -8


def test_int2_is_close_to_the_best_four_levels():
    # Four levels can represent normally distributed values with a relative error of 0.345 at best.
    torch.manual_seed(4)
    matrix = torch.randn(8, 4096) * torch.logspace(-3, 1, 8)[:, None]
    values, scale = quantize(matrix, "int2")
    assert set(values.unique().tolist()) == {-3, -1, 1, 3}
    error = (values * scale[:, None] - matrix).norm(dim=1) / matrix.norm(dim=1)
    assert (error < 0.37).all()


@pytest.mark.parametrize("element_type", ["int8", "int4", "int2"])
def test_quantize_handles_a_row_of_zeros(element_type):
    values, scale = quantize(torch.zeros(1, 32), element_type)
    assert (values * scale).abs().max() < 1e-6 and scale.isfinite().all()
