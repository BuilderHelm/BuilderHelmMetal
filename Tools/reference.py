"""Saves what Cohere's official implementation computes, for the engine to be compared against.

    uv run reference.py cohere-transcribe-2.0-nano

Writes `Models/reference/<model>`: a tensor archive with the intermediate values of a few clips,
and the tokens and transcript of all 28 published clips in the manifest's metadata. Dither, the
faint noise the official front end adds, is off: it is random, so the engine can't reproduce it.
"""

import argparse

import torch

from archive import ArchiveWriter
from official import OfficialModel, published_clips
from sources import MODELS, SOURCES

# English, Japanese and Arabic: three scripts, and lengths from 10 to 25 seconds.
DETAILED = {"en_us-1671__row_000110", "ja_jp-1744__row_000641", "ar_eg-1672__row_000408"}


@torch.no_grad()
def write_reference(model: str) -> None:
    official = OfficialModel(model)
    official.processor.feature_extractor.dither = 0.0
    network = official.network
    clips = published_clips(model)
    if missing := DETAILED - {clip.name for clip in clips}:
        raise ValueError(f"not among the published clips: {missing}")

    writer = ArchiveWriter(MODELS / "reference" / model)
    records = []
    for clip in clips:
        inputs = official.inputs([clip])
        tokens = network.generate(**inputs)
        prompt = inputs["decoder_input_ids"].shape[1]
        text = official.processor.tokenizer.decode(tokens[0], skip_special_tokens=True).strip()
        records.append({
            "clip": clip.name,
            "language": clip.language,
            "promptTokens": tokens[0, :prompt].tolist(),
            "tokens": tokens[0, prompt:].tolist(),
            "text": text,
            "detailed": clip.name in DETAILED,
        })
        if clip.name not in DETAILED:
            continue

        def save(name: str, values: torch.Tensor) -> None:
            writer.add(f"{clip.name}/{name}", values.squeeze(0).float().cpu().numpy(), "float32")

        # Only the valid frames: the engine processes one clip at a time and never pads.
        frames = int(inputs["attention_mask"].sum())
        features = inputs["input_features"][:, :frames]
        writer.add(f"{clip.name}/audio", clip.samples(), "float32")
        save("features", features)

        subsampled = []
        hook = network.model.encoder.subsampler.register_forward_hook(lambda *call: subsampled.append(call[2]))
        output = network(
            input_features=features,
            attention_mask=torch.ones(1, frames, dtype=torch.long, device=features.device),
            decoder_input_ids=tokens, output_hidden_states=True)
        hook.remove()
        save("subsampling", subsampled[0])
        for index, state in enumerate(output.encoder_hidden_states[1:]):
            save(f"encoder.layers.{index}", state)
        save("encoder.output", output.encoder_last_hidden_state)
        for index, state in enumerate(output.decoder_hidden_states[1 : len(network.model.decoder.layers)]):
            save(f"decoder.layers.{index}", state)
        save("logits", output.logits)
        writer.add(f"{clip.name}/tokens", tokens[0].cpu().numpy(), "int32")

        # The saved logits must lead to the saved tokens, or the reference contradicts itself.
        predicted = output.logits[0, prompt - 1 : -1].argmax(-1)
        assert torch.equal(predicted, tokens[0, prompt:]), clip.name

    writer.finish({"model": model, "source": SOURCES[model], "dither": 0.0, "clips": records})
    changed = [r["clip"] for r, c in zip(records, clips) if r["text"] != c.expected]
    print(f"{model}: {len(records)} clips; transcripts that differ from the published ones: {changed or 'none'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", choices=SOURCES)
    write_reference(parser.parse_args().model)
