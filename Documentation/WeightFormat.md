# Weight format

A tensor archive is a folder with a `manifest.json` and one data file. `Tools/archive.py` writes it, and `TensorArchive` in `MetalRuntime` maps it into GPU memory. Converted models and reference outputs both use it.

## Manifest

```json
{
  "format": "builderhelm-tensor-archive",
  "version": 1,
  "metadata": {},
  "data": {"file": "tensors.bin", "byteCount": 16384, "sha256": "…"},
  "tensors": {
    "encoder.outputNorm": {"type": "float32", "shape": [768], "offset": 0, "byteCount": 3072}
  }
}
```

- `type` is `float32`, `float16`, `int32`, `int8` or `int4`. Values are little-endian and row-major.
- `int4` stores two signed values per byte, with the lower-indexed one in the low four bits.
- Every tensor starts on a multiple of 256 bytes. The data file ends on a 16 KB page boundary, so a Metal buffer can use the mapped file directly.
- The manifest is written last. A folder without one is an unfinished archive.

Opening an archive checks sizes, alignment and bounds. `verifyChecksum` also reads the whole data file; use it after copying or downloading a model.

## Converted models

A model folder also holds Cohere's `tokenizer.json`. `metadata` records the model name, precision, source repository and revision, and the dimensions the engine needs.

Weight matrices are stored as `<name>.weight`, one row per output feature, with a float32 `<name>.scale` for each row. The real weight is the stored value times its scale. All other tensors are float32, which holds the original bfloat16 values exactly.

The converter prepares the weights for the engine:

- **Joined matrices.** Matrices with the same input become one, so the engine multiplies once. `attention.input` holds the query, key and value rows. `feedForward.input` holds the gate rows, then the value rows. `crossAttention.memory` holds the key and value rows.
- **Batch normalization** is built into the depthwise convolution before it.
- **Channels last.** Depthwise kernels are stored as kernel × channels, or height × width × channels, and the columns of `subsampling.projection` run over frequencies, then channels.

The word timestamp heads aren't converted yet. The converter stops if a checkpoint holds any other tensor it doesn't know.

## Precision

| Name | Encoder | Decoder layers | Embedding, encoder projection |
|---|---|---|---|
| `float16` | float16 | float16 | float16 |
| `int8` | int8 | int8 | int8 |
| `int8-int4` | int8 | int4 | int8 |

Quantized rows are symmetric around zero. For each row, the converter tries several scales, including ones that clip the largest values, and keeps the one with the least squared error.

`check.py` measured what each precision costs by running the converted weights in Cohere's official implementation. The clips are Cohere's 28 published ones, in 14 languages, and all 647 in the FLEURS English test set. Word error rate (WER) covers FLEURS only.

| Model | Precision | Size | Same transcript | WER | Change in WER, 95% interval |
|---|---|---|---|---|---|
| 2.0 | Original | 4.29 GB | | 3.24% | |
| 2.0 | `float16` | 4.26 GB | 675 of 675 | 3.24% | 0.00 |
| 2.0 | `int8` | 2.14 GB | 660 of 675 | 3.25% | +0.01 (−0.03 to +0.08) |
| 2.0 | `int8-int4` | 2.07 GB | 590 of 675 | 3.40% | +0.16 (0.00 to +0.36) |
| Nano | Original | 0.91 GB | | 3.99% | |
| Nano | `float16` | 0.89 GB | 675 of 675 | 3.99% | 0.00 |
| Nano | `int8` | 0.45 GB | 661 of 675 | 4.01% | +0.01 (−0.01 to +0.05) |
| Nano | `int8-int4` | 0.41 GB | 580 of 675 | 3.97% | −0.02 (−0.15 to +0.10) |
