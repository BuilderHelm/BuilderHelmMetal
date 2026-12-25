# Notice

These files are derived from Cohere Transcribe 2, created by Cohere and Cohere Labs and released under the Apache License 2.0:

- https://huggingface.co/CohereLabs/cohere-transcribe-2.0
- https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano

`manifest.json` names the model and the exact revision that these files come from.

BuilderHelm changed the original files:

- The weights were rounded to 8 and 4 bits. Normalization weights, biases and small convolution kernels keep their full precision.
- A 2-bit copy of the token embedding was added, for finding likely tokens quickly.
- Matrices that share an input were joined, and batch normalization was built into the convolution before it.
- The tensors were renamed and stored in another file format.
- The weights for word timestamps were left out.

`tokenizer.json` is unchanged. The model wasn't trained further.

BuilderHelm isn't affiliated with or endorsed by Cohere.
