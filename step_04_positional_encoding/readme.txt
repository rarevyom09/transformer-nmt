Step 4: Positional Encoding

Purpose:
- Add information about the position of each token in the sequence, so the Transformer knows order.
- Implements sinusoidal positional encodings as in the original "Attention is All You Need" paper.

Previous Step:
- Batched token ID tensors for sentences.

This Step:
- Script `positional_encoding.py` defines the PositionalEncoding PyTorch module.
- Tests encoding on dummy batches and prints results.

Next Step:
- Integrate with embeddings: combine token IDs, embeddings, and positional encoding for model input.

Artifacts:
- PositionalEncoding class used in all model input blocks.
