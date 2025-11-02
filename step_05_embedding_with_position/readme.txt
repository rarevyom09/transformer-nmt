Step 5: Embedding + Positional Encoding Block

Purpose:
- Map token IDs to dense embedding vectors.
- Add positional encoding to embeddings before passing into Transformer layers.

Previous Step:
- Defined positional encoding and prepared batched token IDs.

This Step:
- Script `embedding_block.py` builds a PyTorch module that maps token IDs to embeddings and adds position info, with optional dropout.
- Demonstrates output shape and embedding vectors for actual dataset samples.

Next Step:
- Construct Transformer encoder blocks: multi-head self-attention, feed-forward layers.

Artifacts:
- EmbeddingWithPosition module ready to be used for source and target language inputs.
