Step 6: Transformer Encoder Block

Purpose:
- Implements the fundamental building block of the Transformer encoder as in Vaswani et al., 2017.
- Performs multi-head self-attention, feed-forward transformation, layer normalization, and uses skip (residual) connections.

Previous Step:
- Outputs of embedding + positional encoding module ([batch_size, seq_length, embedding_dim])

This Step:
- Script `transformer_encoder.py` defines a modular Encoder block
- Demo in __main__ tests output shape

Next Step:
- Stack these blocks to build a full encoder
- Prepare source masks and move toward decoder and full NMT model

Artifacts:
- TransformerEncoderBlock class, reusable for deep stacks and for decoder construction
