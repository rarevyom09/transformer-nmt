Step 8: Transformer Decoder Block

Purpose:
- Implements the Transformer decoder core operations:
    * Masked multi-head self-attention (auto-regressive generation)
    * Encoder-decoder cross-attention (links with encoder output)
    * Position-wise feed-forward with normalization and residuals

Previous Step:
- Encoder stack output (memory/context representations from source sentence)

This Step:
- Script `transformer_decoder.py` defines a reusable decoder block module, tests with dummy data

Next Step:
- Stack multiple decoder blocks to form deep decoder
- Integrate with real target token embeddings, padding masks, and connect full model

Artifacts:
- TransformerDecoderBlock class, ready for use in full NMT pipeline
