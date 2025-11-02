Step 10: Attention Masking Utilities

Purpose:
- Implement masking for attention mechanisms:
    * Padding mask (ignore PAD tokens during attention)
    * Look-ahead/causal mask (decoder can't attend to future tokens during generation)

Previous Step:
- Encoder and decoder stacks with real data integration

This Step:
- Script `masking.py` provides reusable mask functions for padding and causal masking

Next Step:
- Integrate these masks into encoder and decoder blocks
- Complete full Transformer NMT model assembly

Artifacts:
- create_padding_mask and create_look_ahead_mask functions for use in training and inference
