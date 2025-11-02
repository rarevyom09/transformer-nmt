Step 7: Transformer Encoder Stack

Purpose:
- Stack multiple TransformerEncoderBlock layers to form a deep encoder, as in the full Transformer model.
- Integrate the embedding + positional encoding input pipeline.

Previous Step:
- Single TransformerEncoderBlock, tested on dummy input.

This Step:
- Script `encoder_stack.py` tests stacking several encoder blocks.
- Uses real token ID data from your DataLoader and embedding pipeline.

Next Step:
- Build the Transformer Decoder blocks (masked attention + encoder-decoder attention).
- Complete full sequence-to-sequence translation architecture for NMT.

Artifacts:
- TransformerEncoder class, can be extended, debugged, and connected with the decoder.
