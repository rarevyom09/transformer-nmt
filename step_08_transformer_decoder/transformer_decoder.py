import torch
import torch.nn as nn

class TransformerDecoderBlock(nn.Module):
    def __init__(self, embedding_dim, num_heads, ff_dim, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(embedding_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.enc_dec_attn = nn.MultiheadAttention(embedding_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(embedding_dim)
        self.ff = nn.Sequential(
            nn.Linear(embedding_dim, ff_dim),
            nn.ReLU(),
            nn.Linear(ff_dim, embedding_dim),
        )
        self.norm3 = nn.LayerNorm(embedding_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, tgt, memory, tgt_mask=None, tgt_key_padding_mask=None, memory_key_padding_mask=None):
        # tgt: [batch, tgt_seq_length, embedding_dim]
        # memory: [batch, src_seq_length, embedding_dim]
        # tgt_mask: [tgt_seq_length, tgt_seq_length] (float: -inf for masked, 0 for unmasked)
        # tgt_key_padding_mask: [batch, tgt_seq_length] (bool)
        # memory_key_padding_mask: [batch, src_seq_length] (bool)
        # If both a look-ahead attn_mask and a key_padding_mask are provided,
        # convert the float look-ahead mask (with -inf) into a boolean mask to
        # avoid the PyTorch deprecation warning for mismatched mask types.
        attn_mask_to_use = tgt_mask
        if tgt_mask is not None and tgt_key_padding_mask is not None:
            # tgt_mask is expected to be float with -inf in masked positions; convert to bool
            try:
                # create boolean mask: True where masked
                attn_mask_to_use = (tgt_mask == float('-inf'))
                # ensure dtype is bool on correct device
                attn_mask_to_use = attn_mask_to_use.to(torch.bool)
            except Exception:
                attn_mask_to_use = tgt_mask

        attn1, _ = self.self_attn(
            tgt, tgt, tgt,
            attn_mask=attn_mask_to_use,
            key_padding_mask=tgt_key_padding_mask
        )
        tgt = self.norm1(tgt + self.dropout(attn1))

        attn2, _ = self.enc_dec_attn(
            tgt, memory, memory,
            key_padding_mask=memory_key_padding_mask
        )
        tgt = self.norm2(tgt + self.dropout(attn2))

        ff_output = self.ff(tgt)
        tgt = self.norm3(tgt + self.dropout(ff_output))
        return tgt

if __name__ == "__main__":
    batch_size = 2
    tgt_seq_length = 64
    src_seq_length = 64
    embedding_dim = 512
    num_heads = 8
    ff_dim = 2048

    tgt_dummy = torch.randn(batch_size, tgt_seq_length, embedding_dim)
    memory_dummy = torch.randn(batch_size, src_seq_length, embedding_dim)
    # Dummy masks
    dummy_tgt_mask = torch.zeros(tgt_seq_length, tgt_seq_length)         # no masking (float)
    dummy_tgt_key_padding_mask = torch.zeros(batch_size, tgt_seq_length, dtype=torch.bool)
    dummy_memory_key_padding_mask = torch.zeros(batch_size, src_seq_length, dtype=torch.bool)

    dec_block = TransformerDecoderBlock(embedding_dim, num_heads, ff_dim)
    output = dec_block(
        tgt_dummy, memory_dummy,
        tgt_mask=dummy_tgt_mask,
        tgt_key_padding_mask=dummy_tgt_key_padding_mask,
        memory_key_padding_mask=dummy_memory_key_padding_mask
    )
    print("Input shape (tgt):", tgt_dummy.shape)
    print("Input shape (memory):", memory_dummy.shape)
    print("Output shape:", output.shape)
    print("First token, first batch decoder output:", output[0, 0, :10])
