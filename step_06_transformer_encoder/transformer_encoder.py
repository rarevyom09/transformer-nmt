import torch
import torch.nn as nn

class TransformerEncoderBlock(nn.Module):
    def __init__(self, embedding_dim, num_heads, ff_dim, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(embedding_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.ff = nn.Sequential(
            nn.Linear(embedding_dim, ff_dim),
            nn.ReLU(),
            nn.Linear(ff_dim, embedding_dim),
        )
        self.norm2 = nn.LayerNorm(embedding_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, src, src_key_padding_mask=None):
        # src: [batch_size, seq_length, embedding_dim]
        # src_key_padding_mask: [batch_size, seq_length] (bool), True for PAD
        attn_output, _ = self.self_attn(src, src, src, key_padding_mask=src_key_padding_mask)
        src = self.norm1(src + self.dropout(attn_output))
        ff_output = self.ff(src)
        src = self.norm2(src + self.dropout(ff_output))
        return src

if __name__ == "__main__":
    batch_size = 2
    seq_length = 64
    embedding_dim = 512
    num_heads = 8
    ff_dim = 2048

    dummy = torch.randn(batch_size, seq_length, embedding_dim)
    # Dummy padding mask: False everywhere for demo
    dummy_pad_mask = torch.zeros(batch_size, seq_length, dtype=torch.bool)
    enc_block = TransformerEncoderBlock(embedding_dim, num_heads, ff_dim)
    output = enc_block(dummy, src_key_padding_mask=dummy_pad_mask)
    print("Input shape:", dummy.shape)
    print("Output shape:", output.shape)
    print("First token, first batch output vector:", output[0,0,:10])
