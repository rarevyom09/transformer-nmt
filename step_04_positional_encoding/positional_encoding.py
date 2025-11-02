# scripts/positional_encoding.py

import torch
import math

class PositionalEncoding(torch.nn.Module):
    def __init__(self, embedding_dim, max_length=5000):
        super().__init__()
        pe = torch.zeros(max_length, embedding_dim)
        position = torch.arange(0, max_length, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, embedding_dim, 2).float() * (-math.log(10000.0) / embedding_dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # Reshape for batch compatibility
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x shape: [batch_size, seq_length, embedding_dim]
        x = x + self.pe[:, :x.size(1), :]
        return x

if __name__ == "__main__":
    batch_size = 2
    seq_length = 64
    embedding_dim = 512

    dummy = torch.zeros(batch_size, seq_length, embedding_dim)
    pos_encoder = PositionalEncoding(embedding_dim, max_length=seq_length)
    result = pos_encoder(dummy)
    print("Output shape:", result.shape)
    print("First token, first batch position-encoded vector:", result[0, 0, :10])
