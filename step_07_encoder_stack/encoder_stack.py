# 07_encoder_stack/encoder_stack.py
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from tokenizers import Tokenizer
from torch.utils.data import DataLoader
from step_05_embedding_with_position.embedding_block import EmbeddingWithPosition
from step_06_transformer_encoder.transformer_encoder import TransformerEncoderBlock
from step_03_pytorch_dataset.torch_dataset import TranslationDataset
from tokenizers import Tokenizer
from torch.utils.data import DataLoader

class TransformerEncoder(nn.Module):
    def __init__(self, num_layers, vocab_size, embedding_dim, num_heads, ff_dim, max_length=64, dropout=0.1):
        super().__init__()
        self.embedding_with_pos = EmbeddingWithPosition(vocab_size, embedding_dim, max_length, dropout)
        self.layers = nn.ModuleList([
            TransformerEncoderBlock(embedding_dim, num_heads, ff_dim, dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(embedding_dim)

    def forward(self, x, src_key_padding_mask=None):
        """
        x: [batch, seq_length] token ids
        src_key_padding_mask: [batch, src_seq_len] (bool) True for PAD positions
        """
        x = self.embedding_with_pos(x)             # [batch, seq_length, embed_dim]
        for layer in self.layers:
            # Pass the padding mask as key_padding_mask to MultiheadAttention
            x = layer(x, src_key_padding_mask=src_key_padding_mask)
        return self.norm(x)                        # [batch, seq_length, embed_dim]

if __name__ == "__main__":
    num_layers = 2
    embedding_dim = 512
    num_heads = 8
    ff_dim = 2048
    max_length = 64

    # Load tokenizer, real batch, and vocab size
    en_tokenizer = Tokenizer.from_file("data/en_tokenizer.json")
    vocab_size_en = en_tokenizer.get_vocab_size()
    train_dataset = TranslationDataset('train', en_tokenizer, en_tokenizer, max_length=max_length, size=32)
    train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True)
    src_batch, _ = next(iter(train_loader))   # Only English side needed for encoder

    encoder = TransformerEncoder(num_layers, vocab_size_en, embedding_dim, num_heads, ff_dim, max_length)
    output = encoder(src_batch)
    print("Input shape:", src_batch.shape)
    print("Output shape:", output.shape)
    print("First token, first batch encoder output:", output[0, 0, :10])
