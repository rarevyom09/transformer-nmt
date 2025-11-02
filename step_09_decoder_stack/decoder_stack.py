# 09_decoder_stack/decoder_stack.py

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from step_08_transformer_decoder.transformer_decoder import TransformerDecoderBlock
from step_05_embedding_with_position.embedding_block import EmbeddingWithPosition
from step_03_pytorch_dataset.torch_dataset import TranslationDataset
from tokenizers import Tokenizer
from torch.utils.data import DataLoader

class TransformerDecoder(nn.Module):
    def __init__(self, num_layers, vocab_size, embedding_dim, num_heads, ff_dim, max_length=64, dropout=0.1):
        super().__init__()
        self.embedding_with_pos = EmbeddingWithPosition(vocab_size, embedding_dim, max_length, dropout)
        self.layers = nn.ModuleList([
            TransformerDecoderBlock(embedding_dim, num_heads, ff_dim, dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(embedding_dim)

    def forward(self, tgt, memory, tgt_mask=None, tgt_key_padding_mask=None, memory_key_padding_mask=None):
        """
        tgt: [batch, tgt_seq_length] token ids
        memory: [batch, src_seq_length, embedding_dim]
        tgt_mask: [tgt_seq_len, tgt_seq_len] float (attn_mask for look-ahead, -inf for masked positions)
        tgt_key_padding_mask: [batch, tgt_seq_len] bool
        memory_key_padding_mask: [batch, src_seq_len] bool
        """
        x = self.embedding_with_pos(tgt)     # [batch, tgt_seq_length, embedding_dim]
        for layer in self.layers:
            x = layer(
                x,
                memory,
                tgt_mask=tgt_mask,
                tgt_key_padding_mask=tgt_key_padding_mask,
                memory_key_padding_mask=memory_key_padding_mask,
            )
        return self.norm(x)                  # [batch, tgt_seq_length, embedding_dim]

if __name__ == "__main__":
    num_layers = 2
    embedding_dim = 512
    num_heads = 8
    ff_dim = 2048
    max_length = 64

    # Load tokenizers
    en_tokenizer = Tokenizer.from_file("data/en_tokenizer.json")
    de_tokenizer = Tokenizer.from_file("data/de_tokenizer.json")
    vocab_size_de = de_tokenizer.get_vocab_size()

    # Get actual batch from dataset
    train_dataset = TranslationDataset('train', en_tokenizer, de_tokenizer, max_length=max_length, size=32)
    train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True)
    src_batch, tgt_batch = next(iter(train_loader))

    # For demonstration, make "memory" = embedded encoder input (typically from encoder output)
    from step_07_encoder_stack.encoder_stack import TransformerEncoder
    vocab_size_en = en_tokenizer.get_vocab_size()
    encoder = TransformerEncoder(num_layers, vocab_size_en, embedding_dim, num_heads, ff_dim, max_length)
    memory = encoder(src_batch) # [batch, src_seq_length, embedding_dim]

    decoder = TransformerDecoder(num_layers, vocab_size_de, embedding_dim, num_heads, ff_dim, max_length)
    output = decoder(tgt_batch, memory)
    print("Input shape (tgt):", tgt_batch.shape)
    print("Input shape (memory/encoder output):", memory.shape)
    print("Output shape:", output.shape)
    print("First token, first batch decoder stack output:", output[0, 0, :10])
