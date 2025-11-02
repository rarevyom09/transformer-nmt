import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from step_07_encoder_stack.encoder_stack import TransformerEncoder
from step_09_decoder_stack.decoder_stack import TransformerDecoder
from step_10_masking_utils.masking import create_padding_mask, create_look_ahead_mask

class TransformerNMT(nn.Module):
    def __init__(self, num_layers, src_vocab_size, tgt_vocab_size, embedding_dim, num_heads, ff_dim, max_length=64, dropout=0.1, pad_token_id=0):
        super().__init__()
        self.encoder = TransformerEncoder(num_layers, src_vocab_size, embedding_dim, num_heads, ff_dim, max_length, dropout)
        self.decoder = TransformerDecoder(num_layers, tgt_vocab_size, embedding_dim, num_heads, ff_dim, max_length, dropout)
        self.output_linear = nn.Linear(embedding_dim, tgt_vocab_size)
        self.pad_token_id = pad_token_id

    def forward(self, src, tgt):
        # src: [batch, src_seq_len], tgt: [batch, tgt_seq_len]
        # Create key_padding_mask in shape [batch, seq_len] (bool)
        src_padding_mask = create_padding_mask(src, pad_token_id=self.pad_token_id).to(src.device)
        tgt_padding_mask = create_padding_mask(tgt, pad_token_id=self.pad_token_id).to(tgt.device)

        # Look-ahead mask for decoder self-attention: [tgt_seq_len, tgt_seq_len] float with -inf in masked
        look_ahead_mask = create_look_ahead_mask(tgt.size(1), device=tgt.device)

        # Encoder
        memory = self.encoder(src, src_key_padding_mask=src_padding_mask)
        # Decoder
        dec_out = self.decoder(
            tgt, memory,
            tgt_mask=look_ahead_mask,
            tgt_key_padding_mask=tgt_padding_mask,
            memory_key_padding_mask=src_padding_mask,
        )
        # Output logits
        logits = self.output_linear(dec_out)
        return logits

if __name__ == "__main__":
    from tokenizers import Tokenizer
    from torch.utils.data import DataLoader
    from step_03_pytorch_dataset.torch_dataset import TranslationDataset

    num_layers = 2
    embedding_dim = 512
    num_heads = 8
    ff_dim = 2048
    max_length = 64
    pad_token_id = 0

    en_tokenizer = Tokenizer.from_file("data/en_tokenizer.json")
    de_tokenizer = Tokenizer.from_file("data/de_tokenizer.json")
    src_vocab_size = en_tokenizer.get_vocab_size()
    tgt_vocab_size = de_tokenizer.get_vocab_size()

    train_dataset = TranslationDataset('train', en_tokenizer, de_tokenizer, max_length=max_length, size=32)
    train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True)
    src_batch, tgt_batch = next(iter(train_loader))

    model = TransformerNMT(num_layers, src_vocab_size, tgt_vocab_size, embedding_dim, num_heads, ff_dim, max_length, pad_token_id)
    logits = model(src_batch, tgt_batch)
    print("Input shape (src):", src_batch.shape)
    print("Input shape (tgt):", tgt_batch.shape)
    print("Output shape (logits):", logits.shape)  # [batch, tgt_seq_len, tgt_vocab_size]
    print("First token, first batch logits (softmax):", torch.softmax(logits[0, 0], dim=0)[:10])
