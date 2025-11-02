import torch
import torch.nn as nn
from step_04_positional_encoding.positional_encoding import PositionalEncoding
from step_03_pytorch_dataset.torch_dataset import TranslationDataset
from tokenizers import Tokenizer
from torch.utils.data import DataLoader

class EmbeddingWithPosition(nn.Module):
    def __init__(self, vocab_size, embedding_dim, max_length=64, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.positional = PositionalEncoding(embedding_dim, max_length=max_length)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.embedding(x)
        x = self.positional(x)
        return self.dropout(x)

if __name__ == '__main__':
    # Load actual tokenizers and prepare DataLoader for a real batch
    en_tokenizer = Tokenizer.from_file("data/en_tokenizer.json")
    de_tokenizer = Tokenizer.from_file("data/de_tokenizer.json")

    vocab_size_en = en_tokenizer.get_vocab_size()
    vocab_size_de = de_tokenizer.get_vocab_size()
    embedding_dim = 512
    max_length = 64

    # Use your TranslationDataset
    train_dataset = TranslationDataset('train', en_tokenizer, de_tokenizer, max_length=max_length, size=32)
    train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True)
    src_batch, tgt_batch = next(iter(train_loader))  # src and tgt: [2, 64]

    emb_pos = EmbeddingWithPosition(vocab_size_en, embedding_dim, max_length=max_length)
    # Real English batch goes through the embedding + positional block
    result = emb_pos(src_batch)
    print("Output shape (real data):", result.shape)
    # print the whole embedding+positional vector for the first token in the first batch
    # only first 10 values for brevity
    print("First token, first batch embedding+positional vector (real data):", result[0, 0, :10])
    # Full vector can be printed if needed 
    # print("First token, first batch embedding+positional vector (full):", result[0, 0])
    # print("Vector length:", result[0, 0].shape[0])

