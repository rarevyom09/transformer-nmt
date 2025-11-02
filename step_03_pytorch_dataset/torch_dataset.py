# scripts/torch_dataset.py

import torch
from torch.utils.data import Dataset, DataLoader
from step_01_data_loading.load_data import load_iwslt
from tokenizers import Tokenizer
from step_02_tokenization.preprocess import encode_sentence

# Define a PyTorch Dataset for the translation data
class TranslationDataset(Dataset):
    def __init__(self, split, en_tokenizer, de_tokenizer, max_length=64, size=10000):
        # Load and select split subset
        dataset = load_iwslt()
        examples = dataset[split].select(range(size))  # limit for fast prototyping
        self.source = [encode_sentence(en_tokenizer, ex['translation']['en'], max_length) for ex in examples]
        self.target = [encode_sentence(de_tokenizer, ex['translation']['de'], max_length) for ex in examples]

    def __len__(self):
        return len(self.source)

    def __getitem__(self, idx):
        src = torch.tensor(self.source[idx], dtype=torch.long)
        tgt = torch.tensor(self.target[idx], dtype=torch.long)
        return src, tgt

if __name__ == "__main__":
    # Load tokenizers from data/ folder
    en_tokenizer = Tokenizer.from_file("data/en_tokenizer.json")
    de_tokenizer = Tokenizer.from_file("data/de_tokenizer.json")

    # Create train dataset and DataLoader
    train_dataset = TranslationDataset('train', en_tokenizer, de_tokenizer, max_length=64, size=5000)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

    # Example batch
    for batch_idx, (src_batch, tgt_batch) in enumerate(train_loader):
        print("Source batch shape:", src_batch.shape)
        print("Target batch shape:", tgt_batch.shape)
        print("First source batch:", src_batch[0])
        print("First target batch:", tgt_batch[0])
        break  # Print first batch only
