import os
import sys
import argparse
from pathlib import Path

# Ensure project root is on sys.path so step_ modules can be imported when running from scripts/
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from torch.utils.data import DataLoader
from torch.nn import CrossEntropyLoss
import torch.optim as optim

from tokenizers import Tokenizer

from step_11_transformer_nmt_model.transformer_nmt import TransformerNMT
from step_03_pytorch_dataset.torch_dataset import TranslationDataset
from step_10_masking_utils.masking import create_padding_mask


def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() and not args.no_cuda else 'cpu')
    print(f"Using device: {device}")

    # Load tokenizers
    en_tokenizer = Tokenizer.from_file("data/en_tokenizer.json")
    de_tokenizer = Tokenizer.from_file("data/de_tokenizer.json")

    # Prepare datasets and loaders
    train_dataset = TranslationDataset('train', en_tokenizer, de_tokenizer, max_length=args.max_length, size=args.train_size)
    val_dataset = TranslationDataset('validation', en_tokenizer, de_tokenizer, max_length=args.max_length, size=args.val_size)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    # Model
    src_vocab_size = en_tokenizer.get_vocab_size()
    tgt_vocab_size = de_tokenizer.get_vocab_size()
    model = TransformerNMT(args.num_layers, src_vocab_size, tgt_vocab_size, args.embedding_dim, args.num_heads, args.ff_dim, args.max_length, args.dropout, pad_token_id=args.pad_token_id)
    model = model.to(device)

    # Loss & optimizer
    criterion = CrossEntropyLoss(ignore_index=args.pad_token_id)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)

    # Checkpoints dir
    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for batch_idx, (src_batch, tgt_batch) in enumerate(train_loader, 1):
            src_batch = src_batch.to(device)
            tgt_batch = tgt_batch.to(device)

            # Prepare decoder inputs and labels (teacher forcing)
            tgt_input = tgt_batch[:, :-1]
            tgt_labels = tgt_batch[:, 1:]

            # Create padding masks
            src_key_padding_mask = create_padding_mask(src_batch, pad_token_id=args.pad_token_id).to(device)
            tgt_key_padding_mask = create_padding_mask(tgt_input, pad_token_id=args.pad_token_id).to(device)

            # Forward
            optimizer.zero_grad()
            logits = model(src_batch, tgt_input)  # [batch, tgt_len-1, vocab]

            # Compute loss; reshape to (N, C) and (N,)
            vocab_size = logits.size(-1)
            loss = criterion(logits.view(-1, vocab_size), tgt_labels.contiguous().view(-1))
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            if batch_idx % args.print_every == 0:
                avg_loss = running_loss / args.print_every
                print(f"Epoch {epoch} Batch {batch_idx}/{len(train_loader)} - Avg Loss: {avg_loss:.4f}")
                running_loss = 0.0

        # End epoch: save checkpoint
        ckpt_path = ckpt_dir / f"transformer_epoch_{epoch}.pt"
        torch.save({'epoch': epoch, 'model_state': model.state_dict(), 'optimizer_state': optimizer.state_dict()}, ckpt_path)
        print(f"Saved checkpoint: {ckpt_path}")

        # Run validation after each epoch
        val_loss = validate_model(model, val_loader, criterion, device, args)
        print(f"Epoch {epoch} validation loss: {val_loss:.4f}")


def validate_model(model, val_loader, criterion, device, args):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for src_batch, tgt_batch in val_loader:
            src_batch = src_batch.to(device)
            tgt_batch = tgt_batch.to(device)
            tgt_input = tgt_batch[:, :-1]
            tgt_labels = tgt_batch[:, 1:]

            # Masks
            src_key_padding_mask = create_padding_mask(src_batch, pad_token_id=args.pad_token_id).to(device)
            tgt_key_padding_mask = create_padding_mask(tgt_input, pad_token_id=args.pad_token_id).to(device)

            logits = model(src_batch, tgt_input)
            vocab_size = logits.size(-1)
            loss = criterion(logits.view(-1, vocab_size), tgt_labels.contiguous().view(-1))

            total_loss += loss.item() * tgt_labels.numel()
            total_tokens += tgt_labels.numel()

    return total_loss / total_tokens


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--num_layers', type=int, default=2)
    parser.add_argument('--embedding_dim', type=int, default=512)
    parser.add_argument('--num_heads', type=int, default=8)
    parser.add_argument('--ff_dim', type=int, default=2048)
    parser.add_argument('--max_length', type=int, default=64)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--train_size', type=int, default=10000)
    parser.add_argument('--val_size', type=int, default=2000)
    parser.add_argument('--pad_token_id', type=int, default=0)
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints')
    parser.add_argument('--print_every', type=int, default=50)
    parser.add_argument('--no_cuda', action='store_true')

    args = parser.parse_args()
    train(args)
