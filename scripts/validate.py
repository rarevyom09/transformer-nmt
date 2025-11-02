import os
import sys
import argparse
import torch
from torch.nn import CrossEntropyLoss
from torch.utils.data import DataLoader

# Ensure project root is on sys.path so step_ modules can be imported when running from scripts/
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tokenizers import Tokenizer
from step_11_transformer_nmt_model.transformer_nmt import TransformerNMT
from step_03_pytorch_dataset.torch_dataset import TranslationDataset
from step_10_masking_utils.masking import create_padding_mask, create_look_ahead_mask


def validate(args):
    device = torch.device('cuda' if torch.cuda.is_available() and not args.no_cuda else 'cpu')
    print(f"Using device: {device}")

    en_tokenizer = Tokenizer.from_file("data/en_tokenizer.json")
    de_tokenizer = Tokenizer.from_file("data/de_tokenizer.json")

    val_dataset = TranslationDataset('validation', en_tokenizer, de_tokenizer, max_length=args.max_length, size=args.val_size)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    src_vocab_size = en_tokenizer.get_vocab_size()
    tgt_vocab_size = de_tokenizer.get_vocab_size()

    model = TransformerNMT(args.num_layers, src_vocab_size, tgt_vocab_size, args.embedding_dim, args.num_heads, args.ff_dim, args.max_length, args.dropout, pad_token_id=args.pad_token_id)
    model = model.to(device)

    # load checkpoint
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(ckpt['model_state'])
        print(f"Loaded checkpoint: {args.checkpoint}")

    criterion = CrossEntropyLoss(ignore_index=args.pad_token_id)

    # run validation
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for src_batch, tgt_batch in val_loader:
            src_batch = src_batch.to(device)
            tgt_batch = tgt_batch.to(device)
            tgt_input = tgt_batch[:, :-1]
            tgt_labels = tgt_batch[:, 1:]

            logits = model(src_batch, tgt_input)
            vocab_size = logits.size(-1)
            loss = criterion(logits.view(-1, vocab_size), tgt_labels.contiguous().view(-1))
            total_loss += loss.item() * tgt_labels.numel()
            total_tokens += tgt_labels.numel()

    avg_loss = total_loss / total_tokens
    print(f"Validation loss: {avg_loss:.6f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, default=None)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--val_size', type=int, default=2000)
    parser.add_argument('--max_length', type=int, default=64)
    parser.add_argument('--num_layers', type=int, default=2)
    parser.add_argument('--embedding_dim', type=int, default=512)
    parser.add_argument('--num_heads', type=int, default=8)
    parser.add_argument('--ff_dim', type=int, default=2048)
    parser.add_argument('--pad_token_id', type=int, default=0)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--no_cuda', action='store_true')

    args = parser.parse_args()
    validate(args)
