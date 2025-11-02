#!/usr/bin/env python3
"""
Interactive transformer runner.
Prompts for an English sentence, runs the full TransformerNMT model as a black box
and prints both the raw model output (logits) and the detokenized German translation.

Usage:
  python3 scripts/run_transformer_interactive.py --checkpoint checkpoints/transformer_epoch_1.pt

Options:
  --checkpoint PATH   Load model weights from checkpoint (optional)
  --max_length N      Maximum source/target length (default 64)
  --pad_token_id ID   Padding token id (default 0)
  --no_cuda           Disable CUDA even if available
  --print_raw         Print raw logits for each decoding step (can be large)

This script uses the project's modular layout (step_XX packages) and will add the project
root to sys.path so it can be executed from the scripts/ directory.
"""
import os
import sys
import argparse
import torch

# Ensure project root is on sys.path when running from scripts/
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tokenizers import Tokenizer
from step_11_transformer_nmt_model.transformer_nmt import TransformerNMT
from step_10_masking_utils.masking import create_padding_mask, create_look_ahead_mask


def greedy_translate(model, src_tensor, en_tokenizer, de_tokenizer, device, max_len=64, pad_token_id=0, print_raw=False):
    model.eval()
    src_tensor = src_tensor.to(device)

    sos_id = de_tokenizer.token_to_id('[SOS]')
    eos_id = de_tokenizer.token_to_id('[EOS]')

    # initial target ids: [SOS]
    tgt_ids = torch.tensor([[sos_id]], dtype=torch.long, device=device)

    raw_logits_steps = []

    with torch.no_grad():
        for _ in range(max_len - 1):
            # generate look-ahead mask for current target length
            tgt_mask = create_look_ahead_mask(tgt_ids.size(1), device=device)

            # Forward through model (model handles masking internally)
            logits = model(src_tensor, tgt_ids)
            # logits shape: [batch=1, tgt_len, vocab]

            # Optionally collect raw logits from the full output
            raw_logits_steps.append(logits.cpu())

            # pick the last timestep's distribution
            next_token_logits = logits[:, -1, :]
            next_token = torch.argmax(next_token_logits, dim=-1).unsqueeze(1)  # [1,1]

            # append
            tgt_ids = torch.cat([tgt_ids, next_token], dim=1)

            if next_token.item() == eos_id:
                break

    # Prepare outputs
    out_ids = tgt_ids.squeeze(0).cpu().tolist()
    # Strip leading SOS
    if out_ids and out_ids[0] == sos_id:
        out_ids = out_ids[1:]
    # Truncate at EOS
    if eos_id in out_ids:
        out_ids = out_ids[: out_ids.index(eos_id)]

    # Detokenize
    try:
        translation = de_tokenizer.decode(out_ids)
    except Exception:
        # Fallback if decode not available
        translation = ' '.join([de_tokenizer.id_to_token(i) for i in out_ids if i is not None])

    if print_raw:
        # Concatenate raw logits for convenience: list of tensors [1, cur_tgt_len, V]
        # We'll print summary per step to avoid megabytes of output.
        print("Raw logits summary per decoding step:")
        for step_idx, step_logits in enumerate(raw_logits_steps, 1):
            # step_logits shape may be [1, L, V] where L grows each step
            print(f" Step {step_idx}: logits shape {tuple(step_logits.shape)}; max={step_logits.max().item():.4f}; min={step_logits.min().item():.4f}")

    return translation, raw_logits_steps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, default=None)
    parser.add_argument('--max_length', type=int, default=64)
    parser.add_argument('--pad_token_id', type=int, default=0)
    parser.add_argument('--no_cuda', action='store_true')
    parser.add_argument('--print_raw', action='store_true')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() and not args.no_cuda else 'cpu')
    print(f"Using device: {device}")

    # Load tokenizers
    en_tokenizer = Tokenizer.from_file('data/en_tokenizer.json')
    de_tokenizer = Tokenizer.from_file('data/de_tokenizer.json')

    src_vocab_size = en_tokenizer.get_vocab_size()
    tgt_vocab_size = de_tokenizer.get_vocab_size()

    model = TransformerNMT(num_layers=2, src_vocab_size=src_vocab_size, tgt_vocab_size=tgt_vocab_size,
                           embedding_dim=512, num_heads=8, ff_dim=2048, max_length=args.max_length,
                           pad_token_id=args.pad_token_id)
    model = model.to(device)

    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(ckpt['model_state'])
        print(f"Loaded checkpoint: {args.checkpoint}")

    print('Enter English text (blank to quit):')
    while True:
        try:
            src_line = input('> ').strip()
        except EOFError:
            break
        if not src_line:
            break

        # Tokenize source line using en_tokenizer and build input tensor
        sos_id = en_tokenizer.token_to_id('[SOS]')
        eos_id = en_tokenizer.token_to_id('[EOS]')
        pad_id = args.pad_token_id

        src_ids = en_tokenizer.encode(src_line).ids
        ids = [sos_id] + src_ids[: args.max_length - 2] + [eos_id]
        if len(ids) < args.max_length:
            ids = ids + [pad_id] * (args.max_length - len(ids))

        src_tensor = torch.tensor([ids], dtype=torch.long)

        # Run translation
        translation, raw_logits = greedy_translate(model, src_tensor, en_tokenizer, de_tokenizer, device,
                                                   max_len=args.max_length, pad_token_id=pad_id, print_raw=args.print_raw)

        print('\n--- Transformer output (detokenized) ---')
        print(translation)
        print('--------------------------------------\n')


if __name__ == '__main__':
    main()
