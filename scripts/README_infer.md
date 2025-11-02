infer.py — Interactive translation (greedy decoding)

Usage:
  python3 scripts/infer.py --checkpoint checkpoints/transformer_epoch_X.pt

What it does:
  - Loads a trained TransformerNMT model checkpoint (optional).
  - Prompts for English input lines, tokenizes, runs the model, and prints German translation.

Notes:
  - Greedy decoding is implemented; beam search is not included but can be added.
  - Make sure tokenizers are saved in `data/` and `venv` dependencies are installed.
