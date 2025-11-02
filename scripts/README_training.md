training.py — Train the TransformerNMT model

Usage:
  python3 scripts/training.py [--epochs N] [--batch_size B] [--train_size N] [--val_size M]

What it does:
  - Loads tokenizers from `data/`.
  - Uses `TranslationDataset` from `step_03_pytorch_dataset/torch_dataset.py`.
  - Trains `TransformerNMT` from `step_11_transformer_nmt_model/transformer_nmt.py`.
  - Prints training progress and validation loss per epoch.
  - Saves checkpoints to `checkpoints/` by default.

Notes:
  - Ensure `venv` is activated and dependencies from `requirements.txt` are installed.
  - Adjust hyperparameters via CLI flags.
