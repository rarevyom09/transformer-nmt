# Quick Start Guide

This guide will help you get started with the Transformer NMT model for English to German translation.

## Prerequisites

- Python 3.8 or higher
- pip package manager
- 4GB+ RAM for training
- GPU optional but recommended for faster training

## Setup

1. **Environment Setup**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

2. **Quick Test Run (Small Dataset)**
```bash
# Train on a small dataset (5000 sentences)
python scripts/training.py --epochs 3 --train_size 5000 --val_size 1000 --batch_size 16 --print_every 50

# Test the trained model
python scripts/run_transformer_interactive.py --checkpoint checkpoints/transformer_epoch_3.pt
```

3. **Full Training (Optional)**
```bash
# Train on larger dataset (50000 sentences)
python scripts/training.py --epochs 5 --train_size 50000 --val_size 5000 --batch_size 32 --print_every 100
```

## Interactive Translation

1. Start the interactive translator:
```bash
python scripts/run_transformer_interactive.py --checkpoint checkpoints/transformer_epoch_3.pt
```

2. Type English text and press Enter
3. Type blank line (press Enter twice) to exit

## Common Issues & Solutions

1. **Out of Memory**
   - Reduce batch_size
   - Reduce train_size
   - Use CPU if GPU memory is insufficient

2. **Slow Training**
   - Consider using GPU
   - Reduce print_every value
   - Reduce validation size

3. **Poor Translations**
   - Increase training data size
   - Train for more epochs
   - Ensure quality of training data

## Next Steps

- Try different learning rates
- Experiment with batch sizes
- Use larger training datasets
- Train for more epochs
- Implement beam search for better translations