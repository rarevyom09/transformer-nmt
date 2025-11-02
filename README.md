# Transformer Neural Machine Translation

This project implements a Transformer-based Neural Machine Translation system for English to German translation, based on the architecture described in ["Attention Is All You Need"](https://arxiv.org/abs/1706.03762) paper.

## Project Structure

```
.
├── checkpoints/               # Saved model checkpoints
├── data/                     # Tokenizer files
├── scripts/                  # Training and inference scripts
└── step_XX_*/               # Modular implementation steps
```

## Implementation Flow

The project is organized in a step-by-step manner, each focusing on a specific component of the Transformer architecture:

1. **Data Loading** (`step_01_data_loading/`)
   - Handles WMT English-German dataset loading
   - Manages data preprocessing and cleaning

2. **Tokenization** (`step_02_tokenization/`)
   - Implements subword tokenization
   - Manages vocabulary creation for both languages

3. **PyTorch Dataset** (`step_03_pytorch_dataset/`)
   - Creates efficient data loading pipeline
   - Handles batching and padding

4. **Positional Encoding** (`step_04_positional_encoding/`)
   - Implements sinusoidal position embeddings
   - Adds sequence order information

5. **Embedding with Position** (`step_05_embedding_with_position/`)
   - Combines token embeddings with positional encoding
   - Manages embedding scaling

6. **Transformer Encoder** (`step_06_transformer_encoder/`)
   - Implements single encoder layer
   - Multi-head attention and feed-forward networks

7. **Encoder Stack** (`step_07_encoder_stack/`)
   - Stacks multiple encoder layers
   - Handles residual connections and layer norm

8. **Transformer Decoder** (`step_08_transformer_decoder/`)
   - Implements single decoder layer
   - Masked self-attention and encoder-decoder attention

9. **Decoder Stack** (`step_09_decoder_stack/`)
   - Stacks multiple decoder layers
   - Manages attention flow between encoder and decoder

10. **Masking Utils** (`step_10_masking_utils/`)
    - Implements padding masks
    - Creates look-ahead mask for decoder

11. **Complete Model** (`step_11_transformer_nmt_model/`)
    - Assembles full transformer architecture
    - Combines encoder and decoder stacks

## Scripts

- `training.py`: Main training script with configurable parameters
- `validate.py`: Validation script for model evaluation
- `infer.py`: Batch inference script
- `run_transformer_interactive.py`: Interactive translation interface

## Training and Inference

### Training
```bash
python3 scripts/training.py --epochs 3 --train_size 5000 --val_size 1000 --batch_size 16
```

### Interactive Translation
```bash
python3 scripts/run_transformer_interactive.py --checkpoint checkpoints/transformer_epoch_X.pt
```

## Model Architecture

- 6 encoder and decoder layers
- 8 attention heads
- 512 model dimension
- 2048 feed-forward dimension
- Learned embeddings with sinusoidal positional encoding
- AdamW optimizer
- CrossEntropyLoss for training

## Current Implementation Status

✅ Implemented:
- Complete Transformer architecture
- Training pipeline
- Inference with greedy decoding
- Interactive translation interface

🚧 Future Improvements:
- Beam Search decoding
- Learning rate scheduling
- Label smoothing
- Larger scale training

## Installation and Setup

1. Clone the repository:
```bash
git clone <your-repo-url>
cd transformer-nmt
```

2. Create and activate virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Sample Translations

Here are some example translations from our trained model:

Input (English) | Output (German)
---------------|----------------
"Resumption of the session" | "Das Parlament ist der"
"good morning" | "Guten Morgen"
"thank you very much" | "Vielen Dank"

Note: Translation quality depends on training data size and epochs. Current model uses 5000 training samples over 3 epochs.

## Requirements

See `requirements.txt` for dependencies.

## Acknowledgments

This implementation is based on:
- ["Attention Is All You Need"](https://arxiv.org/abs/1706.03762) paper
- WMT English-German translation dataset