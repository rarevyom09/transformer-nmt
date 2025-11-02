Step 3: PyTorch Dataset & DataLoader

Purpose:
- Efficiently batch tokenized sentence pairs for model input.
- Enable accessible indexing and shuffling.

Previous Step:
- Tokenized and encoded sentences with saved vocabularies.

This Step:
- Script `torch_dataset.py` defines TranslationDataset class.
- Script loads tokenizers, encodes sentences, and demonstrates batching using DataLoader.

Next Step:
- Add positional encoding to batches for Transformer architecture.

Artifacts:
- PyTorch tensors for English and German sentences (shape: [batch_size, seq_length]).
