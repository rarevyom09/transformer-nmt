Step 2: Tokenization

Purpose:
- Convert sentences into subword tokens and then into numerical token IDs using Byte-Pair Encoding (BPE).
- Prepare vocabulary files for both languages.

Previous Step:
- Data loading (raw parallel sentences).

This Step:
- Script `preprocess.py` builds tokenizers for both English and German.
- Saves tokenizers in JSON format, tests tokenization output, prints sample token IDs.

Next Step:
- PyTorch batching: organize encoded token IDs into batched tensors for model training.

Artifacts:
- en_tokenizer.json and de_tokenizer.json (used in all downstream processing).
