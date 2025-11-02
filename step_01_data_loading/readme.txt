Step 1: Data Loading

Purpose:
- Download and read parallel English-German translation data using the Hugging Face datasets library.
- Provides millions of sentence pairs for machine translation.

Previous Step:
- None—this is step 1 in the workflow.

This Step:
- Script `load_data.py` loads the WMT16 (or OPUS100) dataset.
- Prints count and sample sentence pair for verification.

Next Step:
- Tokenization: converting raw text sentences into tokens and IDs for efficient model input.

Artifact:
- Data loaded into memory for processing in subsequent steps.
