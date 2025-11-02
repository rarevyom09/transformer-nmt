from datasets import load_dataset
from load_data import load_iwslt

# Load the dataset using the function from load_data.py
dataset = load_iwslt()

# Print first 10 samples
for i in range(10):
    print(dataset['train'][i])

# Print English and German translations for first 5 samples
for i in range(5):
    sample = dataset['train'][i]['translation']
    print("EN:", sample['en'])
    print("DE:", sample['de'])
    print("---")

# Check total samples
print("Train samples:", len(dataset['train']))
print("Validation samples:", len(dataset['validation']))
print("Test samples:", len(dataset['test']))

# Load as pandas DataFrame for easy inspection (optional)
import pandas as pd
df = pd.DataFrame([example['translation'] for example in dataset['train'][:100]])
print(df.head())
