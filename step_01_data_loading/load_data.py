# scripts/load_data.py

from datasets import load_dataset

def load_iwslt():
    # Load the IWSLT 2016 German-English dataset
    dataset = load_dataset("wmt16", "de-en")
    # to use lighter dataset for testing, uncomment the following line:
    # dataset = load_dataset("opus100", "de-en")
    print("Train samples:", len(dataset['train']))
    print("Sample:", dataset['train'][0])
    return dataset

if __name__ == "__main__":
    load_iwslt()