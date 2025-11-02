# scripts/preprocess.py

from datasets import load_dataset
from tokenizers import Tokenizer, models, trainers, pre_tokenizers

# Build tokenizers for English and German
def build_tokenizer(examples, lang, vocab_size=16000):
    sentences = [ex['translation'][lang] for ex in examples]
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["[PAD]", "[UNK]", "[SOS]", "[EOS]"]
    )
    tokenizer.train_from_iterator(sentences, trainer)
    return tokenizer

# Encode sentences using the tokenizer
def encode_sentence(tokenizer, sentence, max_length=64):
    sos_id = tokenizer.token_to_id("[SOS]")
    eos_id = tokenizer.token_to_id("[EOS]")
    ids = [sos_id] + tokenizer.encode(sentence).ids[:max_length-2] + [eos_id]
    pad_id = tokenizer.token_to_id("[PAD]")
    padded = ids + [pad_id] * (max_length - len(ids)) if len(ids) < max_length else ids[:max_length]
    return padded

if __name__ == "__main__":
    # Load WMT16 English-German dataset
    dataset = load_dataset("wmt16", "de-en")
    # Use a subset for tokenizer training
    train_samples = dataset['train'].select(range(50000))

    print("Building English tokenizer...")
    en_tokenizer = build_tokenizer(train_samples, "en")
    print("Building German tokenizer...")
    de_tokenizer = build_tokenizer(train_samples, "de")

    # Save tokenizers
    en_tokenizer.save("data/en_tokenizer.json")
    de_tokenizer.save("data/de_tokenizer.json")
    print("Tokenizers saved to data/")

    # Example: Tokenize first 3 samples for both languages
    for i in range(3):
        ex = train_samples[i]['translation']
        en_ids = encode_sentence(en_tokenizer, ex['en'])
        de_ids = encode_sentence(de_tokenizer, ex['de'])
        print(f"Sample {i+1}:")
        print("EN:", ex['en'])
        print("EN tokens:", en_tokenizer.encode(ex['en']).tokens)
        print("EN ids:", en_ids)
        print("DE:", ex['de'])
        print("DE tokens:", de_tokenizer.encode(ex['de']).tokens)
        print("DE ids:", de_ids)
        print("-" * 30)
