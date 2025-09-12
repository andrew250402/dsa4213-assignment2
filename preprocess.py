import os
import re
import pickle
import numpy as np
from sklearn.model_selection import train_test_split

INPUT_DIR = "pmc_clean"       # cleaned body texts
OUTPUT_DIR = "processed2"      # save tokenized splits
TOKENIZATION = "word"         # "char" or "word"

os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_corpus():
    texts = []
    for fname in os.listdir(INPUT_DIR):
        if fname.endswith(".txt"):
            with open(os.path.join(INPUT_DIR, fname), "r", encoding="utf-8") as f:
                raw = f.read()
                cleaned = clean_text(raw)
                texts.append(cleaned)
    return "\n".join(texts)

# Remove citations, math, and figure/table references
def clean_text(text):
    # Remove citation markers like [1], [2], [4–6], [9–16], etc.
    text = re.sub(r"\[\d+(-\d+)?(,\s*\d+(-\d+)?)*\]", "", text)
    # Remove inline math expressions like #(1), #(2), etc.
    text = re.sub(r"#\(\d+\)", "", text)
    # Remove unicode math symbols and special characters
    text = re.sub(r"[∑≥≤⋅±≈≠≡→←∞∈∉∪∩√∫∂∆∇∏∑∗∘⊗⊕⊥⊤⊢⊨⊥⊤⊢⊨∃∀∅∧∨¬⇒⇔≪≫≮≯≰≱≲≳≶≷≸≹≺≻≼≽≾≿⊀⊁⊂⊃⊄⊅⊆⊇⊈⊉⊊⊋⊏⊐⊑⊒⊓⊔⊕⊖⊗⊘⊙⊚⊛⊜⊝⊞⊟⊠⊡⊢⊣⊤⊥⊦⊧⊨⊩⊪⊫⊬⊭⊮⊯⊰⊱⊲⊳⊴⊵⊶⊷⊸⊹⊺⊻⊼⊽⊾⊿⟀⟁⟂⟃⟄⟅⟆⟇⟈⟉⟊⟋⟌⟍⟎⟏⟐⟑⟒⟓⟔⟕⟖⟗⟘⟙⟚⟛⟜⟝⟞⟟⟠⟡⟢⟣⟤⟥⟦⟧⟨⟩⟪⟫⟬⟭⟮⟯⟰⟱⟲⟳⟴⟵⟶⟷⟸⟹⟺⟻⟼⟽⟾⟿]+", "", text)
    # Remove figure/table references (e.g., Figure 1, Table 2, etc.)
    text = re.sub(r"(Figure|Table)\s*\d+[A-Za-z]?", "", text, flags=re.IGNORECASE)
    # Remove extra spaces left by removals
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def tokenize(text, mode="word"):
    if mode == "char":
        return list(text)
    elif mode == "word":
        # split on whitespace and remove punctuation-only tokens
        tokens = re.findall(r"\b\w+\b", text.lower())
        return tokens
    else:
        raise ValueError("Unknown tokenization mode: choose 'char' or 'word'")

def build_vocab(tokens):
    vocab = sorted(set(tokens))
    stoi = {s: i for i, s in enumerate(vocab)}
    itos = {i: s for s, i in stoi.items()}
    return vocab, stoi, itos

def numericalize(tokens, stoi):
    return np.array([stoi[tok] for tok in tokens if tok in stoi], dtype=np.int32)

def save_data(train, val, test, stoi, itos, vocab):
    np.save(os.path.join(OUTPUT_DIR, "train.npy"), train)
    np.save(os.path.join(OUTPUT_DIR, "val.npy"), val)
    np.save(os.path.join(OUTPUT_DIR, "test.npy"), test)

    with open(os.path.join(OUTPUT_DIR, "vocab.pkl"), "wb") as f:
        pickle.dump({"stoi": stoi, "itos": itos, "vocab": vocab}, f)

if __name__ == "__main__":
    print("Loading corpus...")
    text = load_corpus()
    print(f"Corpus length (chars): {len(text)}")

    print("Tokenizing...")
    tokens = tokenize(text, mode=TOKENIZATION)
    print(f"Total tokens: {len(tokens)}")

    print("Building vocab...")
    vocab, stoi, itos = build_vocab(tokens)
    print(f"Vocab size: {len(vocab)}")

    print("Numericalizing...")
    data = numericalize(tokens, stoi)

    print("Splitting into train/val/test...")
    train_tokens, test_tokens = train_test_split(data, test_size=0.1, random_state=42)
    train_tokens, val_tokens = train_test_split(train_tokens, test_size=0.111, random_state=42)
    # (0.111 of 0.9 ≈ 0.1 → 80/10/10 split)

    print("Saving...")
    save_data(train_tokens, val_tokens, test_tokens, stoi, itos, vocab)
    print("✅ Preprocessing complete! Files saved in", OUTPUT_DIR)
