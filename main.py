import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from dataset import TokenDataset
from model_rnn import LSTMModel
from model_transformer import TransformerLM
import pickle
import numpy as np
import time
import logging
import os
from config import *

# ===== Logger setup =====
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger()
logger.info("===== Training Config =====")
for k, v in [(k, globals()[k]) for k in ["SEQ_LEN","BATCH_SIZE","LR","EPOCHS","DEVICE","TRAIN_MODEL"]]:
    logger.info(f"{k}: {v}")

# ===== Load Data =====
train_data = "processed/train.npy"
val_data = "processed/val.npy"
test_data = "processed/test.npy"

with open("processed/vocab.pkl", "rb") as f:
    vocab_data = pickle.load(f)
stoi, itos, vocab = vocab_data["stoi"], vocab_data["itos"], vocab_data["vocab"]
VOCAB_SIZE = len(vocab)

def get_loader(data_path):
    dataset = TokenDataset(data_path, seq_len=SEQ_LEN)
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

train_loader = get_loader(train_data)
val_loader = get_loader(val_data)
test_loader = get_loader(test_data)

# ===== Training / Validation =====
def train_one_epoch(model, loader, optimizer, criterion, name="model"):
    model.train()
    total_loss = 0
    for batch_idx, (x, y) in enumerate(loader, start=1):
        x, y = x.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()
        logits, _ = model(x) if isinstance(model, LSTMModel) else (model(x), None)
        loss = criterion(logits.view(-1, VOCAB_SIZE), y.view(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
        if batch_idx % 10 == 0 or batch_idx == len(loader):
            avg_loss = total_loss / batch_idx
            logger.info(f"[{name}] Batch {batch_idx}/{len(loader)} | Avg Train Loss: {avg_loss:.4f}")
    return total_loss / len(loader)

def validate(model, loader, criterion, name="model"):
    model.eval()
    total_loss = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            logits, _ = model(x) if isinstance(model, LSTMModel) else (model(x), None)
            loss = criterion(logits.view(-1, VOCAB_SIZE), y.view(-1))
            total_loss += loss.item()
    avg_loss = total_loss / len(loader)
    ppl = np.exp(avg_loss)
    return avg_loss, ppl

def train_model(model, train_loader, val_loader, name="model"):
    model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()
    best_val_loss = float("inf")

    for epoch in range(1, EPOCHS + 1):
        start_time = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, name=name)
        val_loss, val_ppl = validate(model, val_loader, criterion, name=name)
        epoch_time = time.time() - start_time

        logger.info(
            f"[{name}] Epoch {epoch}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
            f"Val PPL: {val_ppl:.2f} | Time: {epoch_time:.1f}s"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_path = os.path.join(SAVE_DIR, f"{name}_best.pt")
            torch.save(model.state_dict(), save_path)
            logger.info(f"[{name}] Saved improved model to {save_path}")

    return model

# ===== Text generation =====
def generate_text(model, seed_text, length=50, temp=1.0):
    model.eval()
    tokens = [stoi[t] for t in seed_text.split() if t in stoi]
    for _ in range(length):
        x = torch.tensor(tokens[-SEQ_LEN:], dtype=torch.long).unsqueeze(0).to(DEVICE)
        logits, _ = model(x) if isinstance(model, LSTMModel) else (model(x), None)
        probs = F.softmax(logits[0, -1]/temp, dim=-1)
        next_token = torch.multinomial(probs, 1).item()
        tokens.append(next_token)
    return " ".join([itos[t] for t in tokens if t in itos])

# ===== Main =====
if __name__ == "__main__":
    models_to_train = []
    if TRAIN_MODEL in ["lstm", "both"]:
        models_to_train.append(("LSTM", LSTMModel(VOCAB_SIZE)))
    if TRAIN_MODEL in ["transformer", "both"]:
        models_to_train.append(("Transformer", TransformerLM(VOCAB_SIZE)))

    for name, model in models_to_train:
        logger.info(f"=== Training {name} model ===")
        model = train_model(model, train_loader, val_loader, name=name)

        test_loss, test_ppl = validate(model, test_loader, nn.CrossEntropyLoss(), name=name)
        logger.info(f"[{name}] Test Loss: {test_loss:.4f} | Test PPL: {test_ppl:.2f}")

        for temp in TEMPERATURES:
            sample = generate_text(model, seed_text=SEED_TEXT, length=50, temp=temp)
            logger.info(f"[{name}] Sample (temp={temp}): {sample}")
