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
import itertools
import matplotlib.pyplot as plt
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
for k, v in [(k, globals()[k]) for k in ["SEQ_LEN","BATCH_SIZE","LR","EPOCHS","DEVICE","TRAIN_MODEL", "DROPOUT", "TEMPERATURES", "SEED_TEXT"]]:
    logger.info(f"{k}: {v}")

# def setup_logging():
#     """Configure logging format and handlers"""
#     formatter = logging.Formatter(
#         fmt="%(asctime)s|%(levelname)-8s|%(filename)s:%(lineno)-15s|%(message)s",
#         datefmt="%Y-%m-%d %H:%M:%S"
#     )
#     sh = logging.StreamHandler()
#     sh.setFormatter(formatter)
#     logging.basicConfig(level=logging.INFO, handlers=[sh])
#     return logging.getLogger(__name__)
# logger = setup_logging()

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
        if batch_idx % 100 == 0 or batch_idx == len(loader):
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
    # Add weight decay for regularization
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    # Add label smoothing for regularization
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    best_val_loss = float("inf")
    train_losses = []
    val_losses = []

    for epoch in range(1, EPOCHS + 1):
        start_time = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, name=name)
        val_loss, val_ppl = validate(model, val_loader, criterion, name=name)
        epoch_time = time.time() - start_time

        train_losses.append(train_loss)
        val_losses.append(val_loss)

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

    # Plot and save the loss curves
    # Try to extract dropout and context length (SEQ_LEN) for filename
    dropout = None
    if hasattr(model, 'dropout'):
        dropout = model.dropout if isinstance(model.dropout, float) else getattr(model.dropout, 'p', None)
    elif hasattr(model, 'transformer') and hasattr(model.transformer.layers[0], 'dropout'):
        dropout = model.transformer.layers[0].dropout if isinstance(model.transformer.layers[0].dropout, float) else getattr(model.transformer.layers[0].dropout, 'p', None)
    if dropout is None:
        dropout = 'unk'
    else:
        dropout = float(dropout)

    context_len = SEQ_LEN if 'SEQ_LEN' in globals() else 'unk'
    plot_filename = f"loss_curve_{name}_drop{dropout}_ctx{context_len}.png"
    plot_path = os.path.join(PLOT_DIR, plot_filename)

    plt.figure()
    plt.plot(range(1, EPOCHS + 1), train_losses, label='Train Loss')
    plt.plot(range(1, EPOCHS + 1), val_losses, label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title(f"Loss Curve ({name}, dropout={dropout}, ctx={context_len})")
    plt.legend()
    plt.savefig(plot_path)
    plt.close()
    logger.info(f"[{name}] Saved loss curve to {plot_path}")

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

    # Support grid search over SEQ_LEN and DROPOUT
    seq_lens = SEQ_LEN if isinstance(SEQ_LEN, list) else [SEQ_LEN]
    dropouts = DROPOUT if isinstance(DROPOUT, list) else [DROPOUT]
    for seq_len, dropout in itertools.product(seq_lens, dropouts):
        logger.info(f"===== Starting run: SEQ_LEN={seq_len}, DROPOUT={dropout} =====")
        # Patch global SEQ_LEN and DROPOUT for this run
        globals()['SEQ_LEN'] = seq_len
        globals()['DROPOUT'] = dropout
        # Prepare data loaders for this context length
        train_loader = get_loader(train_data)
        val_loader = get_loader(val_data)
        test_loader = get_loader(test_data)

        models_to_train = []
        if TRAIN_MODEL in ["lstm", "both"]:
            models_to_train.append(("LSTM", LSTMModel(VOCAB_SIZE, emb_size=128, hidden_size=256, num_layers=2, dropout=dropout)))
        if TRAIN_MODEL in ["transformer", "both"]:
            models_to_train.append(("Transformer", TransformerLM(VOCAB_SIZE, emb_size=128, nhead=4, nhid=256, nlayers=2, dropout=dropout)))

        for name, model in models_to_train:
            try:
                logger.info(f"=== Training {name} model (SEQ_LEN={seq_len}, DROPOUT={dropout}) ===")
                model = train_model(model, train_loader, val_loader, name=name)

                # Load the best saved model for validation/testing
                save_path = os.path.join(SAVE_DIR, f"{name}_best.pt")
                model.load_state_dict(torch.load(save_path, map_location=DEVICE))
                model.to(DEVICE)

                test_loss, test_ppl = validate(model, test_loader, nn.CrossEntropyLoss(), name=name)
                logger.info(f"[{name}] Test Loss: {test_loss:.4f} | Test PPL: {test_ppl:.2f} | SEQ_LEN={seq_len} | DROPOUT={dropout}")

                for temp in TEMPERATURES:
                    sample = generate_text(model, seed_text=SEED_TEXT, length=50, temp=temp)
                    logger.info(f"[{name}] Sample (temp={temp}, SEQ_LEN={seq_len}, DROPOUT={dropout}): {sample}")

            except Exception as e:
                logger.error(f"Error during training {name} (SEQ_LEN={seq_len}, DROPOUT={dropout}): {e}")
                continue
            finally:
                torch.cuda.empty_cache()
                logger.info(f"Finished with {name} model (SEQ_LEN={seq_len}, DROPOUT={dropout}).\n")

