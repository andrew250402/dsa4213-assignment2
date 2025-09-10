import torch
import os

# ===== General Config =====
SEQ_LEN = 128
BATCH_SIZE = 512
LR = 1e-3
EPOCHS = 5  # increase for actual training
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ===== Model Selection =====
# "lstm", "transformer", or "both"
TRAIN_MODEL = "both"

# ===== Logging & Checkpoints =====
LOG_FILE = "training.log"
SAVE_DIR = "checkpoints"
os.makedirs(SAVE_DIR, exist_ok=True)

# ===== Generation Config =====
TEMPERATURES = [0.7, 1.0, 1.3]
SEED_TEXT = "the patient"
