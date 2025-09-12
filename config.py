import torch
import os

# ===== General Config =====
SEQ_LEN = [128, 256]
BATCH_SIZE = 128
LR = 5e-4
EPOCHS = 5  # increase for actual training
DROPOUT = [0.0, 0.2]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WEIGHT_DECAY = 5e-4
LABEL_SMOOTHING = 0.1
# ===== Model Selection =====
# "lstm", "transformer", or "both"
TRAIN_MODEL = "both"

# ===== Logging & Checkpoints =====
LOG_FILE = "training.log"
SAVE_DIR = "checkpoints"
PLOT_DIR = "plots"
os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)

# ===== Generation Config =====
TEMPERATURES = [0.7, 1.0, 1.3]
SEED_TEXT = "the patient"
