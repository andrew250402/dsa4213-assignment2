import numpy as np
import torch
from torch.utils.data import Dataset

class TokenDataset(Dataset):
    def __init__(self, data_path, seq_len=128):
        self.data = np.load(data_path)
        self.seq_len = seq_len

    def __len__(self):
        return len(self.data) - self.seq_len

    def __getitem__(self, idx):
        x = self.data[idx : idx + self.seq_len]
        y = self.data[idx + 1 : idx + 1 + self.seq_len]
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)
