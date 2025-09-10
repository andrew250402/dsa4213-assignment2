import torch
import torch.nn as nn

class TransformerLM(nn.Module):
    def __init__(self, vocab_size, emb_size=128, nhead=4, nhid=256, nlayers=2, dropout=0.2):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, emb_size)
        self.pos_encoder = nn.Parameter(torch.zeros(1, 5000, emb_size))  # max seq_len 5000
        encoder_layer = nn.TransformerEncoderLayer(emb_size, nhead, nhid, dropout)
        self.transformer = nn.TransformerEncoder(encoder_layer, nlayers)
        self.fc = nn.Linear(emb_size, vocab_size)

    def forward(self, x):
        x = self.embed(x) + self.pos_encoder[:, :x.size(1), :]
        x = self.transformer(x)
        return self.fc(x)
