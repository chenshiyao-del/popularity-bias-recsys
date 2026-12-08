"""GRU: read a user's last few items in order and predict the next one.

Settings: SEQ_LEN = recent items the model reads, DIM = size of item vectors and GRU,
EPOCHS = passes over the data, BATCH = users per training step.
"""
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

SEQ_LEN, DIM, EPOCHS, BATCH = 5, 64, 5, 64

class GRUModel(nn.Module):
    def __init__(self, n_items):
        super().__init__()
        self.emb = nn.Embedding(n_items + 1, DIM)   
        self.gru = nn.GRU(DIM, DIM, batch_first=True)
        self.out = nn.Linear(DIM, n_items)         

    def forward(self, x):
        h, _ = self.gru(self.emb(x))
        return self.out(h[:, -1])                  

def build(u, i, cnt, n_users, n_items, dev, row_slicer):
    """Train the GRU to predict each user's last training item from the SEQ_LEN items before it.

    Args:
        u, i: user and item index of every training interaction, sorted by user, then time.
        cnt: number of training interactions per item (unused here).
        n_users, n_items: number of users and items.
        dev: torch device ("cuda" or "cpu").
        row_slicer: helper from run.py for pulling sparse rows onto the GPU (unused here).

    Returns:
        score(a, b, rows): scores of every item for users a..b-1, from their last SEQ_LEN items.
    """
    seqs = np.zeros((n_users, SEQ_LEN + 1), dtype=np.int64)
    for user, items in enumerate(np.split(i + 1, np.flatnonzero(np.diff(u)) + 1)):
        last = items[-(SEQ_LEN + 1):]
        seqs[user, -len(last):] = last
    seqs = torch.tensor(seqs)

    X, y = seqs[:, :-1], seqs[:, -1] - 1
    loader = DataLoader(TensorDataset(X, y), batch_size=BATCH, shuffle=True)

    model = GRUModel(n_items).to(dev)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    model.train()
    for epoch in range(EPOCHS):
        for X_b, y_b in loader:
            loss = loss_fn(model(X_b.to(dev)), y_b.to(dev))
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
        print(f"epoch {epoch + 1}: loss {loss.item():.4f}")

    model.eval()
    def score(a, b, rows):
        with torch.no_grad():
            return model(seqs[a:b, 1:].to(dev))
    return score
