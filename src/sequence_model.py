"""
sequence_model.py — GRU autoencoder over per-entity session sequences.
Trained on TRAIN-split normal sessions only.
"""
import numpy as np
import pandas as pd
try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    TORCH_AVAILABLE = True
except ImportError:  # Keep the tabular/rule detector runnable in lean installs.
    torch = None
    class _NNFallback:
        Module = object
    nn = _NNFallback()
    DataLoader = TensorDataset = None
    TORCH_AVAILABLE = False

from config import SEQUENCE_LEN, SESSION_FEATURE_COLS


class GRUAutoencoder(nn.Module):
    def __init__(self, input_dim, hidden=32):
        super().__init__()
        self.hidden = hidden
        self.encoder = nn.GRU(input_dim, hidden, batch_first=True)
        self.decoder = nn.GRU(hidden, hidden, batch_first=True)
        self.output = nn.Linear(hidden, input_dim)

    def forward(self, x):
        _, h = self.encoder(x)
        h_seq = h.repeat(x.size(1), 1, 1).permute(1, 0, 2)
        decoded, _ = self.decoder(h_seq)
        return self.output(decoded)


def build_sequences(feat_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    seqs, indices = [], []
    for _, g in feat_df.groupby("entity_id"):
        # Keep the caller's row indexes.  Resetting here used to make scores
        # land on unrelated rows when they were written back to the full frame.
        g = g.sort_values("timestamp")
        vals = g[SESSION_FEATURE_COLS].fillna(0).values
        orig_idx = g.index.to_numpy()
        for i in range(SEQUENCE_LEN, len(g)):
            seqs.append(vals[i - SEQUENCE_LEN:i])
            indices.append(orig_idx[i])
    if not seqs:
        return np.zeros((0, SEQUENCE_LEN, len(SESSION_FEATURE_COLS))), np.array([])
    return np.array(seqs, dtype=np.float32), np.array(indices)


def train_sequence_model(feat_df: pd.DataFrame, epochs=15, lr=1e-3):
    if not TORCH_AVAILABLE:
        return None
    train_normal = feat_df[(feat_df["split"] == "train") & (feat_df["label"] == "normal")]
    X, _ = build_sequences(train_normal)
    if len(X) < 50:
        return None

    model = GRUAutoencoder(len(SESSION_FEATURE_COLS))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    loader = DataLoader(TensorDataset(torch.tensor(X)), batch_size=64, shuffle=True)

    model.train()
    for _ in range(epochs):
        for (batch,) in loader:
            opt.zero_grad()
            recon = model(batch)
            loss = loss_fn(recon, batch)
            loss.backward()
            opt.step()
    return model


def score_sequences(feat_df: pd.DataFrame, model) -> pd.Series:
    scores = pd.Series(0.0, index=feat_df.index)
    if model is None or not TORCH_AVAILABLE:
        return scores

    X, indices = build_sequences(feat_df)
    if len(X) == 0:
        return scores

    model.eval()
    with torch.no_grad():
        batch = torch.tensor(X)
        recon = model(batch)
        mse = ((batch - recon) ** 2).mean(dim=(1, 2)).numpy()

    lo, hi = mse.min(), mse.max()
    norm = (mse - lo) / (hi - lo + 1e-9)
    for idx, s in zip(indices, norm):
        scores.loc[feat_df.index[idx]] = s
    return scores
