"""The two autoencoders. Both squeeze a 30 x 6 window through a small code
(the "latent" vector) and rebuild it. Trained on normal flights only, they
rebuild normal windows well; a window they rebuild badly is unusual.
"""
import torch
from torch import nn


class DenseAE(nn.Module):
    """Flattens the window to 180 numbers: sees all points at once, but has no
    idea that they are in time order."""

    def __init__(self, n_feat, win, hidden, latent):
        super().__init__()
        self.win, self.n_feat = win, n_feat
        self.encoder = nn.Sequential(
            nn.Linear(win * n_feat, hidden), nn.ReLU(), nn.Linear(hidden, latent))
        self.decoder = nn.Sequential(
            nn.Linear(latent, hidden), nn.ReLU(), nn.Linear(hidden, win * n_feat))

    def forward(self, x):                      # x: (batch, win, n_feat)
        z = self.encoder(x.flatten(1))
        return self.decoder(z).view(-1, self.win, self.n_feat)


class LSTMAE(nn.Module):
    """Reads the window point by point in time order. The last hidden state is
    the summary of the whole window; the decoder unrolls it back into 30
    points."""

    def __init__(self, n_feat, win, hidden, latent):
        super().__init__()
        self.win = win
        self.encoder = nn.LSTM(n_feat, hidden, batch_first=True)
        self.to_latent = nn.Linear(hidden, latent)
        self.decoder = nn.LSTM(latent, hidden, batch_first=True)
        self.out = nn.Linear(hidden, n_feat)

    def forward(self, x):                      # x: (batch, win, n_feat)
        _, (h, _) = self.encoder(x)            # h: (1, batch, hidden)
        z = self.to_latent(h[-1])              # (batch, latent)
        z = z.unsqueeze(1).repeat(1, self.win, 1)   # same code at every step
        y, _ = self.decoder(z)
        return self.out(y)


MODELS = {"dense": DenseAE, "lstm": LSTMAE}
