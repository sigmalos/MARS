"""Temporal and market-state modules from the original MASTER pre-experiment."""

import torch
from torch import nn
from torch.nn import functional as F


# Return volatility of CSI300, CSI500 and CSI800 over 5/10/20/30/60 days.
VOLATILITY_COLUMNS = (2, 6, 10, 14, 18, 23, 27, 31, 35, 39, 44, 48, 52, 56, 60)


class MultiScaleTemporalConv(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.kernels = (1, 3, 5)
        self.branches = nn.ModuleList(
            nn.Conv1d(d_model, d_model, size, groups=d_model) for size in self.kernels
        )
        self.fuse = nn.Linear(len(self.kernels) * d_model, d_model)
        nn.init.zeros_(self.fuse.weight)
        nn.init.zeros_(self.fuse.bias)

    def forward(self, x):
        h = x.transpose(1, 2)
        branches = [F.gelu(conv(F.pad(h, (size - 1, 0)))) for size, conv in zip(self.kernels, self.branches)]
        return x + self.fuse(torch.cat(branches, dim=1).transpose(1, 2))


class DynamicMarketGate(nn.Module):
    def __init__(self, d_input, d_output):
        super().__init__()
        self.encoder = nn.GRU(d_input, 64, batch_first=True)
        self.delta = nn.Linear(64, d_output)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)

    def forward(self, market):
        state, _ = self.encoder(market)
        return self.delta(state)


class VolatilityEncoder(nn.Module):
    def __init__(self, n_heads):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(len(VOLATILITY_COLUMNS), 32), nn.ReLU(), nn.Linear(32, n_heads))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, market):
        return 2 * torch.sigmoid(self.net(market[:, VOLATILITY_COLUMNS]))
