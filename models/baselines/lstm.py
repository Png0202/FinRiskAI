"""PyTorch port of the original two-stage LSTM backbone for numeric sequences."""

import torch
from torch import nn


class RiskLSTM(nn.Module):
    def __init__(self, feature_count: int, hidden_size: int, dropout: float = 0.3):
        super().__init__()
        second_size = max(8, hidden_size // 2)
        self.encoder = nn.LSTM(feature_count, hidden_size, batch_first=True, bidirectional=True)
        self.summary = nn.LSTM(2 * hidden_size, second_size, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(second_size, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        encoded, _ = self.encoder(features)
        _, (hidden, _) = self.summary(self.dropout(encoded))
        return self.head(self.dropout(hidden[-1])).squeeze(-1)
