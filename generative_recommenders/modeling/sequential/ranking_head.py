# pyre-unsafe
"""Per-position click-prediction head used in joint retrieval+ranking training."""

import torch
import torch.nn as nn


class RankingHead(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        hidden_dim: int = 128,
        dropout_rate: float = 0.1,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)
