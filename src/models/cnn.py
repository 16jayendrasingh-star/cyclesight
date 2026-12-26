"""Compact multi-channel 2D ResNet-style CNN baseline for early-cycle battery tensors (Colab GPU)."""

from __future__ import annotations

import torch
import torch.nn as nn


class _ResBlock2D(nn.Module):
    def __init__(
        self, c_in: int, c_out: int, stride: tuple[int, int] = (1, 1), dropout: float = 0.15
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.act = nn.GELU()
        self.drop = nn.Dropout2d(dropout)
        self.skip = (
            nn.Sequential(
                nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False), nn.BatchNorm2d(c_out)
            )
            if (c_in != c_out or stride != (1, 1))
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.bn1(self.conv1(x)))
        h = self.drop(h)
        h = self.bn2(self.conv2(h))
        return self.act(h + self.skip(x))


class EarlyCycleResNetCNN(nn.Module):
    """Treats stacked early-cycle curves [B, C, K, L] as a compact multi-channel image."""

    def __init__(self, in_channels: int = 3, base_dim: int = 32, dropout: float = 0.25) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, base_dim, kernel_size=3, stride=(2, 4), padding=1, bias=False),
            nn.BatchNorm2d(base_dim),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(
            _ResBlock2D(base_dim, base_dim * 2, stride=(2, 2), dropout=0.1),
            _ResBlock2D(base_dim * 2, base_dim * 4, stride=(2, 2), dropout=0.15),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(base_dim * 4, 64),
            nn.GELU(),
            nn.Linear(64, 2),  # mu, log_var
        )

    def forward(self, curves: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.pool(self.blocks(self.stem(curves)))
        out = self.head(h)
        return {"eol_mu": out[:, 0], "eol_log_var": out[:, 1]}
