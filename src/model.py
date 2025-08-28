from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class ModelConfig:
    num_classes: int = 6
    n_mels: int = 64
    aux_dim: int = 22  # h1h2,centroid,rolloff, f0d(6),wound(6), rms,atk, eq(5)
    dropout: float = 0.2


class ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, pool: Tuple[int, int]):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(c_out)
        self.act = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=pool)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        x = self.pool(x)
        return x


class StringCNN(nn.Module):
    def __init__(self, cfg: Optional[ModelConfig] = None, use_aux: bool = True):
        super().__init__()
        self.cfg = cfg or ModelConfig()
        self.use_aux = use_aux

        self.block1 = ConvBlock(1, 32, pool=(2, 2))
        self.block2 = ConvBlock(32, 64, pool=(2, 2))
        self.block3 = ConvBlock(64, 128, pool=(2, 2))

        self.gap = nn.AdaptiveAvgPool2d((1, 1))

        fc_in = 128
        if self.use_aux:
            fc_in += 128  # 時系列aux→T方向GAP→128次元へ投影
            self.aux_proj = nn.Sequential(
                nn.Conv1d(self.cfg.aux_dim, 64, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool1d(1),
                nn.Flatten(),
                nn.Linear(64, 128),
                nn.ReLU(inplace=True),
            )

        self.fc = nn.Sequential(
            nn.Linear(fc_in, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(128, self.cfg.num_classes),
        )

    def forward(self, mel: torch.Tensor, aux: Optional[torch.Tensor] = None) -> torch.Tensor:
        # mel: [B, 1, 64, T], aux: [B, 22, T]
        x = self.block1(mel)
        x = self.block2(x)
        x = self.block3(x)
        x = self.gap(x).flatten(1)  # [B, 128]

        if self.use_aux and aux is not None:
            a = self.aux_proj(aux)  # [B, 128]
            x = torch.cat([x, a], dim=1)

        logits = self.fc(x)
        return logits

