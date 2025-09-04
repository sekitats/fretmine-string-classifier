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
    dropout: float = 0.2
    base_channels: int = 32  # 32→64→128 のベース幅


class ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, pool: Tuple[int, int] = (2, 2)):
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
    """
    Inputs:
      mel: [B, 1, M, T]  (M は通常 64)
      aux: [B, C, T]     (C は実データに依存。LazyConv1d で自動確定)
    """
    def __init__(self, cfg: Optional[ModelConfig] = None, use_aux: bool = True):
        super().__init__()
        self.cfg = cfg or ModelConfig()
        self.use_aux = use_aux

        c1, c2, c3 = self.cfg.base_channels, self.cfg.base_channels * 2, self.cfg.base_channels * 4
        self.block1 = ConvBlock(1, c1, pool=(2, 2))
        self.block2 = ConvBlock(c1, c2, pool=(2, 2))
        self.block3 = ConvBlock(c2, c3, pool=(2, 2))

        self.gap2d = nn.AdaptiveAvgPool2d((1, 1))  # mel側
        fc_in = c3

        if self.use_aux:
            # in_channels は最初の forward で aux の C に自動合わせ
            self.aux_proj = nn.Sequential(
                nn.LazyConv1d(64, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool1d(1),
                nn.Flatten(),           # -> [B, 64]
                nn.Linear(64, c3),      # -> [B, c3] に揃える
                nn.ReLU(inplace=True),
                nn.Dropout(self.cfg.dropout),
            )
            fc_in += c3

        self.fc = nn.Sequential(
            nn.Linear(fc_in, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(128, self.cfg.num_classes),
        )

    def forward(self, mel: torch.Tensor, aux: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        mel: [B, 1, M, T], aux: [B, C, T] or None
        注意: 3回の(2,2)プーリングを通るので、Tは >= 8 を推奨
        """
        # mel branch
        x = self.block1(mel)
        x = self.block2(x)
        x = self.block3(x)
        x = self.gap2d(x).flatten(1)  # [B, c3]

        # aux branch
        if self.use_aux:
            if aux is None:
                raise ValueError("use_aux=True ですが aux=None が渡されました。データ/前処理をご確認ください。")
            a = self.aux_proj(aux)     # [B, c3]
            x = torch.cat([x, a], dim=1)

        logits = self.fc(x)
        return logits

