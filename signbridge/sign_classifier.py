"""六类孤立动作GRU，网络结构使用PyTorch标准组件，不宣称算法原创。"""
from __future__ import annotations

import torch
from torch import nn


class SignClassifier(nn.Module):
    def __init__(self, input_dim=203, projection_dim=48, hidden_dim=48, num_classes=6):
        super().__init__()
        self.input_dim = input_dim
        self.projection = nn.Sequential(nn.Linear(input_dim, projection_dim), nn.LayerNorm(projection_dim), nn.GELU())
        self.gru = nn.GRU(projection_dim, hidden_dim, batch_first=True, bidirectional=False)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, frames, lengths):
        projected = self.projection(frames)
        sequence, _ = self.gru(projected)
        # 单向GRU的有效末帧不依赖后续padding，无须把padding当作真实输入末尾。
        positions = (lengths - 1).reshape(-1, 1, 1).expand(-1, 1, sequence.shape[2])
        final = sequence.gather(1, positions).squeeze(1)
        return self.classifier(final)
