"""独立诊断候选；不替换原模型，也不宣称结构原创。"""

import torch
from torch import nn

from sign_classifier import SignClassifier


class PooledSignClassifier(SignClassifier):
    """对单向GRU的有效状态取均值与最大值，保留全段信息。"""
    def __init__(self, input_dim=203, projection_dim=48, hidden_dim=48, num_classes=6):
        super().__init__(input_dim, projection_dim, hidden_dim, num_classes)
        self.classifier = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, frames, lengths):
        sequence, _ = self.gru(self.projection(frames))
        valid = torch.arange(sequence.shape[1], device=frames.device)[None, :] < lengths[:, None]
        mean = (sequence * valid[:, :, None]).sum(dim=1) / lengths[:, None]
        maximum = sequence.masked_fill(~valid[:, :, None], float("-inf")).amax(dim=1)
        return self.classifier(torch.cat([mean, maximum], dim=1))
