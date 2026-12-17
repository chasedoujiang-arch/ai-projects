"""独立候选：在有效手部观测时刻汇聚GRU状态；无手时回退全段。"""

import torch

from diagnostic_models import PooledSignClassifier
from features import FEATURE_NAMES

LEFT_OBSERVED = FEATURE_NAMES.index("left_observed")
RIGHT_OBSERVED = FEATURE_NAMES.index("right_observed")


def observation_pool_mask(frames, lengths):
    valid = torch.arange(frames.shape[1], device=frames.device)[None, :] < lengths[:, None]
    observed = ((frames[:, :, LEFT_OBSERVED] > 0.5) | (frames[:, :, RIGHT_OBSERVED] > 0.5)) & valid
    # 不让padding里的标记影响“整段没有手”的回退决定。
    return torch.where(observed.any(dim=1, keepdim=True), observed, valid)


def masked_observation_readout(model, frames, lengths):
    sequence, _ = model.gru(model.projection(frames))
    mask = observation_pool_mask(frames, lengths)
    mean = (sequence * mask[:, :, None]).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp_min(1)
    maximum = sequence.masked_fill(~mask[:, :, None], float("-inf")).amax(dim=1)
    return model.classifier(torch.cat([mean, maximum], dim=1))


class ObservationSignClassifier(PooledSignClassifier):
    """与原汇聚模型同参数、同初始化，只改变汇聚掩码；保留缺失时刻的递归处理。"""
    def forward(self, frames, lengths):
        return masked_observation_readout(self, frames, lengths)
