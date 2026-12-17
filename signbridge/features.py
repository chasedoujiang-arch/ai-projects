"""只用当前和过去帧构造有限数值输入，并区分观测、短时保持与缺失。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SAMPLE_RATE = 15
MAX_STEPS = int(np.ceil(SAMPLE_RATE * 6.1))

POSE_INDICES = (0, 11, 12, 13, 14, 15, 16)
REFERENCE_NAMES = ["reference_observed", "reference_held", "reference_valid", "delta_seconds_scaled"]
POSE_NAMES = [f"pose_{joint}_{field}" for joint in POSE_INDICES for field in ("x", "y", "visibility")]
HAND_NAMES = [
    name for side in ("left", "right")
    for name in ([f"{side}_global_{joint}_{axis}" for joint in range(21) for axis in ("x", "y")]
                 + [f"{side}_local_{joint}_{axis}" for joint in range(21) for axis in ("x", "y")]
                 + [f"{side}_{flag}" for flag in ("observed", "held", "global_valid", "local_valid", "age_scaled")])
]
FEATURE_NAMES = REFERENCE_NAMES + POSE_NAMES + HAND_NAMES
FEATURE_DIM = len(FEATURE_NAMES)  # 203


@dataclass
class HandState:
    points: np.ndarray | None = None
    observed_time: float | None = None


class CausalFeatureBuilder:
    """每个片段创建一个实例；最大保持时长按真实秒数，非固定帧数。"""
    def __init__(self, width: int, height: int, max_hold_seconds: float = 0.08):
        if width <= 0 or height <= 0 or not 0 <= max_hold_seconds <= 0.2:
            raise ValueError("画面尺寸须为正，保持时长须在0—0.2秒内。")
        self.size = np.asarray([width, height], dtype=np.float64)
        self.max_hold_seconds = float(max_hold_seconds)
        self.hands = [HandState(), HandState()]
        self.previous_time = None
        self.reference = None
        self.reference_time = None

    def process(self, timestamp, pose, left, right, presence):
        timestamp = float(timestamp)
        if not np.isfinite(timestamp) or (self.previous_time is not None and timestamp <= self.previous_time):
            raise ValueError("时间必须有限且严格递增。")
        pose = np.asarray(pose, dtype=np.float64)
        hands = [np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)]
        presence = np.asarray(presence, dtype=bool)
        if pose.shape != (33, 4) or any(h.shape != (21, 3) for h in hands) or presence.shape != (3,):
            raise ValueError("关键点数组形状不符合约定。")
        if presence[0] and not np.isfinite(pose).all():
            raise ValueError("身体观测标记与数值不一致。")
        for side in range(2):
            if presence[side + 1] and not np.isfinite(hands[side]).all():
                raise ValueError("手部观测标记与数值不一致。")
        delta = 0.0 if self.previous_time is None else timestamp - self.previous_time
        reference_observed = False
        if presence[0] and min(pose[11, 3], pose[12, 3]) >= 0.5:
            shoulders = pose[[11, 12], :2] * self.size
            scale = float(np.linalg.norm(shoulders[0] - shoulders[1]))
            if scale >= 5.0:
                self.reference = (shoulders.mean(axis=0), scale)
                self.reference_time = timestamp
                reference_observed = True
        reference_valid = self.reference_time is not None and timestamp - self.reference_time <= 0.1 + 1e-9
        reference_held = bool(reference_valid and not reference_observed)
        center, scale = self.reference if reference_valid else (np.zeros(2), 1.0)
        pieces = [np.asarray([reference_observed, reference_held, reference_valid, min(delta / 0.2, 1.0)])]
        pose_values = np.zeros((len(POSE_INDICES), 3), dtype=np.float64)
        if presence[0]:
            for slot, index in enumerate(POSE_INDICES):
                visibility = float(np.clip(pose[index, 3], 0, 1))
                pose_values[slot, 2] = visibility
                if reference_valid and visibility >= 0.5:
                    pose_values[slot, :2] = np.clip((pose[index, :2] * self.size - center) / scale, -10, 10)
        pieces.append(pose_values.ravel())
        audit = {"hand_observed": [], "hand_held": [], "hand_global_valid": [],
                 "hand_local_valid": [], "reference_valid": bool(reference_valid)}
        for side, hand in enumerate(hands):
            state = self.hands[side]
            observed = bool(presence[side + 1])
            if observed:
                state.points = hand.copy()
                state.observed_time = timestamp
            age = float("inf") if state.observed_time is None else timestamp - state.observed_time
            held = bool(not observed and self.max_hold_seconds > 0 and age <= self.max_hold_seconds + 1e-9)
            available = observed or held
            global_xy, local_xy = np.zeros((21, 2)), np.zeros((21, 2))
            global_valid, local_valid = False, False
            if available:
                pixels = state.points[:, :2] * self.size
                palm_scale = float(np.linalg.norm(pixels[9] - pixels[0]))
                if reference_valid:
                    global_xy = np.clip((pixels - center) / scale, -10, 10)
                    global_valid = True
                if palm_scale >= 1.0:
                    local_xy = np.clip((pixels - pixels[0]) / palm_scale, -10, 10)
                    local_valid = True
            flags = np.asarray([observed, held, global_valid, local_valid, min(age / 0.25, 1.0)])
            pieces.extend([global_xy.ravel(), local_xy.ravel(), flags])
            for key, value in [("hand_observed", observed), ("hand_held", held),
                               ("hand_global_valid", global_valid), ("hand_local_valid", local_valid)]:
                audit[key].append(value)
        vector = np.concatenate(pieces).astype(np.float32)
        if vector.shape != (FEATURE_DIM,) or not np.isfinite(vector).all():
            raise ValueError("模型输入不是有限的203维向量。")
        self.previous_time = timestamp
        return vector, audit


def build_sequence(pose, left, right, presence, timestamps, width, height, max_hold_seconds=0.08):
    timestamps = np.asarray(timestamps, dtype=np.float64)
    if timestamps.ndim != 1 or len(timestamps) == 0:
        raise ValueError("片段时间信息不能为空。")
    if any(len(values) != len(timestamps) for values in (pose, left, right, presence)):
        raise ValueError("关键点与时间戳帧数不一致。")
    builder = CausalFeatureBuilder(width, height, max_hold_seconds)
    vectors, audits = [], []
    for index, stamp in enumerate(timestamps):
        vector, audit = builder.process(stamp, pose[index], left[index], right[index], presence[index])
        vectors.append(vector); audits.append(audit)
    return np.stack(vectors), audits
