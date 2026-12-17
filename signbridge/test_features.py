"""Synthetic frames only. No videos, downloads, or trained weights required."""
import unittest
import numpy as np
from features import CausalFeatureBuilder, FEATURE_NAMES


class FeatureTests(unittest.TestCase):
    def test_short_gap_expires(self):
        pose, hand = np.zeros((33, 4)), np.zeros((21, 3))
        pose[[11, 12], 0] = [0.25, 0.75]
        pose[[11, 12], 3] = 1
        hand[9, 0] = 0.25
        builder = CausalFeatureBuilder(640, 480)
        for t, present, held in [(0, True, False), (0.04, False, True), (0.11, False, False)]:
            v, _ = builder.process(t, pose, hand, hand, [True, present, False])
            self.assertEqual(v.shape, (203,))
            self.assertTrue(np.isfinite(v).all())
            self.assertEqual(v[FEATURE_NAMES.index("left_held")], held)
        with self.assertRaises(ValueError):
            builder.process(0.11, pose, hand, hand, [True, True, False])
