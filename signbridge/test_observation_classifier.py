"""汇聚回退、padding隔离及无手收尾不能改写动作结果的行为检查。"""
import unittest

import torch

from features import MAX_STEPS
from diagnostic_models import PooledSignClassifier
from observation_classifier import LEFT_OBSERVED, RIGHT_OBSERVED, ObservationSignClassifier


class ObservationChecks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)
        self.model = ObservationSignClassifier().eval()

    def test_same_parameters_and_initialization_as_original_pooling(self):
        torch.manual_seed(42)
        original = PooledSignClassifier().eval()
        self.assertEqual(sum(p.numel() for p in original.parameters()), 24582)
        self.assertEqual(set(self.model.state_dict()), set(original.state_dict()))
        for key, value in original.state_dict().items():
            torch.testing.assert_close(value, self.model.state_dict()[key], rtol=0, atol=0)

    def test_no_hand_fallback_matches_original_and_is_finite_for_one_frame(self):
        original = PooledSignClassifier().eval()
        original.load_state_dict(self.model.state_dict())
        x = torch.randn(2, MAX_STEPS, 203)
        x[:, :, [LEFT_OBSERVED, RIGHT_OBSERVED]] = 0
        lengths = torch.tensor([1, 44])
        with torch.inference_mode():
            expected, actual = original(x, lengths), self.model(x, lengths)
        self.assertTrue(torch.isfinite(actual).all())
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)

    def test_padding_flags_cannot_disable_no_hand_fallback(self):
        x = torch.randn(2, MAX_STEPS, 203)
        x[:, :, [LEFT_OBSERVED, RIGHT_OBSERVED]] = 0
        x[1, 5:17, RIGHT_OBSERVED] = 1
        lengths = torch.tensor([1, 30])
        changed = x.clone()
        for i, length in enumerate(lengths):
            changed[i, length:] = 100 * torch.randn_like(changed[i, length:])
            changed[i, length:, [LEFT_OBSERVED, RIGHT_OBSERVED]] = 1
        with torch.inference_mode():
            torch.testing.assert_close(self.model(x, lengths), self.model(changed, lengths), rtol=0, atol=0)

    def test_appended_no_hand_states_do_not_override_existing_hand_observations(self):
        x = torch.randn(1, MAX_STEPS, 203)
        x[:, :, [LEFT_OBSERVED, RIGHT_OBSERVED]] = 0
        x[:, 5:24, RIGHT_OBSERVED] = 1
        with torch.inference_mode():
            before = self.model(x, torch.tensor([30]))
            after = self.model(x, torch.tensor([70]))
        torch.testing.assert_close(before, after, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
