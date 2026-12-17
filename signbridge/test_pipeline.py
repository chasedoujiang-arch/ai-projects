import unittest
from concurrent.futures import Future
from pathlib import Path

from benchmark import summarize
from pipeline import process_frames


def submit(index):
    result = Future()
    result.set_result({"clip_id": "demo", "processed_frames": index + 1})
    return result


class PipelineTests(unittest.TestCase):
    def test_full_and_short_queues(self):
        for n in (1, 4, 7, 20):
            self.assertEqual(process_frames(range(n), submit, "demo", n), (n, min(4, n)))

    def test_wrong_clip_order_and_length(self):
        for frames, clip, n in (([0], "other", 1), ([1, 0], "demo", 2),
                                ([0], "demo", 2), ([0, 1], "demo", 1)):
            with self.assertRaises(ValueError):
                process_frames(frames, submit, clip, n)

    def test_measurements(self):
        n, faster, gain = summarize(Path(__file__).with_name("benchmark.csv"))
        self.assertEqual((n, faster), (14, 14))
        self.assertAlmostEqual(gain, 0.06241316832709637)
