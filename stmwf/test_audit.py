import unittest
from audit import check_partition


class PartitionTests(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(check_partition([2, 0], [1], 3), {"train": 2, "test": 1})

    def test_overlap_duplicate_missing_empty_and_wrong_type(self):
        for train, test in (([0], [0, 1]), ([0, 0], [1]), ([0], [1, 1]),
                            ([0], [2]), ([], [0, 1]), ([0, 1], []),
                            ([False], [1]), ([0.0], [1]), ([-1], [1])):
            with self.subTest(train=train, test=test), self.assertRaises(ValueError):
                check_partition(train, test, 2)

    def test_missing_row(self):
        with self.assertRaisesRegex(ValueError, "missing"):
            check_partition([0], [2], 3)
