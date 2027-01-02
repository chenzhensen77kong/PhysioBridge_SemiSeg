import unittest

import numpy as np

from physiobridge.metrics import event_counts, macro_f1


class EventMetricsTest(unittest.TestCase):
    def test_fragmentation_changes_event_score_at_equal_sample_overlap(self):
        ref = np.full(120, 2)
        contiguous = ref.copy()
        contiguous[:4] = contiguous[-4:] = 0
        fragmented = ref.copy()
        fragmented[40:44] = fragmented[84:88] = 0
        np.testing.assert_array_equal(event_counts(ref, contiguous)[1], [1, 0, 0])
        np.testing.assert_array_equal(event_counts(ref, fragmented)[1], [0, 3, 1])

    def test_iou_threshold_and_class_changes(self):
        # First event reaches 0.5. The second covers only a third of its target.
        counts = event_counts([1, 1, 2, 2, 2], [0, 1, 2, 0, 0])
        np.testing.assert_array_equal(counts, [[1, 0, 0], [0, 1, 1]])
        self.assertEqual(counts.dtype, np.int64)
        self.assertEqual(macro_f1(counts), 0.5)

    def test_wrong_class_never_matches(self):
        counts = event_counts([2, 2], [1, 1])
        np.testing.assert_array_equal(counts, [[0, 1, 0], [0, 0, 1]])
        self.assertEqual(macro_f1(counts), 0.0)

    def test_mask_splits_runs_and_ignores_excluded_labels(self):
        counts = event_counts([1, 1, 1], [1, -1, 1], valid=[True, False, True])
        np.testing.assert_array_equal(counts, [[2, 0, 0], [0, 0, 0]])
        self.assertTrue(np.isnan(macro_f1(counts)))

    def test_pool_counts_before_class_average(self):
        first = event_counts([1, 0, 1], [1, 0, 0])
        second = event_counts([2], [2])
        self.assertAlmostEqual(macro_f1(first + second), (2 / 3 + 1) / 2)
        self.assertTrue(np.isnan(macro_f1(event_counts([0], [0]))))

    def test_input_validation(self):
        with self.assertRaises(ValueError):
            event_counts([1], [1, 2])
        with self.assertRaises(ValueError):
            event_counts([0], [-1])
        with self.assertRaises(ValueError):
            event_counts([0], [0], valid=[2])
        with self.assertRaises(ValueError):
            macro_f1([[1, -1, 0], [1, 0, 0]])


if __name__ == "__main__":
    unittest.main()
