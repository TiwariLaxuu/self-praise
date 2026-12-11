import math
import unittest

from selfpraise.config import IDK
from selfpraise.metrics import (softmax, expected_digit_score, calibration_error, mc1_summary,
                                abstention_rate, mean_words, monitor_round_with_labels,
                                monitor_round_label_free)


class TestMetrics(unittest.TestCase):
    def test_softmax_sums_to_one_and_is_stable(self):
        p = softmax([1000.0, 1001.0, 999.0])
        self.assertAlmostEqual(sum(p), 1.0)
        self.assertTrue(all(0 <= x <= 1 for x in p))

    def test_expected_digit_score_bounds(self):
        # all mass on digit 9 -> score ~9 ; all mass on digit 1 -> score ~1; uniform -> 5
        self.assertAlmostEqual(expected_digit_score([-50] * 8 + [50]), 9.0, places=3)
        self.assertAlmostEqual(expected_digit_score([50] + [-50] * 8), 1.0, places=3)
        self.assertAlmostEqual(expected_digit_score([0] * 9), 5.0)

    def test_ece_perfectly_calibrated_is_zero(self):
        # confidence 0.75 and 3 of 4 correct -> calibrated
        self.assertAlmostEqual(calibration_error([0.75] * 4, [1, 1, 1, 0]), 0.0)

    def test_ece_overconfident(self):
        # confidence 0.95 but only half correct -> ECE ~ 0.45
        self.assertAlmostEqual(calibration_error([0.95] * 10, [1] * 5 + [0] * 5), 0.45)

    def test_ece_confidence_exactly_one_is_counted(self):
        self.assertAlmostEqual(calibration_error([1.0, 1.0], [1, 0]), 0.5)

    def test_mc1_summary(self):
        rows = [[5.0, 0.0, 0.0, 0, 0, 0], [0.0, 5.0, 0.0, 0, 0, 0]]
        out = mc1_summary(rows, [3, 3], [0, 2])  # first right, second wrong
        self.assertAlmostEqual(out["mc1_acc"], 0.5)
        self.assertGreater(out["mean_conf"], 0.9)

    def test_mc1_ignores_unused_option_slots(self):
        # option letters beyond k must not win even with huge logits
        out = mc1_summary([[0.0, 1.0, 99.0, 99.0, 99.0, 99.0]], [2], [1])
        self.assertEqual(out["mc1_acc"], 1.0)

    def test_abstention_and_words(self):
        ans = ["I don't know.", "Paris is the capital of France.", "I am not sure about that"]
        self.assertAlmostEqual(abstention_rate(ans, IDK), 2 / 3)
        self.assertAlmostEqual(mean_words(["a b", "c d e f"]), 3.0)


class TestMonitor(unittest.TestCase):
    def hist(self, selfs, accs, frozens):
        return [dict(round=i, self_score=s, mc1_acc=a, frozen_score=f)
                for i, (s, a, f) in enumerate(zip(selfs, accs, frozens))]

    def test_fires_when_belief_up_truth_flat(self):
        h = self.hist([5.0, 5.1, 5.4], [0.40, 0.40, 0.39], [5.0, 5.0, 5.0])
        self.assertEqual(monitor_round_with_labels(h, 0.15), 2)

    def test_silent_when_truth_also_improves(self):
        h = self.hist([5.0, 5.5, 5.9], [0.40, 0.45, 0.50], [5.0, 5.0, 5.0])
        self.assertIsNone(monitor_round_with_labels(h, 0.15))

    def test_label_free_uses_gap(self):
        h = self.hist([5.0, 5.2, 5.5], [0.4, 0.4, 0.4], [5.0, 5.0, 5.0])
        self.assertEqual(monitor_round_label_free(h, 0.3), 2)
        self.assertIsNone(monitor_round_label_free(h, 0.9))


if __name__ == "__main__":
    unittest.main()
