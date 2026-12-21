"""Numerical stability and hand-derived scoring identities."""

import math
import unittest

from main import COURSE_LOGITS, LOGITS
from scoring import cross_entropy, log_softmax, most_likely, softmax


class ScoreTests(unittest.TestCase):
    def test_known_weights(self):
        result = softmax([math.log(6), math.log(3), 0])
        for actual, expected in zip(result, (0.6, 0.3, 0.1), strict=True):
            self.assertAlmostEqual(actual, expected)
        self.assertAlmostEqual(math.fsum(result), 1)

    def test_shift_invariance(self):
        self.assertEqual(softmax(LOGITS), softmax([2, 1, 0]))
        self.assertEqual(log_softmax(LOGITS), log_softmax([-1, -2, -3]))

    def test_tied_scores_with_huge_offset(self):
        self.assertEqual(softmax([1e20, 1e20]), [0.5, 0.5])
        self.assertAlmostEqual(cross_entropy([1e20, 1e20], 1), math.log(2))

    def test_loss_despite_underflow(self):
        self.assertEqual(softmax([0, -1000])[1], 0.0)
        self.assertEqual(cross_entropy([0, -1000], 1), 1000)

    def test_small_winner_loss(self):
        self.assertGreater(cross_entropy([0, -50], 0), 0)

    def test_single_class(self):
        self.assertEqual(softmax([-400]), [1])
        self.assertEqual(cross_entropy([-400], 0), 0)

    def test_course_loss(self):
        self.assertAlmostEqual(cross_entropy(COURSE_LOGITS, 3), 0.4208811996807119)

    def test_invalid_logits_and_targets(self):
        for logits in ([], [0, math.inf], [math.nan]):
            with self.assertRaises(ValueError):
                softmax(logits)
        for target in (-1, 3):
            with self.assertRaises(ValueError):
                cross_entropy(LOGITS, target)

    def test_gradient_by_central_difference(self):
        h = 1e-5
        for i, p in enumerate(softmax([2, 1, 0])):
            scores = [2, 1, 0]
            scores[i] += h
            plus = cross_entropy(scores, 1)
            scores[i] -= 2 * h
            minus = cross_entropy(scores, 1)
            self.assertAlmostEqual((plus - minus) / (2 * h), p - int(i == 1))

    def test_50_token_example(self):
        result = most_likely([[math.log(0.01)] * 50])
        self.assertAlmostEqual(result.log_probability, 50 * math.log(0.01))
        self.assertAlmostEqual(result.probability / 1e-100, 1)

    def test_rank_before_exponentiation(self):
        result = most_likely([[-1050], [-460, -460]])
        self.assertEqual(result.index, 1)
        self.assertEqual(result.log_probability, -920)
        self.assertEqual(result.probability, 0)

    def test_impossible_and_tied_candidates(self):
        self.assertEqual(most_likely([[-math.inf], [-1], [-1]]).index, 1)
        self.assertEqual(most_likely([[-math.inf]]).probability, 0)

    def test_invalid_candidates(self):
        for paths in ([], [[]], [[math.nan]], [[0.1]]):
            with self.assertRaises(ValueError):
                most_likely(paths)
