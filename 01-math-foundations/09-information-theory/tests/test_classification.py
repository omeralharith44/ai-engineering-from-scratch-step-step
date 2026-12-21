import math
import unittest

from classification import log_softmax, loss_and_gradient, mean_nll, perplexity, target
from information import bits, cross_entropy, entropy
from main import TOKENS


class ClassificationTests(unittest.TestCase):
    def test_probability_sum(self):
        for scores in ([0], [2, 1, 0.1], [1000, -1000], [-8000, -8000]):
            self.assertAlmostEqual(math.fsum(map(math.exp, log_softmax(scores))), 1)

    def test_shift_invariance(self):
        original = log_softmax([5, 2, 0.5])
        shifted = log_softmax([10005, 10002, 10000.5])
        self.assertEqual(original, shifted)

    def test_repeated_maximum(self):
        self.assertEqual(log_softmax([1e20, 1e20]), (-math.log(2),) * 2)

    def test_underflow_keeps_finite_loss(self):
        scores = [1000, -1000]
        self.assertEqual(math.exp(log_softmax(scores)[1]), 0)
        self.assertEqual(loss_and_gradient([0, 1], scores), (2000, (1, -1)))

    def test_tiny_loss_retained(self):
        loss, _ = loss_and_gradient([1, 0], [40, 0])
        self.assertGreater(loss, 0)
        self.assertAlmostEqual(loss / math.exp(-40), 1)

    def test_invalid_scores(self):
        for bad in ([], [math.nan], [0, math.inf], [-math.inf, 1]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                log_softmax(bad)

    def test_target(self):
        self.assertEqual(target(2, 4), (0, 0, 1, 0))
        self.assertEqual(target(2, 4, 0.1), (0.025, 0.025, 0.925, 0.025))
        self.assertEqual(target(2, 4, 1), (0.25,) * 4)
        self.assertGreater(entropy(target(2, 4, 0.1)), entropy(target(2, 4)))

    def test_invalid_targets(self):
        for args in (
            (-1, 3),
            (3, 3),
            (0, 0),
            (True, 2),
            (0, 2, -0.1),
            (0, 2, 1.1),
            (1, 2, math.nan),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                target(*args)
        for bad in ([1], [0.2, 0.2], [1.1, -0.1]):
            with self.assertRaises(ValueError):
                loss_and_gradient(bad, [0, 1])

    def test_hand_calculated_example(self):
        loss, _ = loss_and_gradient(target(1, 3), [5, 2, 0.5])
        q = math.exp(2) / (math.exp(5) + math.exp(2) + math.exp(0.5))
        self.assertAlmostEqual(loss, -math.log(q))

    def test_smoothing_matches_probability_calculation(self):
        scores = (1, 0.5, 3, 0.2)
        total = math.fsum(map(math.exp, scores))
        q = [math.exp(s) / total for s in scores]
        for eps in (0, 0.05, 0.1, 0.2, 1):
            p = target(2, 4, eps)
            self.assertAlmostEqual(loss_and_gradient(p, scores)[0], cross_entropy(p, q))

    def test_finite_difference_gradient(self):
        h = 1e-5
        for eps in (0, 0.1):
            p = target(1, 3, eps)
            scores = [5, 2, 0.5]
            _, gradient = loss_and_gradient(p, scores)
            self.assertAlmostEqual(math.fsum(gradient), 0)
            for i, analytic in enumerate(gradient):
                high, low = scores.copy(), scores.copy()
                high[i] += h
                low[i] -= h
                numerical = (
                    loss_and_gradient(p, high)[0] - loss_and_gradient(p, low)[0]
                ) / (2 * h)
                self.assertAlmostEqual(analytic, numerical, places=9)


class TokenTests(unittest.TestCase):
    def test_sequence_likelihood(self):
        self.assertAlmostEqual(mean_nll(TOKENS), -math.log(0.75 * 0.5) / 2)
        self.assertAlmostEqual(perplexity(TOKENS), 1 / math.sqrt(0.75 * 0.5))

    def test_nll_matches_average_cross_entropy(self):
        costs = [loss_and_gradient(target(y, len(z)), z)[0] for y, z in TOKENS]
        self.assertAlmostEqual(mean_nll(TOKENS), sum(costs) / len(costs))

    def test_uniform_baseline(self):
        for k in (1, 2, 3, 50):
            tokens = [(0, [0] * k), (k - 1, [2] * k)]
            self.assertAlmostEqual(perplexity(tokens), k)

    def test_units(self):
        self.assertAlmostEqual(perplexity(TOKENS), 2 ** bits(mean_nll(TOKENS)))

    def test_can_exceed_vocabulary_size(self):
        self.assertGreater(perplexity([(1, [3, 0])]), 2)

    def test_report_log_loss_if_perplexity_overflows(self):
        tokens = [(1, [1000, -1000])]
        self.assertEqual(mean_nll(tokens), 2000)
        self.assertEqual(perplexity(tokens), math.inf)

    def test_invalid_sequences(self):
        for bad in (
            [],
            [(0, [])],
            [(-1, [1])],
            [(True, [1, 2])],
            [(1, [1])],
            [(0, [0]), (0, [0, 0])],
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                perplexity(bad)
