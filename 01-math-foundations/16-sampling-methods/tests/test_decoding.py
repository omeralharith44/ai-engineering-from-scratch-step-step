import math
import unittest
from collections import Counter
from random import Random

from decoding import (
    LOGITS,
    categorical,
    distribution,
    gumbel_noise,
    relaxed,
    reparameterize,
    soft_gradient,
)
from main import sequences, strategies


class TokenTests(unittest.TestCase):
    def test_exact_boundary(self):
        self.assertEqual(categorical([0, 1, 1, 0], 0.0), 1)
        self.assertEqual(categorical([0, 1, 1, 0], 0.5), 2)
        self.assertEqual(categorical([0, 1, 1, 0], math.nextafter(1.0, 0.0)), 2)

    def test_bad_weights(self):
        for weights in ([], [0, 0], [1, -1], [math.inf, 1]):
            with self.assertRaises(ValueError):
                categorical(weights, 0.4)

    def test_bad_uniform(self):
        for u in (-0.01, 1, math.nan):
            with self.assertRaises(ValueError):
                categorical([1], u)

    def test_ordinary_softmax(self):
        p = distribution([math.log(2), 0, 0])
        self.assertEqual(p, (0.5, 0.25, 0.25))

    def test_shift(self):
        self.assertEqual(distribution([-1, 0, 8]), distribution([999, 1000, 1008]))

    def test_cold_extreme(self):
        self.assertEqual(distribution([1000, 1001], temperature=1e-310), (0, 1))

    def test_temperature(self):
        self.assertGreater(
            distribution(LOGITS, temperature=0.5)[0], distribution(LOGITS)[0]
        )
        self.assertLess(distribution(LOGITS, temperature=2)[0], distribution(LOGITS)[0])

    def test_tie_policy(self):
        self.assertEqual(distribution([3, 4, 4], temperature=0), (0, 1, 0))
        self.assertEqual(distribution([3, 4, 4], k=1), (0, 1, 0))

    def test_top_k_original_ids(self):
        p = distribution([1, 3, 0, 4], k=2)
        self.assertEqual((p[0], p[2]), (0, 0))
        self.assertAlmostEqual(p[3] / p[1], math.e)

    def test_top_p_includes_crossing(self):
        p = distribution([0] * 4, p=0.51)
        self.assertEqual(p, (1 / 3, 1 / 3, 1 / 3, 0))
        self.assertEqual(distribution([0] * 4, p=0.5), (0.5, 0.5, 0, 0))

    def test_top_p_adapts(self):
        self.assertEqual(distribution([5, 0, 0], p=0.9), (1, 0, 0))
        self.assertEqual(sum(x > 0 for x in distribution(LOGITS, p=0.9)), 5)

    def test_combined_filters(self):
        self.assertEqual(distribution([0] * 4, k=2, p=0.5), (1, 0, 0, 0))

    def test_draw_mapping(self):
        self.assertEqual(
            [categorical(p, 0.81) for p in strategies().values()], [0, 2, 1, 2]
        )

    def test_invalid_inputs(self):
        for cfg in (
            {"p": 0},
            {"p": 1.1},
            {"k": 0},
            {"k": True},
            {"k": 11},
            {"temperature": -0.1},
            {"temperature": math.inf},
        ):
            with self.assertRaises(ValueError):
                distribution(LOGITS, **cfg)
        for v in ([], [1, math.nan]):
            with self.assertRaises(ValueError):
                distribution(v)

    def test_sequence_lengths(self):
        for label, p in strategies().items():
            runs = sequences(p)
            self.assertEqual(len(runs), 5)
            self.assertTrue(all(len(run) == 20 for run in runs))
            self.assertTrue(all(p[i] > 0 for run in runs for i in run))
            self.assertEqual(len(set(runs)), 1 if label == "Greedy" else 5)


class GradientTests(unittest.TestCase):
    def test_log_variance(self):
        self.assertEqual(reparameterize(2, math.log(4), -0.5), (1.0, 1.0, -0.5))

    def test_pathwise_finite_difference(self):
        h = 1e-5

        def f(v):
            return reparameterize(3, v, 0.6)[0]

        numerical = (f(0.7 + h) - f(0.7 - h)) / (2 * h)
        self.assertAlmostEqual(numerical, reparameterize(3, 0.7, 0.6)[2], places=8)

    def test_categorical_frequency(self):
        rng = Random(48)
        counts = Counter()
        for _ in range(8000):
            hard, _ = relaxed(
                [math.log(3), 0], [gumbel_noise(rng) for _ in range(2)], 0.5
            )
            counts[hard.index(1.0)] += 1
        self.assertAlmostEqual(counts[0] / 8000, 0.75, delta=0.025)

    def test_shared_noise(self):
        noise = (0.8, -0.5, 0.6)
        hard, soft = relaxed((1, 2, 0), noise, 0.9)
        other, cold = relaxed((1, 2, 0), noise, 0.1)
        self.assertEqual(hard, other)
        self.assertGreater(max(cold), max(soft))

    def test_relaxed_derivative(self):
        logits = [0.3, 0.4, -0.1]
        noise = (0.1, 0.2, -0.3)
        reward = (3, 1, 0)

        def score():
            soft = relaxed(logits, noise, 0.72)[1]
            return math.fsum(v * r for v, r in zip(soft, reward, strict=True))

        derivative = soft_gradient(relaxed(logits, noise, 0.72)[1], reward, 0.72)
        h = 1e-5
        for i, value in enumerate(logits):
            logits[i] = value + h
            high = score()
            logits[i] = value - h
            low = score()
            logits[i] = value
            self.assertAlmostEqual((high - low) / (2 * h), derivative[i], places=8)
        self.assertAlmostEqual(sum(derivative), 0.0)

    def test_invalid_relaxation(self):
        with self.assertRaises(ValueError):
            relaxed([1], [1], 0)
        with self.assertRaises(ValueError):
            relaxed([1, 2], [1], 1)
        with self.assertRaises(ValueError):
            soft_gradient((0.4, 0.7), (1, 1), 1)
