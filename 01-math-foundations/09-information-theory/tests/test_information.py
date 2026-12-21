import math
import unittest

from information import (
    analyze_counts,
    bits,
    cross_entropy,
    entropy,
    kl_divergence,
    surprise,
)
from main import OBSERVED, SIZE


class DistributionTests(unittest.TestCase):
    def test_surprise(self):
        self.assertEqual(surprise(1), 0)
        self.assertEqual(surprise(0), math.inf)
        self.assertAlmostEqual(bits(surprise(0.001)), math.log2(1000))

    def test_independent_costs_add(self):
        self.assertAlmostEqual(surprise(0.25 * 0.5), surprise(0.25) + surprise(0.5))

    def test_invalid_probability(self):
        for value in (-0.01, 1.01, math.inf, math.nan):
            with self.subTest(value=value), self.assertRaises(ValueError):
                surprise(value)

    def test_uniform_entropy(self):
        for k in (1, 2, 6, 26):
            self.assertAlmostEqual(bits(entropy([1 / k] * k)), math.log2(k))

    def test_unequal_frequencies(self):
        self.assertAlmostEqual(bits(entropy([0.99, 0.01])), 0.0807931359)
        self.assertLess(entropy(OBSERVED), entropy([0.5, 0.5]))

    def test_zero_weight_classes(self):
        self.assertEqual(entropy([0, 1]), 0)
        self.assertEqual(cross_entropy([0, 1], [0, 1]), 0)
        self.assertEqual(kl_divergence([0, 1], [0, 1]), 0)

    def test_impossible_observed_event(self):
        self.assertEqual(cross_entropy(OBSERVED, [1, 0]), math.inf)
        self.assertEqual(kl_divergence(OBSERVED, [1, 0]), math.inf)
        self.assertAlmostEqual(kl_divergence([1, 0], OBSERVED), -math.log(0.7))

    def test_invalid_distributions(self):
        for bad in ([], [0, 0], [0.2, 0.3], [1.2, -0.2], [1, math.nan], [math.inf, 0]):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    entropy(bad)
                for metric in (cross_entropy, kl_divergence):
                    with self.assertRaises(ValueError):
                        metric(OBSERVED, bad)
                    with self.assertRaises(ValueError):
                        metric(bad, OBSERVED)

    def test_mismatched_class_counts(self):
        for metric in (cross_entropy, kl_divergence):
            with self.assertRaises(ValueError):
                metric([1], [1, 0])

    def test_loss_of_seven_successes(self):
        for rate in (0.5, 0.7, 0.9):
            likelihood = rate**7 * (1 - rate) ** 3
            ce = cross_entropy(OBSERVED, [rate, 1 - rate])
            self.assertAlmostEqual(ce, -math.log(likelihood) / 10)
        self.assertAlmostEqual(entropy(OBSERVED), 0.610864302055)

    def test_cross_entropy_identity(self):
        p = (0.7, 0.2, 0.1)
        for q in (p, (0.6, 0.25, 0.15), (0.1, 0.1, 0.8)):
            self.assertAlmostEqual(
                cross_entropy(p, q), entropy(p) + kl_divergence(p, q)
            )

    def test_minimum_on_a_grid(self):
        rates = [i / 100 for i in range(101)]
        costs = [cross_entropy(OBSERVED, [r, 1 - r]) for r in rates]
        self.assertEqual(rates[costs.index(min(costs))], 0.7)
        self.assertAlmostEqual(min(costs), entropy(OBSERVED))

    def test_kl_direction(self):
        a, b = [0.9, 0.1], [0.5, 0.5]
        self.assertAlmostEqual(bits(kl_divergence(a, b)), 0.5310044064)
        self.assertAlmostEqual(bits(kl_divergence(b, a)), 0.7369655942)


class ContextTests(unittest.TestCase):
    def test_request_size(self):
        report = analyze_counts(SIZE)
        conditional = -(5 * math.log(5 / 6) + math.log(1 / 6) + 4 * math.log(0.5)) / 10
        self.assertAlmostEqual(report.h_y, entropy(OBSERVED))
        self.assertAlmostEqual(report.y_given_x, conditional)
        self.assertAlmostEqual(
            report.mutual_information, entropy(OBSERVED) - conditional
        )

    def test_chain_rule(self):
        for counts in (SIZE, ((1, 0, 3), (0, 2, 4)), ((8,), (2,))):
            result = analyze_counts(counts)
            self.assertAlmostEqual(result.joint, result.h_x + result.y_given_x)
            self.assertAlmostEqual(
                result.h_y, result.mutual_information + result.y_given_x
            )

    def test_independence(self):
        result = analyze_counts([[2, 6], [1, 3]])
        self.assertAlmostEqual(result.mutual_information, 0)
        self.assertAlmostEqual(result.y_given_x, result.h_y)

    def test_deterministic_mapping(self):
        result = analyze_counts([[3, 0], [0, 7]])
        self.assertEqual(result.y_given_x, 0)
        self.assertAlmostEqual(result.mutual_information, result.h_y)

    def test_mutual_information_is_symmetric(self):
        direct = analyze_counts(SIZE)
        reverse = analyze_counts(tuple(zip(*SIZE, strict=True)))
        self.assertAlmostEqual(direct.mutual_information, reverse.mutual_information)
        self.assertNotAlmostEqual(direct.y_given_x, reverse.y_given_x)

    def test_empty_row_and_column(self):
        result = analyze_counts([[0, 0, 0], [7, 3, 0]])
        self.assertEqual(result.h_x, 0)
        self.assertAlmostEqual(result.y_given_x, entropy(OBSERVED))
        self.assertAlmostEqual(result.mutual_information, 0)

    def test_xor_requires_joint_features(self):
        single = analyze_counts([[1, 1], [1, 1]])
        pair = analyze_counts([[1, 0], [0, 1], [0, 1], [1, 0]])
        self.assertAlmostEqual(single.mutual_information, 0)
        self.assertAlmostEqual(bits(pair.mutual_information), 1)

    def test_invalid_tables(self):
        for counts in ([], [[]], [[0, 0]], [[1], [0, 2]], [[2, -1]], [[0.5]], [[True]]):
            with self.subTest(counts=counts), self.assertRaises(ValueError):
                analyze_counts(counts)
