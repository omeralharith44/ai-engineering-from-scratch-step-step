import math
import unittest

from inference import (
    bonferroni,
    chi_squared,
    cohens_d,
    differences,
    from_summary,
    one_sample,
    paired,
    paired_dz,
    welch,
)
from main import CANDIDATE, CONTROL, TARGET, A, B
from tails import chi_tail, t_critical, t_probability


class ProbabilityTests(unittest.TestCase):
    def test_one_degree_has_closed_form(self):
        for t in (1e-10, 0.2, 1, 3, 40):
            self.assertAlmostEqual(
                t_probability(t, 1), 1 - 2 * math.atan(t) / math.pi, places=14
            )

    def test_even_tail(self):
        self.assertEqual(t_probability(0, 11), 1.0)
        self.assertEqual(t_probability(-2.5, 7), t_probability(2.5, 7))

    def test_tiny_tail(self):
        p = t_probability(25, 50)
        self.assertGreater(p, 0.0)
        self.assertLess(p, 1e-20)

    def test_table_value(self):
        self.assertAlmostEqual(t_critical(7), 2.36462425159, places=10)

    def test_inverse_fractional_df(self):
        for level in (0.8, 0.95, 0.995):
            self.assertAlmostEqual(
                t_probability(t_critical(4.7, level), 4.7), 1 - level
            )

    def test_bad_arguments(self):
        for t, df in ((math.nan, 2), (1, 0), (1, math.inf)):
            with self.assertRaises(ValueError):
                t_probability(t, df)
        for level in (0, 1, math.nan):
            with self.assertRaises(ValueError):
                t_critical(2, level)

    def test_chi_small_df(self):
        self.assertAlmostEqual(chi_tail(8, 1), math.erfc(2))
        self.assertAlmostEqual(chi_tail(8, 2), math.exp(-4))
        self.assertAlmostEqual(chi_tail(8, 4), 5 * math.exp(-4))

    def test_chi_zero_and_large(self):
        self.assertEqual(chi_tail(0, 5), 1)
        self.assertGreater(chi_tail(200, 6), 0)

    def test_bad_chi_tail(self):
        for statistic, df in ((-1, 2), (2, 0), (3, 1.1), (math.nan, 4)):
            with self.assertRaises(ValueError):
                chi_tail(statistic, df)


class ContrastTests(unittest.TestCase):
    def test_difference_order(self):
        self.assertEqual(differences(A, B), (-3, -1, -5, 0, -2, 1, -4, -2))

    def test_paired_equals_one_sample(self):
        result = paired(A, B)
        self.assertEqual(result, one_sample(differences(A, B)))
        self.assertEqual(result.estimate, -2)
        self.assertAlmostEqual(result.se, math.sqrt(0.5))
        self.assertAlmostEqual(result.statistic, -math.sqrt(8))
        self.assertAlmostEqual(result.p, 0.0254636, places=7)

    def test_target_is_unresolved(self):
        low, high = paired(A, B).interval()
        self.assertLess(low, TARGET)
        self.assertGreater(high, TARGET)
        self.assertLess(high, 0)

    def test_reversed_contrast(self):
        forward, reverse = paired(A, B), paired(B, A)
        self.assertEqual(forward.p, reverse.p)
        self.assertEqual(forward.statistic, -reverse.statistic)
        self.assertEqual(
            forward.interval(), tuple(-v for v in reversed(reverse.interval()))
        )

    def test_one_sample_interval_for_mean(self):
        result = one_sample(CANDIDATE, 100)
        self.assertEqual(result.estimate, 96)
        self.assertAlmostEqual(sum(result.interval()) / 2, 96)
        self.assertGreater(result.p, 0.05)

    def test_unequal_samples(self):
        test = welch(CONTROL, CANDIDATE)
        self.assertAlmostEqual(test.df, 243 / 49)
        self.assertAlmostEqual(test.se, math.sqrt(3))
        self.assertAlmostEqual(test.statistic, -4 / math.sqrt(3))

    def test_one_group_constant(self):
        test = welch((1, 1), (1, 2, 3))
        self.assertAlmostEqual(test.df, 2)

    def test_effect_sizes(self):
        self.assertAlmostEqual(paired_dz(A, B), -1.0)
        self.assertAlmostEqual(cohens_d(CONTROL, CANDIDATE), -4 / math.sqrt(28 / 5))

    def test_mismatched_pairs(self):
        with self.assertRaises(ValueError):
            paired(A, B[:-1])

    def test_zero_variation(self):
        for function in (welch, paired, paired_dz, cohens_d):
            with self.assertRaises(ValueError):
                function([1, 1], [2, 2])

    def test_bad_standard_error(self):
        for se in (0, -1, math.nan):
            with self.assertRaises(ValueError):
                from_summary(1, se, 4)

    def test_fixed_counts(self):
        result = chi_squared([120, 80], [100, 100])
        self.assertEqual((result.statistic, result.df), (8.0, 1))
        self.assertAlmostEqual(result.p, 0.004677735, places=8)

    def test_count_domain(self):
        for observed, expected in (
            ([1, 2], [1, 0]),
            ([2, -1], [0.5, 0.5]),
            ([1, 2], [2, 2]),
            ([1, 2, 1], [2, 2]),
            ([0.5, 1.5], [1, 1]),
            ([4], [4]),
        ):
            with self.assertRaises(ValueError):
                chi_squared(observed, expected)

    def test_adjusted_probabilities(self):
        self.assertEqual(bonferroni([0.005, 0.6]), (0.01, 1))
        self.assertEqual(bonferroni([0.3]), (0.3,))

    def test_bad_family(self):
        for ps in ([], [-0.1], [1.1], [math.nan]):
            with self.assertRaises(ValueError):
                bonferroni(ps)
