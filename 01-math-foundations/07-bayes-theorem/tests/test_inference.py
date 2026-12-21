"""Check Bayes' rule against frequencies and verify distribution updates."""

import math
import random
import unittest

from inference import BetaRate, bayes, compare_rates, mle
from main import BATCHES


class EvidenceTests(unittest.TestCase):
    def test_slow_denominator(self):
        update = bayes(20 / 100, 10 / 20, 4 / 80)
        self.assertAlmostEqual(update.joint, 10 / 100)
        self.assertAlmostEqual(update.alternative, 4 / 100)
        self.assertAlmostEqual(update.evidence, 14 / 100)
        self.assertAlmostEqual(update.posterior, 10 / 14)

    def test_fast_denominator(self):
        self.assertAlmostEqual(bayes(0.20, 0.50, 0.95).posterior, 10 / 86)

    def test_grouped_posteriors_recover_prior(self):
        slow = bayes(0.2, 0.5, 0.05)
        fast = bayes(0.2, 0.5, 0.95)
        self.assertAlmostEqual(
            slow.evidence * slow.posterior + fast.evidence * fast.posterior, 0.2
        )

    def test_no_information(self):
        self.assertAlmostEqual(bayes(0.38, 0.7, 0.7).posterior, 0.38)

    def test_exact_boundaries(self):
        self.assertEqual(bayes(0, 1, 1).posterior, 0)
        self.assertEqual(bayes(1, 1, 1).posterior, 1)
        self.assertEqual(bayes(0.1, 0.55, 0).posterior, 1)
        self.assertEqual(bayes(0.1, 0, 0.55).posterior, 0)

    def test_impossible_evidence(self):
        for args in ((0.2, 0, 0), (1, 0, 1), (0, 1, 0)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                bayes(*args)

    def test_invalid_probabilities(self):
        for args in ((-0.1, 0, 1), (0.5, 1.2, 0), (0.5, 1, math.nan), (math.inf, 1, 0)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                bayes(*args)

    def test_two_conditionally_independent_alarms(self):
        first = bayes(0.0001, 0.99, 0.01)
        self.assertAlmostEqual(first.posterior, 99 / (99 + 9999))
        second = bayes(first.posterior, 0.99, 0.01)
        self.assertAlmostEqual(second.posterior, 0.495)
        self.assertAlmostEqual(
            second.posterior, bayes(0.0001, 0.99**2, 0.01**2).posterior
        )

    def test_duplicate_alarm_is_uninformative(self):
        prior = bayes(0.0001, 0.99, 0.01).posterior
        self.assertAlmostEqual(bayes(prior, 1, 1).posterior, prior)


class RateTests(unittest.TestCase):
    def test_estimates_are_distinct(self):
        posterior = BetaRate(2, 2).update(7, 3)
        self.assertEqual(mle(7, 3), 0.7)
        self.assertEqual(posterior, BetaRate(9, 5))
        self.assertAlmostEqual(posterior.mode, 8 / 12)
        self.assertAlmostEqual(posterior.mean, 9 / 14)
        self.assertAlmostEqual(BetaRate(10, 10).update(7, 3).mode, 16 / 28)

    def test_batch_and_reverse_order(self):
        for sequence in (BATCHES, reversed(BATCHES)):
            state = BetaRate()
            for s, f in sequence:
                state = state.update(s, f)
            self.assertEqual(state, BetaRate().update(21, 19))
            self.assertAlmostEqual(state.mean, 22 / 42)

    def test_uniform_standard_deviation(self):
        self.assertAlmostEqual(BetaRate().sd, 1 / math.sqrt(12))

    def test_concentration_at_same_mean(self):
        self.assertEqual(BetaRate(10, 10).mean, BetaRate().mean)
        self.assertLess(BetaRate(10, 10).sd, BetaRate().sd)

    def test_empty_batch(self):
        state = BetaRate(3, 7)
        self.assertEqual(state.update(0, 0), state)
        with self.assertRaises(ValueError):
            mle(0, 0)

    def test_boundary_and_nonunique_modes(self):
        self.assertEqual(BetaRate(1, 5).mode, 0)
        self.assertEqual(BetaRate(5, 1).mode, 1)
        for state in (BetaRate(), BetaRate(0.5, 0.5)):
            with self.assertRaises(ValueError):
                _ = state.mode

    def test_invalid_shapes(self):
        for a, b in ((0, 1), (1, -2), (math.nan, 1), (1, math.inf)):
            with self.assertRaises(ValueError):
                BetaRate(a, b)

    def test_invalid_observations(self):
        for s, f in ((-1, 0), (1, -1), (1, 0.25), (True, 0)):
            with self.assertRaises(ValueError):
                BetaRate().update(s, f)
            with self.assertRaises(ValueError):
                mle(s, f)

    def test_seed_is_local_and_reproducible(self):
        before = random.getstate()
        args = (BetaRate(2, 3), BetaRate(4, 5), 100, 9)
        self.assertEqual(compare_rates(*args), compare_rates(*args))
        self.assertEqual(random.getstate(), before)

    def test_uniform_baseline_has_known_comparison(self):
        # For A uniform, P(A < b) = b. Thus P(B > A) = E[B].
        result = compare_rates(BetaRate(), BetaRate(3, 1), 20000, 42)
        self.assertAlmostEqual(result.probability_b_higher, 0.75, delta=0.015)
        self.assertLess(result.lower_lift, result.median_lift)
        self.assertLess(result.median_lift, result.upper_lift)
        self.assertGreater(result.monte_carlo_se, 0)

    def test_reject_empty_simulation(self):
        with self.assertRaises(ValueError):
            compare_rates(BetaRate(), BetaRate(), 0, 42)
