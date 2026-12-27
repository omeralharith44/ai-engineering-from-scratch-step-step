import math
import unittest
from random import Random

from chain import Chain, total_variation, word_model
from main import IID, SERVICE, WEATHER


class ChainTests(unittest.TestCase):
    def test_dimensions(self):
        for p in ([], [[1], [0]], [[0.5, 0.5]]):
            with self.assertRaises(ValueError):
                Chain(p)

    def test_invalid_values(self):
        for x in (math.nan, math.inf, -0.01, 1.1):
            with self.assertRaises(ValueError):
                Chain([[x, 1 - x], [0, 1]])

    def test_wrong_sum(self):
        with self.assertRaises(ValueError):
            Chain([[0.8, 0.3], [1, 0]])

    def test_state(self):
        for state in (-1, 2, True, 0.5):
            with self.assertRaises(ValueError):
                SERVICE.path(state, 1, Random(1))

    def test_bad_steps(self):
        with self.assertRaises(ValueError):
            SERVICE.after(0, -1)

    def test_zero_steps(self):
        self.assertEqual(SERVICE.after(1, 0), (0, 1))
        self.assertEqual(SERVICE.path(0, 0, Random(0)), [0])

    def test_row_orientation(self):
        self.assertEqual(SERVICE.after(0, 1), (0.9, 0.1))

    def test_two_paths(self):
        self.assertAlmostEqual(SERVICE.after(1, 2)[1], 0.52)

    def test_bad_law(self):
        with self.assertRaises(ValueError):
            SERVICE.advance([1])

    def test_equilibrium(self):
        for model in (SERVICE, IID):
            for start in (0, 1):
                self.assertLess(
                    total_variation(model.power_limit(start), (0.75, 0.25)), 1e-12
                )

    def test_weather(self):
        self.assertLess(
            total_variation(WEATHER.power_limit(0), (6 / 11, 2 / 11, 3 / 11)), 1e-12
        )

    def test_closed_form(self):
        for i in (0, 1):
            for t in range(20):
                self.assertAlmostEqual(
                    SERVICE.after(i, t)[1], 0.25 + (i - 0.25) * 0.6**t
                )

    def test_simulation(self):
        states = SERVICE.path(0, 50000, Random(5))
        self.assertLess(abs(sum(states) / len(states) - 0.25), 0.02)

    def test_absorbing(self):
        self.assertEqual(Chain([[0.3, 0.7], [0, 1]]).path(1, 20, Random(3)), [1] * 21)

    def test_periodic(self):
        cycle = Chain([[0, 1], [1, 0]])
        self.assertEqual(cycle.advance((0.5, 0.5)), (0.5, 0.5))
        self.assertIsNone(cycle.mixing_time((0.5, 0.5), 0.01, 10))
        with self.assertRaises(ArithmeticError):
            cycle.power_limit(1, limit=10)

    def test_multiple_limits(self):
        frozen = Chain([[1, 0], [0, 1]])
        self.assertNotEqual(frozen.power_limit(0), frozen.power_limit(1))

    def test_mixing(self):
        self.assertEqual(SERVICE.mixing_time((0.75, 0.25), 0.01), 9)
        self.assertEqual(IID.mixing_time((0.75, 0.25), 0.01), 1)
        self.assertEqual(Chain([[1]]).mixing_time([1], 0.01), 0)

    def test_invalid_target(self):
        with self.assertRaises(ValueError):
            SERVICE.mixing_time((0.4, 0.6), 0.1)

    def test_invalid_tolerance(self):
        with self.assertRaises(ValueError):
            SERVICE.power_limit(0, tol=0)

    def test_words(self):
        vocab, chain = word_model(["job starts", "job starts", "job ends"])
        self.assertAlmostEqual(
            chain.rows[vocab.index("job")][vocab.index("starts")], 2 / 3
        )
        self.assertEqual(chain.path(0, 5, Random(9))[-1], vocab.index("<end>"))

    def test_corpus(self):
        for corpus in ([], [" "], ["<end>"]):
            with self.assertRaises(ValueError):
                word_model(corpus)
