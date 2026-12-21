"""Values, mathematical properties, numerical edge cases and search behavior."""

import math
import random
import sys
import unittest

from distances import (
    Mahalanobis,
    cosine,
    cosine_distance,
    covariance,
    difference,
    distance,
    dot,
    norm,
    top_k,
    unit,
)
from main import ARCHIVE, BASELINE, QUERY, measures, penalties


class NormTests(unittest.TestCase):
    def test_reference_pair(self):
        a, b = (1, 2, 3), (4, 0, 6)
        self.assertEqual(difference(a, b), (-3, 2, -3))
        self.assertEqual(distance(a, b, 1), 8)
        self.assertAlmostEqual(distance(a, b, 2), math.sqrt(22))
        self.assertAlmostEqual(distance(a, b, 3), 62 ** (1 / 3))
        self.assertEqual(distance(a, b, math.inf), 3)

    def test_zero(self):
        for p in (1, 1.5, 2, 10, math.inf):
            self.assertEqual(norm((0, 0), p), 0)

    def test_absolute_scaling(self):
        for p in (1, 1.5, 2, 3, math.inf):
            self.assertAlmostEqual(norm((-6, 8), p), 2 * norm((3, -4), p))

    def test_ordering(self):
        rng = random.Random(37)
        for n in range(1, 101):
            x = tuple(rng.uniform(-100, 100) for _ in range(n))
            self.assertLessEqual(norm(x, math.inf), norm(x))
            self.assertLessEqual(norm(x), norm(x, 1))

    def test_triangle(self):
        a, b, c = (1, 2), (3, 0), (7, 8)
        for p in (1, 1.5, 2, 4, math.inf):
            self.assertLessEqual(
                distance(a, c, p), distance(a, b, p) + distance(b, c, p)
            )

    def test_invalid_order(self):
        for p in (0, 0.5, -1, math.nan, -math.inf, True):
            with self.assertRaises(ValueError):
                norm((1,), p)

    def test_bad_vectors(self):
        for a in ((), (0, math.nan), (math.inf,), (-math.inf,)):
            with self.assertRaises(ValueError):
                norm(a)

    def test_mismatched_lengths(self):
        for fn in (difference, distance, dot, cosine):
            with self.assertRaises(ValueError):
                fn((1, 2), (3,))

    def test_large_power(self):
        self.assertTrue(math.isclose(norm((1e200, 1e200), 100), 1e200 * 2**0.01))
        self.assertTrue(math.isclose(norm((3e-250, 4e-250)), 5e-250, abs_tol=0))

    def test_dot_vs_cosine(self):
        a, b = (3, 4), (12, 16)
        self.assertEqual(dot(a, b), 100)
        self.assertAlmostEqual(cosine(a, b), 1)
        self.assertEqual(distance(a, b), 15)
        self.assertEqual(cosine_distance(a, b), 0)

    def test_short_orthogonal_vectors(self):
        a, b = (0.1, 0), (0, 0.1)
        self.assertAlmostEqual(cosine(a, b), 0)
        self.assertLess(distance(a, b), 0.5)

    def test_opposite(self):
        self.assertEqual(cosine((1, 0), (-1, 0)), -1)
        self.assertAlmostEqual(cosine_distance((1, 0), (-1, 0)), 2)

    def test_unit_extreme(self):
        big = sys.float_info.max
        for value in (big, math.ulp(0.0)):
            self.assertAlmostEqual(norm(unit((value, value))), 1)

    def test_no_direction(self):
        for fn in (cosine_distance, cosine):
            with self.assertRaises(ValueError):
                fn((0, 0), (1, 2))

    def test_near_parallel(self):
        value = cosine_distance((1.0, 0.0), (1.0, 1e-12))
        self.assertTrue(math.isclose(value, 5e-25, rel_tol=1e-12, abs_tol=0))

    def test_cosine_triangle_violation(self):
        a, b, c = (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)
        self.assertGreater(
            cosine_distance(a, c), cosine_distance(a, b) + cosine_distance(b, c)
        )

    def test_unit_identity(self):
        for x in ARCHIVE.values():
            delta = distance(unit(x), unit(QUERY))
            self.assertAlmostEqual(delta**2, 2 - 2 * cosine(x, QUERY))


class CorrelationTests(unittest.TestCase):
    def test_baseline(self):
        self.assertEqual(covariance(BASELINE), ((40 / 3, 32 / 3), (32 / 3, 40 / 3)))

    def test_identity(self):
        metric = Mahalanobis(((1, 0), (0, 1)))
        self.assertEqual(metric((1, 0), (4, 4)), 5)

    def test_scaled_features(self):
        metric = Mahalanobis(((4, 0), (0, 9)))
        self.assertAlmostEqual(metric((2, 3), (0, 0)), math.sqrt(2))

    def test_correlated_axis(self):
        metric = Mahalanobis(covariance(BASELINE))
        self.assertAlmostEqual(metric((0, 0), (8, 8)), math.sqrt(128 / 24))
        self.assertAlmostEqual(metric((0, 0), (8, -8)), math.sqrt(128 / (8 / 3)))

    def test_whitening_equivalence(self):
        metric = Mahalanobis(covariance(BASELINE))
        for x in ARCHIVE.values():
            self.assertAlmostEqual(
                metric(x, QUERY), distance(metric.whiten(x), metric.whiten(QUERY))
            )

    def test_degenerate_covariance(self):
        for s in (
            (),
            ((1, 0),),
            ((1, 1), (0, 1)),
            ((1, 2), (2, 1)),
            ((0,),),
            ((2, 2), (2, 2)),
        ):
            with self.assertRaises(ValueError):
                Mahalanobis(s)

    def test_bad_baselines(self):
        for rows in ((), ((2.0,),), ((1.0,), (2.0, 3.0))):
            with self.assertRaises(ValueError):
                covariance(rows)

    def test_mismatched_metric(self):
        with self.assertRaises(ValueError):
            Mahalanobis(((2.0,),))((1, 2), (3, 4))

    def test_unit_change(self):
        rows = tuple((x, y / 1000) for x, y in BASELINE)
        metric = Mahalanobis(covariance(rows))
        first = Mahalanobis(covariance(BASELINE))
        self.assertAlmostEqual(
            first(QUERY, ARCHIVE["E"]), metric((30, 0.040), (37, 0.033))
        )


class RetrievalTests(unittest.TestCase):
    def test_distinct_winners(self):
        results = {
            name: top_k(QUERY, ARCHIVE, fn, 1, maximize=high)[0][0]
            for name, (fn, high) in measures().items()
        }
        self.assertEqual(
            results,
            dict(L1="A", L2="B", Linf="E", Cosine="C", Mahalanobis="D", Dot="F"),
        )

    def test_stable_tie(self):
        data = {"Z": (1.0,), "A": (-1.0,)}
        self.assertEqual(top_k((0.0,), data, distance, 1), [("A", 1.0)])

    def test_exclude_only_the_matching_id(self):
        data = {"self": (1.0,), "copy": (1.0,), "other": (2.0,)}
        self.assertEqual(
            top_k((1.0,), data, distance, 1, exclude="self"), [("copy", 0.0)]
        )

    def test_invalid_k(self):
        for k in (0, 7, True, 1.5):
            with self.assertRaises(ValueError):
                top_k(QUERY, ARCHIVE, distance, k)
        with self.assertRaises(ValueError):
            top_k(QUERY, {}, distance, 1)

    def test_guard_score(self):
        with self.assertRaises(ValueError):
            top_k(QUERY, ARCHIVE, lambda a, b: math.nan, 1)

    def test_unit_top_k(self):
        data = {k: unit(row) for k, row in ARCHIVE.items()}
        for score, maximize in (
            (dot, True),
            (cosine_distance, False),
            (distance, False),
        ):
            order = top_k(unit(QUERY), data, score, len(data), maximize=maximize)
            self.assertEqual("".join(k for k, _ in order), "CDBAEF")

    def test_penalty_formulas(self):
        sparse, smooth = penalties((3.0, 0.5, -1.0, -3.0), 1.0)
        self.assertEqual(sparse, (2.0, 0.0, 0.0, -2.0))
        self.assertEqual(smooth, (1.5, 0.25, -0.5, -1.5))

    def test_penalty_strength(self):
        self.assertEqual(penalties((1.0,), 0), ((1.0,), (1.0,)))
        with self.assertRaises(ValueError):
            penalties((1.0,), -1)
