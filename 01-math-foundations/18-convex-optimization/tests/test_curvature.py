import math
import unittest

from curvature import TIMING, VALLEY, WELLS, Surface, bowl, chord_gap, probe, spectrum
from main import EXPONENTIAL, GALLERY, race, spike
from solvers import minimize, solve_positive


class GeometryTests(unittest.TestCase):
    def test_chord(self):
        self.assertAlmostEqual(
            chord_gap(GALLERY["squares"], (-1, 0), (2, 0), 0.5), -2.25
        )

    def test_endpoints(self):
        for t in [0.0, 1.0]:
            self.assertEqual(chord_gap(WELLS.value, (-1, 2), (1, 0), t), 0)

    def test_direct_counterexample(self):
        self.assertEqual(chord_gap(WELLS.value, (-1, 0), (1, 0), 0.5), 1)

    def test_outside_segment(self):
        for t in (-0.01, 1.1, math.nan):
            with self.assertRaises(ValueError):
                chord_gap(WELLS.value, (0, 0), (1, 0), t)

    def test_gallery(self):
        for name, f in GALLERY.items():
            r = probe(f, samples=150)
            self.assertEqual(bool(r.violations), name in {"sine", "product"})
            if r.witness:
                self.assertAlmostEqual(chord_gap(f, *r.witness), r.worst_gap)

    def test_domain_matters(self):
        def cubic(v):
            return v[0] ** 3

        self.assertEqual(probe(cubic, bounds=(0, 2)).violations, 0)
        self.assertGreater(probe(cubic, bounds=(-2, 0)).violations, 0)

    def test_seed_repeat(self):
        self.assertEqual(probe(WELLS.value, 100), probe(WELLS.value, 100))

    def test_invalid_probe(self):
        for opts in (
            {"samples": 0},
            {"bounds": (1, 0)},
            {"tolerance": -1},
            {"tolerance": math.nan},
        ):
            with self.assertRaises(ValueError):
                probe(WELLS.value, **opts)

    def test_bad_function(self):
        with self.assertRaises(ValueError):
            probe(lambda p: math.inf, 1)

    def test_spectrum(self):
        self.assertEqual(spectrum((0, 1, 0)), (-1.0, 1.0))
        self.assertLess(math.dist(spectrum((2, 3, 2)), (-1.0, 5.0)), 1e-14)
        self.assertEqual(spectrum((0, 0, 0)), (0.0, 0.0))

    def test_zero_curvature(self):
        self.assertAlmostEqual(spectrum((2.0, 2.0, 2.0))[0], 0.0)

    def test_two_equal_spectra(self):
        a, b = (1, 1), (-1, 1)
        self.assertEqual(spectrum(VALLEY.hessian(a)), spectrum(VALLEY.hessian(b)))
        self.assertEqual(VALLEY.gradient(a), (0, 0))
        self.assertEqual(VALLEY.gradient(b), (-4, 0))
        self.assertEqual(spectrum(VALLEY.hessian((0, 1))), (-398, 200))

    def test_derivatives(self):
        eps = 1e-5
        for f in (TIMING, VALLEY, WELLS, bowl(50)):
            x, y = 1.1, -0.3
            xx, xy, yy = f.hessian((x, y))
            for j, (dx, dy) in enumerate(((eps, 0), (0, eps))):
                p, q = (x + dx, y + dy), (x - dx, y - dy)
                self.assertAlmostEqual(
                    (f.value(p) - f.value(q)) / (2 * eps),
                    f.gradient((x, y))[j],
                    places=5,
                )
                for i in (0, 1):
                    self.assertAlmostEqual(
                        (f.gradient(p)[i] - f.gradient(q)[i]) / (2 * eps),
                        ((xx, xy), (xy, yy))[i][j],
                        places=5,
                    )

    def test_missed_narrow_peak(self):
        self.assertEqual(probe(spike).violations, 0)
        self.assertEqual(chord_gap(spike, (-1, 0), (1, 0), 0.5), 1)


class SolverTests(unittest.TestCase):
    def test_quadratic_rate(self):
        r = minimize(EXPONENTIAL, (0.1, 0.0), budget=3)
        self.assertEqual(r.steps, 3)
        for p, q in zip(r.points, r.points[1:]):
            ratio = q[0] / p[0] ** 2
            self.assertLess(abs(ratio - 0.5), 0.02)

    def test_linear_step(self):
        self.assertLess(
            math.dist(solve_positive((8, 20, 60), (102, 284)), (5.5, 2.9)), 1e-12
        )

    def test_unusable_hessian(self):
        for h in ((0, 1, 2), (1, 2, 1), (1, 1, 1), (math.nan, 0, 1)):
            with self.assertRaises(ValueError):
                solve_positive(h, (1, 1))

    def test_batch_minimum(self):
        for start in ((0, 0), (50, -30), (2, 2)):
            run = minimize(TIMING, start)
            self.assertEqual(run.steps, 1)
            self.assertAlmostEqual(run.losses[-1], 0.7)
            self.assertEqual(run.reason, "stationary")

    def test_condition_cost(self):
        for c, count in ((1, 1), (10, 132), (50, 684), (100, 1375), (500, 6901)):
            gd, newton = race(c)
            self.assertEqual(gd.steps, count)
            self.assertEqual(newton.steps, 1)
            self.assertGreaterEqual(gd.losses[-2], 1e-10)
            self.assertLess(gd.losses[-1], 1e-10)

    def test_oversized_rate(self):
        r = minimize(bowl(50), (1.0, 0.0), rate=0.03, budget=3)
        self.assertEqual(r.reason, "budget")
        self.assertGreater(r.losses[-1], r.losses[0])

    def test_stability_boundary(self):
        r = minimize(bowl(50), (1.0, 0.0), rate=0.02, budget=2)
        self.assertEqual(r.points, ((1.0, 0.0), (-1.0, 0.0), (1.0, 0.0)))

    def test_initial_target(self):
        self.assertEqual(
            minimize(bowl(1), (0, 0), budget=0, target=0.1).reason, "target"
        )

    def test_stationary_saddle(self):
        xy = Surface(GALLERY["product"], lambda p: (p[1], p[0]), lambda p: (0, 1, 0))
        self.assertEqual(minimize(xy, (0, 0), target=-1).reason, "stationary")

    def test_indefinite_fallback(self):
        r = minimize(VALLEY, (0.0, 1.0), budget=1)
        self.assertEqual(r.fallbacks, 1)
        self.assertLess(r.losses[-1], r.losses[0])

    def test_line_search(self):
        r = minimize(VALLEY, (-1.2, 1.0), target=1e-12)
        self.assertEqual(r.reason, "target")
        self.assertGreater(r.halvings, 0)
        self.assertTrue(all(a > b for a, b in zip(r.losses, r.losses[1:])))

    def test_initialization(self):
        left, right = [minimize(WELLS, (x, 0.0), rate=0.04) for x in (-2, 2)]
        self.assertLess(left.losses[-1], right.losses[-1])
        self.assertTrue(
            all(spectrum(WELLS.hessian(t.points[-1]))[0] > 0 for t in (left, right))
        )

    def test_nonfinite_update(self):
        self.assertEqual(minimize(bowl(1), (2.0, 1.0), rate=1e308).reason, "nonfinite")

    def test_settings(self):
        for opts in (
            {"budget": -1},
            {"budget": True},
            {"grad_tol": -1},
            {"target": math.inf},
            {"rate": 0.0},
            {"rate": math.nan},
        ):
            with self.assertRaises(ValueError):
                minimize(TIMING, (0, 0), **opts)
        with self.assertRaises(ValueError):
            bowl(-1)
