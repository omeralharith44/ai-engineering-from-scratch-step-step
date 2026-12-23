import math
import unittest

from constraints import Allocation, project, projected_fit


class CertificateTests(unittest.TestCase):
    def test_active(self):
        solution = Allocation(4).solve()
        self.assertEqual(solution.point, (2.0, 1.0))
        self.assertEqual(solution.cost, 5.0)
        self.assertEqual(solution.dual, 5.0)
        self.assertEqual(solution.multiplier, 2.0)
        self.assertTrue(solution.verified())

    def test_active_with_zero_multiplier(self):
        model = Allocation(9)
        answer = model.solve()
        self.assertEqual(model.slack_error(answer.point), 0.0)
        self.assertEqual(answer.multiplier, 0.0)

    def test_slack(self):
        answer = Allocation(10).solve()
        self.assertEqual(answer.point, (3, 3))
        self.assertEqual(answer.multiplier, 0.0)

    def test_free_equality_multiplier(self):
        answer = Allocation(10, True).solve()
        self.assertTrue(answer.verified())
        self.assertEqual(answer.multiplier, -0.4)
        self.assertAlmostEqual(answer.cost, 0.2)

    def test_equal_sum(self):
        result = Allocation(1, True, (0, 0), (1, 1)).solve()
        self.assertEqual(result.point, (0.5, 0.5))
        self.assertEqual(result.multiplier, -1.0)

    def test_lower_bound_constraint(self):
        result = Allocation(-1, False, (0, 0), (-1, -1)).solve()
        self.assertEqual(result.multiplier, 1.0)
        self.assertEqual(result.cost, 0.5)
        self.assertTrue(result.verified())

    def test_other_allocations(self):
        model = Allocation(4)
        for p in ((0, 0), (1, 1), (0, 2), (2, 1), (4, 0)):
            for lam in (0, 1, 2, 10):
                result = model.check(p, lam)
                self.assertGreaterEqual(result.gap, 0.0)
                self.assertEqual(result.verified(), p == (2, 1) and lam == 2)

    def test_primal_violation(self):
        result = Allocation(4).check((3, 3), 0)
        self.assertEqual(result.gap, 0.0)
        self.assertFalse(result.verified())
        self.assertEqual(result.violation, 5.0)

    def test_sign_violation(self):
        self.assertFalse(Allocation(10).check((3.2, 3.4), -0.4).verified())

    def test_inactive_nonzero(self):
        result = Allocation(10).check((3.0, 3.0), 1.0)
        self.assertEqual(result.complementarity, 1.0)
        self.assertFalse(result.verified())

    def test_sensitivity(self):
        eps = 0.0001
        change = (
            Allocation(4 + eps).solve().cost - Allocation(4 - eps).solve().cost
        ) / (2 * eps)
        self.assertAlmostEqual(change, -Allocation(4).solve().multiplier)

    def test_iterations(self):
        for b in (2, 4, 8, 9, 10, 12):
            for eq in (True, False):
                model = Allocation(b, eq)
                steps, trial = model.iterate()
                self.assertTrue(trial.verified())
                self.assertLess(math.dist(model.solve().point, trial.point), 1e-8)
                self.assertGreater(steps, 0)

    def test_exhausted_budget(self):
        n, result = Allocation(4).iterate(budget=1)
        self.assertEqual(n, 1)
        self.assertFalse(result.verified())

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            Allocation(4, weights=(0, 0))
        with self.assertRaises(ValueError):
            Allocation(math.inf)
        with self.assertRaises(ValueError):
            Allocation(4).iterate(rate=0)
        with self.assertRaises(ValueError):
            Allocation(4).solve().verified(-1)


class ProjectionTests(unittest.TestCase):
    def test_on_corner(self):
        self.assertEqual(project((3, 2), 1, 1), (1, 0))

    def test_edge(self):
        self.assertEqual(project((-3, 3), 1, 1), (-0.5, 0.5))

    def test_mixed_sign(self):
        self.assertEqual(project((0.2, -5.0), 1, 1), (0, -1))

    def test_circle(self):
        self.assertLess(math.dist(project((3, 4), 1, 2), (0.6, 0.8)), 1e-12)

    def test_inside(self):
        for norm in (1, 2):
            self.assertEqual(project((0.1, -0.2), 1, norm), (0.1, -0.2))

    def test_zero_radius(self):
        for norm in (1, 2):
            self.assertEqual(project((1, 2), 0, norm), (0, 0))

    def test_projection_idempotent(self):
        for norm in (1, 2):
            for p in ((2, 1), (-2, 3), (-1, -1), (0.5, 0)):
                q = project(p, 0.7, norm)
                self.assertLess(math.dist(q, project(q, 0.7, norm)), 1e-12)

    def test_projected_steps(self):
        for norm in (1, 2):
            for p in ((3, 2), (-2, 3), (-1, -1), (0.5, 0.3)):
                _, trial = projected_fit(p, norm)
                self.assertLess(math.dist(trial, project(p, 1.0, norm)), 1e-10)

    def test_bad_settings(self):
        for radius, norm in ((-1, 1), (1, 3), (math.inf, 1)):
            with self.assertRaises(ValueError):
                project((1, 2), radius, norm)
        with self.assertRaises(ValueError):
            projected_fit((1, 2), 2, rate=1.0)
