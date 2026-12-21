"""Check objective geometry, measurements, rates and sampling."""

import math
import random
import unittest

from experiments import (
    METHODS,
    OUTCOMES,
    START,
    Point,
    Trace,
    bowl,
    cosine,
    fit_rate,
    logit_loss,
    probability,
    quadratic,
    rosenbrock,
    run,
    saddle,
    schedules,
    warmup_cosine,
)
from optimizers import adam, gd


class GeometryTests(unittest.TestCase):
    def test_known_minimum(self):
        self.assertEqual(rosenbrock((1, 1)), (0, (0, 0)))
        self.assertEqual(rosenbrock(START), (4, (-4, 0)))

    def test_finite_difference_gradients(self):
        h = 1e-6
        for objective, point in (
            (quadratic, (1.3,)),
            (saddle, (1.2, -0.5)),
            (bowl, (-3, 1)),
            (rosenbrock, (-0.8, 1.2)),
            (rosenbrock, (0.5, 0.3)),
        ):
            for i, g in enumerate(objective(point)[1]):
                a, b = list(point), list(point)
                a[i] += h
                b[i] -= h
                numerical = (objective(tuple(a))[0] - objective(tuple(b))[0]) / (2 * h)
                self.assertAlmostEqual(g, numerical, delta=1e-6)

    def test_exact_quadratic_step(self):
        self.assertEqual(
            run(gd, 1 / 18, start=(1,), objective=quadratic, steps=1).final,
            Point((2.0,), 0.0),
        )

    def test_quadratic_oscillation(self):
        trace = run(gd, 1 / 9, objective=quadratic, start=(1,), steps=4)
        self.assertEqual([p.weights[0] for p in trace.points], [1, 3, 1, 3, 1])
        self.assertTrue(all(p.loss == 9 for p in trace.points))

    def test_bowl_different_scales(self):
        result = run(gd, 0.09, objective=bowl, start=(-3, 1), steps=8)
        self.assertAlmostEqual(result.final.weights[0], -3 * 0.82**8)
        self.assertAlmostEqual(result.final.weights[1], (-0.8) ** 8)

    def test_saddle_is_stationary_but_not_minimum(self):
        self.assertLess(saddle((0, 0.01))[0], saddle((0, 0))[0])
        self.assertGreater(saddle((0.01, 0))[0], saddle((0, 0))[0])
        for _, op, rate in METHODS:
            self.assertEqual(
                run(
                    op, rate, objective=saddle, start=(0.0, 0.0), steps=10
                ).final.weights,
                (0, 0),
            )

    def test_offset_saddle_moves(self):
        end = run(gd, 0.01, objective=saddle, start=(0.01, 0.01), steps=200).final
        self.assertAlmostEqual(end.weights[1], 0.01 * 1.02**200)
        self.assertAlmostEqual(end.weights[0], 0.01 * 0.98**200)

    def test_zero_steps(self):
        trace = run(gd, 0.1, steps=0)
        self.assertEqual(trace.points, [Point(START, 4)])
        self.assertIsNone(trace.first_below(4))
        self.assertEqual(trace.stayed_below(5), 0)

    def test_crossing_is_not_staying(self):
        trace = Trace([Point((0,), v) for v in (2, 0.8, 1, 0.4, 0.3)])
        self.assertEqual(trace.first_below(1), 1)
        self.assertEqual(trace.stayed_below(1), 3)
        self.assertEqual(trace.increases, 1)
        self.assertIsNone(trace.stayed_below(0.3))

    def test_divergence_is_recorded(self):
        for rate, stop in ((0.005, 7), (0.01, 5)):
            trace = run(gd, rate)
            self.assertEqual(trace.stopped_at, stop)
            self.assertEqual(len(trace.points), stop)
            self.assertIsNone(trace.stayed_below(1e15))

    def test_nonfinite_objective_after_update(self):
        def broken(w):
            return (1 if w[0] == 0 else math.nan, (1,))

        result = run(gd, 1, objective=broken, start=(0,), steps=2)
        self.assertEqual(result.stopped_at, 1)
        self.assertEqual(result.final.weights, (0,))

    def test_invalid_run(self):
        for kwargs in ({"steps": -1}, {"limit": 0}, {"start": (math.nan, 0)}):
            with self.assertRaises(ValueError):
                run(gd, 0.01, **kwargs)

    def test_rate_decay_preserves_adam_history(self):
        fixed = run(adam, 0.01, steps=2500)
        decay = run(adam, schedules(0.01)["step"], steps=2500)
        self.assertEqual(fixed.points[:1001], decay.points[:1001])
        self.assertNotEqual(fixed.points[1001], decay.points[1001])
        self.assertEqual(fixed.first_below(1e-4), 767)
        self.assertEqual(decay.stayed_below(1e-4), 767)
        self.assertGreater(fixed.stayed_below(1e-4), 767)


class SchedulesAndDataTests(unittest.TestCase):
    def test_step_index(self):
        rate = schedules()["step"]
        self.assertEqual(
            [rate(i) for i in (0, 999, 1000, 4999)], [0.001, 0.001, 0.0005, 0.0000625]
        )

    def test_exponential(self):
        rate = schedules()["exponential"]
        self.assertEqual(rate(0), 0.001)
        self.assertAlmostEqual(rate(1000), 0.000367695, places=9)

    def test_cosine(self):
        self.assertAlmostEqual(cosine(0, 10, 1, 0.2), 1)
        self.assertAlmostEqual(cosine(5, 10, 1, 0.2), 0.6)
        self.assertAlmostEqual(cosine(10, 10, 1, 0.2), 0.2)

    def test_warmup_endpoints(self):
        rate = schedules(1.0)["warmup+cosine"]
        self.assertEqual(rate(0), 1 / 250)
        self.assertEqual(rate(249), 1)
        self.assertLess(rate(250), 1)
        self.assertEqual(rate(4999), 0)

    def test_invalid_schedule(self):
        with self.assertRaises(ValueError):
            cosine(1, 0, 1)
        with self.assertRaises(ValueError):
            warmup_cosine(0, 10, 1, 0)

    def test_logit_slope_and_optimum(self):
        self.assertAlmostEqual(logit_loss(0, OUTCOMES)[1], -0.2)
        self.assertAlmostEqual(logit_loss(math.log(7 / 3), OUTCOMES)[1], 0)
        self.assertAlmostEqual(probability(math.log(7 / 3)), 0.7)

    def test_extreme_logits(self):
        self.assertEqual(logit_loss(1000, (0,)), (1000, 1))
        self.assertEqual(logit_loss(-1000, (1,)), (1000, -1))

    def test_exact_number_of_batches_including_remainder(self):
        for b in (1, 2, 3, 10):
            self.assertEqual(
                len(fit_rate(b, epochs=2).points) - 1, 2 * math.ceil(10 / b)
            )

    def test_full_batch_recovers_mle(self):
        trace = fit_rate(10)
        self.assertAlmostEqual(probability(*trace.final.weights), 0.7, delta=3e-5)
        self.assertEqual(trace.increases, 0)

    def test_reproducible_local_shuffling(self):
        before = random.getstate()
        self.assertEqual(fit_rate(1), fit_rate(1))
        self.assertEqual(before, random.getstate())
        self.assertGreater(fit_rate(1).increases, 0)

    def test_bad_inputs(self):
        for y in ((), (0, 2)):
            with self.assertRaises(ValueError):
                logit_loss(0, y)
        for size in (0, 11):
            with self.assertRaises(ValueError):
                fit_rate(size)
