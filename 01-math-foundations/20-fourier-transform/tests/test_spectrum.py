import math
import unittest

from fourier import fft
from main import RATE, TAPERS, gap, latency, switches, tone
from spectrum import analyze, stft, window


class SpectrumTests(unittest.TestCase):
    def test_service_trace(self):
        result = analyze(latency(), RATE)
        self.assertEqual(
            [p.index for p in result if p.phase_rad is not None], [0, 8, 20]
        )
        for k, hz, amplitude, phase in (
            (0, 0, 100, 0),
            (8, 2, 8, 0),
            (20, 5, 3, -math.pi / 2),
        ):
            self.assertEqual(result[k].hz, hz)
            self.assertAlmostEqual(result[k].amplitude, amplitude)
            self.assertAlmostEqual(result[k].phase_rad, phase)
        self.assertAlmostEqual(result[20].raw_power, 9216)

    def test_negative_offset_retains_sign_in_value(self):
        dc = analyze([-3] * 5, 5)[0]
        self.assertEqual(dc.value, -15)
        self.assertEqual(dc.amplitude, 3)

    def test_zero_signal(self):
        for p in analyze([0] * 8, 8):
            self.assertIsNone(p.phase_rad)
            self.assertEqual(p.amplitude, 0)

    def test_nyquist_once(self):
        p = analyze([2, -2] * 4, 16)[-1]
        self.assertEqual((p.index, p.hz, p.amplitude), (4, 8, 2))

    def test_last_odd_bin_twice(self):
        p = analyze(tone(3, size=7, rate=7), 7)[-1]
        self.assertEqual(p.hz, 3)
        self.assertAlmostEqual(p.amplitude, 1)

    def test_spacing_and_padding(self):
        x = tone(2)
        raw, padded = analyze(x, RATE), analyze(x, RATE, n_fft=256)
        self.assertEqual(padded[1].hz, 0.0625)
        self.assertLess(
            gap([p.value for p in raw], [p.value for p in padded[::4]]), 1e-12
        )
        self.assertAlmostEqual(padded[32].amplitude, 1)

    def test_off_grid_peak(self):
        spectrum = analyze(tone(2.125), RATE, n_fft=256)
        self.assertEqual(max(spectrum, key=lambda p: p.amplitude).hz, 2.125)

    def test_alias_cosine(self):
        self.assertLess(gap(tone(14), tone(2)), 1e-12)

    def test_alias_sine_sign(self):
        def sine(hz: int) -> list[float]:
            return [math.sin(math.tau * hz * n / RATE) for n in range(64)]

        self.assertLess(gap(sine(14), [-v for v in sine(2)]), 1e-12)
        self.assertGreater(gap(sine(14), sine(2)), 1)

    def test_nyquist_sine(self):
        self.assertLess(max(abs(math.sin(math.pi * n)) for n in range(32)), 1e-12)

    def test_invalid_rate(self):
        for rate in (0, -4, math.inf, math.nan):
            with self.assertRaises(ValueError):
                analyze([1], rate)

    def test_bad_samples(self):
        for values in ([], [1j], [math.nan], [math.inf]):
            with self.assertRaises(ValueError):
                analyze(values, RATE)

    def test_bad_transform_size(self):
        for size in (True, 0, -2, 1, 2.5):
            with self.assertRaises(ValueError):
                analyze([1, 1], RATE, n_fft=size)


class TaperTests(unittest.TestCase):
    def test_single_sample(self):
        for name in TAPERS:
            self.assertEqual(window(1, name), [1])
            self.assertEqual(analyze([4], 1, taper=name)[0].amplitude, 4)

    def test_endpoints(self):
        for name, edge in zip(TAPERS, (1, 0, 0.08, 0), strict=True):
            weights = window(9, name)
            self.assertAlmostEqual(weights[0], edge)
            self.assertAlmostEqual(weights[4], 1)
            self.assertLess(gap(weights, weights[::-1]), 1e-14)

    def test_degenerate(self):
        for n, name in (
            (2, "hann"),
            (2, "blackman"),
            (0, "hann"),
            (3, "unknown"),
            (1, "unknown"),
        ):
            with self.assertRaises(ValueError):
                window(n, name)

    def test_dc_gain(self):
        for name in TAPERS:
            self.assertAlmostEqual(
                analyze([4] * 15, 15, taper=name, n_fft=32)[0].amplitude, 4
            )

    def test_leakage(self):
        def distant(taper: str) -> float:
            bins = analyze(tone(2.125), RATE, taper=taper)
            return max(p.amplitude for p in bins if abs(p.hz - 2.125) >= 0.75)

        self.assertLess(distant("hann"), 0.1 * distant("rectangular"))

    def test_peak_spreads(self):
        x = tone(2)
        self.assertGreater(analyze(x, RATE, taper="hann")[9].amplitude, 0.4)
        self.assertLess(analyze(x, RATE)[9].amplitude, 1e-12)


class FrameTests(unittest.TestCase):
    def test_reversal_preserves_full_magnitude(self):
        x = switches()
        self.assertLess(
            gap(list(map(abs, fft(x))), list(map(abs, fft(x[::-1])))), 1e-12
        )

    def test_order(self):
        for values, order in ((switches(), [2, 5]), (switches()[::-1], [5, 2])):
            frames = stft(values, 16, 4)
            self.assertEqual((len(frames), len(frames[0])), (13, 9))
            peaks = [max(range(9), key=lambda k: abs(row[k])) for row in frames]
            self.assertEqual([peaks[0], peaks[-1]], order)

    def test_no_padding(self):
        frames = stft([1, 2, 3, 4, 5, 6], 3, 2, taper="rectangular")
        self.assertEqual(len(frames), 2)
        self.assertLess(gap(frames[-1], fft([3, 4, 5])[:2]), 1e-12)

    def test_shortest(self):
        self.assertEqual(stft([1, 2], 1, 1), [[1], [2]])

    def test_invalid_frame(self):
        for frame, hop in ((0, 1), (2, 0), (3, 1), (1, 2), (1, True)):
            with self.assertRaises(ValueError):
                stft([1, 1], frame, hop)
