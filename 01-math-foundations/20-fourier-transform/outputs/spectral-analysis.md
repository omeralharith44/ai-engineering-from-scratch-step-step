# Spectral analysis checklist

[Worked example](../README.md) · [Measurements](spectrum.csv) · [Demo](../main.py)

## Before computing a spectrum

1. Record the units, time origin, sampling rate, original count and missing intervals. Check that timestamps really are equally spaced.
2. Identify the maximum frequency of interest. Reserve room for filtering below half the sample rate. Low-pass filter before reducing the sample rate.
3. Decide whether the mean matters. Preserve it separately when subtracting the baseline to see weak oscillations.
4. Decide whether the time of an event matters. Keep complex coefficients for reconstruction. Use short overlapping frames to study changing tones.

## Record the transform contract

| Field | Example | Risk if omitted |
|---|---|---|
| Actual sampling | 64 measurements at 16 samples/s | Bin numbers mistaken for hertz |
| Window | Rectangular for the latency trace | Unknown amplitude scaling and leakage |
| Transform length | 64 for the original trace | Padded spacing mistaken for a longer observation |
| Convention | Negative forward sign, inverse scaled by length | Reversed phase or wrong amplitude |
| Display | One-sided amplitude in ms | Double-counted DC or Nyquist |
| Short frames | 16 samples, symmetric Hann, hop 4, no padding | Shifted events and different endpoint counts |
| Matrix orientation | Frame rows and frequency columns | A transposed feature matrix |

## Check the interpretation

- Convert bins with $f_k=k f_s/L$ for transform length $L$ on the nonnegative grid. With real input, fold paired magnitudes only for display. Use the signed DC coefficient to recover the mean.
- For amplitude divide by the sum of window weights and double only paired bins. Keep squared magnitude, mean square and power per hertz separate.
- A candidate aliased frequency $f$ maps to $\min(r,f_s-r)$, where $r=f\bmod f_s$. Several physical frequencies can share the same apparent frequency.
- Compare a rectangular window and a taper. Check whether small peaks move with the main lobe. Look for harmonics at integer multiples before treating peaks as independent sources.
- For linear convolution allocate at least $N+M-1$ points for signal length $N$ and kernel length $M$. Cross-check a short asymmetric kernel with the direct sum.
- Verify the inverse with the complex residual and check energy using the same normalization and processed input. A numerical match alone cannot establish the physical origin of a peak.
