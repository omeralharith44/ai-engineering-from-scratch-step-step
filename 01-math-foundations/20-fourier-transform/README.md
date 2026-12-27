# 20 · The Fourier Transform

[Roadmap](../../ROADMAP.md#phase-01) · [Demo](main.py) · [Spectrum CSV](outputs/spectrum.csv) · [Analysis checklist](outputs/spectral-analysis.md) · [Independent checks](compare.py)

## 1. The problem

A monitor reports a mean API latency of 100 ms for four seconds. A second service returns a steady 100 ms on every probe. Both summaries look identical. The first service has two regular oscillations that might point to periodic work.

The lab creates a synthetic trace with known answers. It uses equally spaced measurements, so a frequency in cycles per sample can be converted to cycles per second. In real request logs, the time between arrivals can vary. Check the timestamps before using this method.

## 2. The concept

The **time domain** tells us the value at each measurement. The **frequency domain** tells us how much of each repeating pattern is present, including where each pattern starts. Both descriptions use the same samples.

Imagine matching a rotating arrow to an oscillation. Multiply the samples by a test rotation that turns in the opposite direction. A component running at the test frequency now stands still. The other on-grid components keep rotating and cancel when added over the whole record. A complex result preserves both the horizontal and vertical sums.

The **discrete Fourier transform** (DFT) performs this measurement on a finite grid. The **fast Fourier transform** (FFT) is an algorithm for computing those same coefficients with less repeated work. The [previous lab](../19-complex-numbers/README.md) developed the rotations and showed how a delay changes phase.

## 3. Under the hood

| Quantity | Meaning | Service trace |
|---|---|---|
| $f_s$ | Samples per second | 16 |
| $N$ | Number of measured samples | 64 |
| $n$ | Zero-based sample index | 0 through 63 |
| $t_n=n/f_s$ | Sample time in seconds | 0 through 3.9375 |
| $T=N/f_s$ | Analysis interval, excluding its endpoint | 4 seconds |
| $k$ | Bin index, in cycles per record before padding | 8 for the slower oscillation |
| $\Delta f=f_s/N$ | Spacing between adjacent bins | 0.25 Hz |
| $f_k=k\Delta f$ | Frequency on the nonnegative grid | $8(0.25)=2$ Hz |

A hertz is one cycle per second. The trace has a baseline of 100 ms plus two changes. The cosine completes two cycles per second with amplitude 8 ms. The sine completes five with amplitude 3 ms. Amplitude measures the distance from a component's center to its peak.

```math
x[n]=100+8\cos(2\pi\,2t_n)+3\sin(2\pi\,5t_n).
```

At $n=0$, both angles are zero, so the reading is $100+8(1)+3(0)=108$ ms. At $n=4$, the time is $4/16=0.25$ seconds. The cosine is $\cos(\pi)=-1$ and the sine is $\sin(5\pi/2)=1$. The reading is $100-8+3=95$ ms.

1. Preserve the time base and measure the mean. Subtract it when studying variation.
2. Choose a block and optional window. Apply the window before appending any zeros.
3. Compute complex coefficients. Retain the full array for reconstruction.
4. For a real input, fold matched frequencies into a one-sided display. Label bins using the actual transform length.
5. Repeat on short overlapping frames when the order of events matters.

## 4. Mathematics

### The sum and its inverse

Let $i^2=-1$ and let $W_N=e^{-2\pi i/N}$ be a clockwise turn of $1/N$ of a circle. The number $x[n]$ is sample $n$. The complex number $X[k]$ is the coefficient at bin $k$. Both indices run from 0 to $N-1$. The sigma sign adds all terms in that range.

```math
X[k]=\sum_{n=0}^{N-1}x[n]W_N^{kn},
\qquad
x[n]=\frac1N\sum_{k=0}^{N-1}X[k]e^{2\pi i kn/N}.
```

Euler's formula expands a forward rotation into cosine minus $i$ times sine. One complex sum therefore holds two real dot products. The minus sign fixes the phase convention.

To see why the inverse works, consider a single wave $e^{2\pi i mn/N}$ at integer bin $m$. Testing it with bin $k$ gives a sum of powers of $r=e^{2\pi i(m-k)/N}$. At a match, $r=1$ and $N$ ones add to $N$. Otherwise $r^N=1$ and $r\ne1$. Multiplying $1+r+\cdots+r^{N-1}$ by $1-r$ cancels the middle terms and leaves $1-r^N=0$. Only matching bins survive. Division by $N$ undoes their gain. This is the orthogonality behind the change of basis.

### Four samples by hand

Take $x=[3,3,1,1]$. For $N=4$ one turn is $W_4=-i$. Repeated multiplication generates $1,-i,-1,i$, then returns to 1.

| $k$ | Four weights | Weighted sum |
|---|---|---|
| 0 | $1,1,1,1$ | $3+3+1+1=8$ |
| 1 | $1,-i,-1,i$ | $3-3i-1+i=2-2i$ |
| 2 | $1,-1,1,-1$ | $3-3+1-1=0$ |
| 3 | $1,i,-1,-i$ | $3+3i-1-i=2+2i$ |

At sample 1 the inverse uses the weights $1,i,-1,-i$. The two nonconstant terms give $(2-2i)i=2+2i$ and $(2+2i)(-i)=2-2i$. Hence $x[1]=(8+2+2i+2-2i)/4=3$. The zero bin divided by four gives the mean, $8/4=2$.

### Magnitude, amplitude, phase and energy

For $X[k]=a+ib$, the magnitude is $\sqrt{a^2+b^2}$ and the phase is $\operatorname{atan2}(b,a)$, measured from the positive real axis. Phase has no meaning at zero. The lab suppresses angles at or below $10^{-12}$ times the largest magnitude. This is a display rule for synthetic data.

A real cosine of amplitude $A$ and phase $\phi$ is the sum of two complex rotations, each with amplitude $A/2$.

```math
A\cos(\theta+\phi)=\frac A2 e^{i(\theta+\phi)}+\frac A2 e^{-i(\theta+\phi)}.
```

For an interior, bin-centered tone with a rectangular window, the matching sum is $NAe^{i\phi}/2$. Its partner at $N-k$ is the complex conjugate. The positive bin alone gives $A=2|X[k]|/N$. This yields $\sqrt{2}$ and $-45$ degrees for bin 1 of the four samples. It also explains why a positive sine has cosine phase $-90$ degrees.

- **DC** is the constant term. The signed mean is $X[0]/N$. Its displayed amplitude is the absolute value of the mean.
- **Nyquist** is $f_s/2$. For even $N$, bin $N/2$ is self-paired and represents alternating signs. Like DC, count it once. An odd length has no exact Nyquist bin.
- **Negative frequencies** occupy indices above $N/2$ and have signed frequency $(k-N)f_s/N$. For real inputs, keep $\lfloor N/2\rfloor+1$ bins for display. Complex inputs can have unrelated positive and negative frequencies.

For the service trace, $6400/64=100$ ms. Bin 8 has magnitude 256, so $2(256)/64=8$ ms. Bin 20 is $-96i$, so $2(96)/64=3$ ms. Its frequency is $20(16)/64=5$ Hz.

Raw bin power is $|X[k]|^2=a^2+b^2$. A power spectral density needs additional scaling and frequency units. Parseval's identity follows by expanding the inverse squared magnitude and canceling cross terms with the same orthogonality argument.

```math
\sum_n |x[n]|^2=\frac{1}{N}\sum_k |X[k]|^2.
```

After subtracting 100, both mirrored pairs contribute. The energy is $2(256^2+96^2)/64=2(65536+9216)/64=2336$. The mean square is $2336/64=36.5$ square milliseconds. Equivalently, each real tone contributes half its squared amplitude, giving $8^2/2+3^2/2=32+4.5$.

### Deriving the radix-2 butterfly

For even $N$, write an even sample index as $2r$ and an odd one as $2r+1$. The index $r$ runs from 0 to $N/2-1$. Since $W_N^{2}=W_{N/2}$, the even terms form a half-size transform $E$. The odd terms form another transform $O$ with one extra turn $W_N^k$, called the twiddle factor.

```math
\begin{aligned}
X[k]&=\sum_r x[2r]W_{N/2}^{kr}+W_N^k\sum_r x[2r+1]W_{N/2}^{kr}\\
&=E[k]+W_N^k O[k],\\
X[k+N/2]&=E[k]-W_N^k O[k].
\end{aligned}
```

The last line follows because the half-size transforms repeat after $N/2$ bins and $W_N^{N/2}=-1$. One rotated odd value supplies two outputs. This pair of additions and subtractions is a **butterfly**.

For the four samples, the even positions give $[3,1]$ and the odd positions give $[3,1]$. Each two-point transform is $[3+1,3-1]=[4,2]$. At $k=0$, the turn is 1, giving $4+4=8$ and $4-4=0$. At $k=1$, the turn is $-i$, giving $2-2i$ and $2+2i$. Place the sums in bins 0 and 1 and the differences in bins 2 and 3.

### Sampling, leakage and zero padding

**Aliasing** happens during sampling. At 16 samples per second, the angle of a 14 Hz cosine at sample $n$ is $2\pi n-2\pi(2)n/16$. Removing whole turns leaves the negative of the 2 Hz angle. Cosine is even, so the samples agree. Sine is odd, so the corresponding zero-phase sines have opposite signs. Their magnitudes still agree. At exactly Nyquist a zero-phase sine can give all zeros. Limit the bandwidth before sampling or downsampling. An FFT cannot restore a distinction absent from the samples.

**Spectral leakage** comes from observing a finite interval. The 2.125 Hz test wave completes $2.125(4)=8.5$ cycles. None of the unpadded test rotations matches perfectly. Its energy spreads across bins. A rectangular window weights every sample equally. Tapers reduce distant responses at the cost of a wider central peak. An on-grid cosine can have unequal first and last samples and still occupy just one conjugate pair. The next sample after the block is what would close the period.

For $N>1$, set $u=2\pi n/(N-1)$. Our symmetric windows have weights $w[n]=a-b\cos u+c\cos(2u)$.

| Window | $a$ | $b$ | $c$ |
|---|---:|---:|---:|
| Rectangular | 1 | 0 | 0 |
| Hann | 0.5 | 0.5 | 0 |
| Hamming | 0.54 | 0.46 | 0 |
| Blackman | 0.42 | 0.50 | 0.08 |

Multiply sample by sample. For a one-sided amplitude estimate divide by the sum of the weights, then double the interior bins. This compensates for coherent gain. Nearby components, off-grid tones and overlap with the negative-frequency image can still bias a peak.

**Padding** to length $L=256$ places the bins $16/256=0.0625$ Hz apart. Bin 34 now samples 2.125 Hz, but the observation still covers four seconds. The original bins reappear at every fourth padded bin. Recording 128 real samples instead gives eight seconds of evidence and a natural grid of $16/128=0.125$ Hz. Separating nearby components also depends on the window, noise and relative amplitudes.

### Convolution and wraparound

Let $h[j]$ be the weight at delay $j$ in a length-$M$ filter. Linear convolution adds the delayed copies of $x$ with zeros beyond its ends.

```math
y[n]=\sum_{j=0}^{M-1}h[j]x[n-j].
```

A circular shift by $j$ samples multiplies bin $k$ by $W_L^{kj}$ for a period of length $L$. Adding weighted shifts therefore multiplies $X[k]$ by $\sum_j h[j]W_L^{kj}=H[k]$. Apply the inverse to the pointwise product to obtain **circular** convolution. In the other direction, pointwise multiplication in time gives circular convolution in frequency divided by $L$. This helps explain why multiplying by a window spreads a peak.

For $x=[1,2,3,4]$ and $h=[1,1,1]$, the full output is $[1,1+2,1+2+3,2+3+4,3+4,4]=[1,3,6,9,7,4]$. A four-point circular result wraps the last two values into the first two, giving $[1+7,3+4,6,9]=[8,7,6,9]$.

The last possible output index is $(N-1)+(M-1)$. Including index zero requires $N+M-1=6$ slots. The lab pads both inputs to eight for the fast path, then keeps six. Six also works mathematically.

### Time and frequency together

The **short-time Fourier transform** (STFT) repeats a transform on short frames. For frame index $m$, frame length $B$, hop $H$ and within-frame index $n$, use

```math
S[m,k]=\sum_{n=0}^{B-1} w[n]x[mH+n]e^{-2\pi i kn/B}.
```

The code uses a symmetric Hann window, $B=16$, $H=4$, no centering and no padding. Each frame covers one second. Starts advance by $4/16=0.25$ seconds and overlap by 12 samples. There are $1+\lfloor(64-16)/4\rfloor=13$ complete frames and $16/2+1=9$ one-sided bins per frame. Squared magnitudes give a power spectrogram. Shorter windows localize changes in time more closely and widen frequency peaks.

For a real signal reversed in sample order, the full transform becomes $e^{2\pi i k/N}\overline{X[k]}$. Conjugation and a unit rotation preserve magnitude. The complete complex transform still permits reconstruction. A global magnitude plot loses the order in this example.

## 5. Visualization

![A time trace centered on 100 ms and its two nonconstant components](outputs/latency.png)

The dots on the bottom axis mark the remaining nonzero-frequency bins. The signed mean is available separately in the [one-sided measurements](outputs/spectrum.csv).

![Comparison of four windows around a tone between bins](outputs/windows.png)

Both panels evaluate the same 64 measurements with a 1,024-point transform for a denser view. The right panel shows $20\log_{10}(A/1)$ decibels for scaled amplitude $A$, so a factor of ten in amplitude corresponds to 20 dB. The demo measures distant bins on the original grid.

![Overlapping whole-record magnitude plots and opposite spectrograms](outputs/order.png)

This separate signal changes from 2 to 5 Hz after two seconds. Each lower column describes a one-second frame starting at the labeled time. Frames crossing the switch contain both frequencies. The two bottom panels use the same color scale.

## 6. Build from scratch

[The transform module](fourier.py) uses Python complex arithmetic. The direct sum checks the recursive implementation. The independent inverse uses a positive angle. The fast inverse conjugates the input, calls the forward algorithm and conjugates and divides once at the end.

```python
from fourier import dft, fft, ifft
from main import gap

values = [3, 3, 1, 1]
bins = fft(values)
assert gap(bins, [8, 2 - 2j, 0, 2 + 2j]) < 1e-12
assert gap(dft(values), bins) < 1e-12
assert gap(ifft(bins), values) < 1e-12
```

[The measurement module](spectrum.py) keeps both complex values and display quantities. [The demo](main.py) adds seeded noise, compares sampling and window choices, reverses time, and reproduces convolution wraparound.

```python
from main import RATE, latency, switches
from spectrum import analyze, stft

points = analyze(latency(), RATE)
assert [p.hz for p in points if p.phase_rad is not None] == [0, 2, 5]
frames = stft(switches(), 16, 4)
assert (len(frames), len(frames[0])) == (13, 9)
```

## 7. Code explanation

- `_direct` stores one turn table. The modulo operation wraps $kn$ into a valid root index. Each bin scans all samples.
- `_split` takes `data[::2]` and `data[1::2]` by index parity. In Python these slices allocate lists. A Java alternative passes an array, offset, stride and length. Python's `1j` is the imaginary unit. A Java pair or complex-number class usually exposes named arithmetic methods.
- `_split` stops at length one. An odd subproblem uses the direct sum. A length of 12 splits into 6, then 3. No input samples are invented to force a faster length.
- In `analyze`, `2 * k == size` detects an exact Nyquist bin. Using `k == size // 2` would incorrectly halve the last amplitude for odd sizes. The frozen `Bin` dataclass has a record-like interface. Its annotations do not validate data at runtime.
- `stft` stores one row per complete frame. The plot transposes rows into columns. Invalid lengths, nonfinite inputs and degenerate two-point tapers raise errors. A one-point window has weight one.
- `fft_convolution` rounds the required length up to a power of two with `bit_length`. It keeps imaginary parts to support complex inputs. The demo rounds real results only for display.

| Operation | Time | Peak space including results |
|---|---|---|
| Direct DFT or inverse | $O(N^2)$ | $O(N)$ |
| Power-of-two FFT or inverse | $O(N\log N)$ | $O(N)$ with $O(\log N)$ call depth |
| Odd length in this FFT | $O(N^2)$ | $O(N)$ |
| Direct full convolution | $O(NM)$ | $O(N+M)$ |
| Padded convolution at power-of-two length $L$ | $O(L\log L)$ | $O(L)$ |
| $F$ complete frames of power-of-two length $B$ | $O(N+FB\log B)$ for $B\ge2$ | $O(N+FB)$ |

At each recursion level there are $N/2$ butterflies across all subproblems. There are $\log_2 N$ levels for a power of two. At $N=64$, that is $32(6)=192$ butterflies. The direct transform uses $64^2=4096$ weighted terms. These counts describe unlike operations. Actual time depends on the implementation, allocations and runtime.

## 8. Execution

Run from the project root in PowerShell. The core and tests use the standard library. The [optional packages](requirements.txt) support independent comparisons and plots.

```powershell
$lab = '.\01-math-foundations\20-fourier-transform'
$python = '.\.venv\Scripts\python.exe'
& $python -B -S "$lab\main.py"
& $python -B -S -m unittest discover -s $lab
& $python -B -m unittest discover -s $lab -v
& $python -B "$lab\compare.py"
& $python -B "$lab\figures.py"
```

### Recorded demo

```text
Four samples | [(8+0j), (2-2j), 0j, (2+2j)]
Latency | N=64  rate=16 Hz  mean=100.00 ms
bin    Hz     |X|    amplitude_ms   phase_deg    raw_power
  0   0.0  6400.0          100.00         0.0   40960000.0
  8   2.0   256.0            8.00         0.0      65536.0
 20   5.0    96.0            3.00       -90.0       9216.0
DFT vs FFT | max gap=4.759e-13
Recovery | IDFT=1.423e-14  IFFT=2.842e-14
Centered energy | time=2336.00  frequency=2336.00  mean square=36.50
With noise | 2 Hz at 7.37 ms  5 Hz at 2.93 ms
Aliasing | 14 Hz vs 2 Hz cosine at 16 samples/s  gap=3.650e-14
rectangular | largest amplitude at least 0.75 Hz away=0.104715
hann        | largest amplitude at least 0.75 Hz away=0.008386
hamming     | largest amplitude at least 0.75 Hz away=0.009521
blackman    | largest amplitude at least 0.75 Hz away=0.001162
Same 64 samples | grid=0.0625 Hz  peak=2.125 Hz
Time reversal | full-record magnitude gap=2.220e-15
STFT forward | 13 frames  first=2 Hz  last=5 Hz
STFT reverse | 13 frames  first=5 Hz  last=2 Hz
Circular | [8, 7, 6, 9]
Linear   | [1, 3, 6, 9, 7, 4]  direct gap=7.216e-16
```

The peak finder in the noise example ranks non-DC bins by amplitude. This worked on one seeded realization. Adjacent bins can also belong to a single source. In the off-grid experiment the metric is the largest scaled amplitude at least 0.75 Hz from the known frequency.

All 49 [transform and convolution](tests/test_fourier.py) and [spectrum and framing](tests/test_spectrum.py) tests passed with and without site packages. The checks include known answers, phase sign, shifts, modulation, symmetry, Parseval, padding, gain, odd lengths and incomplete frames.

![Measured direct transform time divided by fast transform time](outputs/timing.png)

The [benchmark](benchmark.py) checks agreement on each input before timing five individual calls per algorithm. The [recorded medians](outputs/timings.csv) at 2,048 samples were 1,295.242 ms and 10.440 ms. The resulting 124.1-fold ratio describes this local run. Regenerating the figures updates the timing plot and CSV.

## 9. Production approach

[Independent CPU comparisons](compare.py) use separate libraries with matched signs, lengths, axes and normalization.

```text
NumPy | lengths 1..64  forward=1.332e-14  inverse=3.925e-16  real=9.241e-15
SciPy | 64 full complex convolutions  gap=8.379e-15
SciPy and NumPy | four padded amplitude spectra  gap=3.553e-15
PyTorch CPU | six complex STFT matrices  gap=4.374e-15
Position pairs | 512 x 512 scores  width=128  gap=1.634e-13
Offset 11 | 42.3443  offset 12 | 42.3814
```

For the service trace, [NumPy's real transform](https://numpy.org/doc/stable/reference/routines.fft.html) stores the nonnegative half. Specify the original length for the inverse, especially for odd lengths.

```python
import numpy as np
from main import RATE, latency

x = np.array(latency())
bins = np.fft.rfft(x)
hz = np.fft.rfftfreq(len(x), d=1 / RATE)
np.testing.assert_allclose(np.fft.irfft(bins, n=len(x)), x)
np.testing.assert_allclose(hz[[8, 20]], [2, 5])
```

- Choose direct or [FFT convolution](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.fftconvolve.html) by measuring representative sizes. A short kernel can favor a direct loop. Match boundary conditions, output length and kernel direction.
- The [SciPy signal guide](https://docs.scipy.org/doc/scipy/tutorial/signal.html#spectral-analysis) distinguishes amplitude, power and density. Specify symmetric or periodic windows. In [PyTorch STFT](https://docs.pytorch.org/docs/stable/generated/torch.stft.html), explicitly set the window, hop, centering, normalization and complex return type. Its frequency-first matrix is transposed for the comparison.
- Have the Java producer send measurement units, sample interval, start time, ordering, missing-data flags and preprocessing version. Use a shared test fixture to verify bin numbers and amplitudes. Keep the original waveform if order or phase might matter. Monitor missing samples and jitter before interpreting peaks.

## 10. Real world applications

**Service monitoring.** A 2 Hz oscillation suggests looking for work scheduled every $1/2=0.5$ seconds. A 5 Hz oscillation suggests 0.2 seconds. Compare traces with actual schedules before inferring a cause. The lab uses synthetic data and makes no network calls.

**Audio.** A spectrogram preserves local changes in frequency content. Many speech pipelines group frequency bands and compress their dynamic range before passing them to a model. This demonstration stops at the linear-frequency power spectrogram.

**Learned filters.** A long filter can benefit from frequency-domain multiplication. [PyTorch Conv1d](https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv1d.html) defines cross-correlation. Matching a mathematical convolution with a real asymmetric kernel requires reversing the kernel and matching the padding.

**Position features.** The [original transformer](https://arxiv.org/abs/1706.03762) uses paired sine and cosine features with geometrically spaced angular rates. For even width $d$ and pair index $j$, write $\omega_j=10000^{-2j/d}$. The contribution to the dot product at positions $p,q$ is

```math
\sin(p\omega_j)\sin(q\omega_j)+\cos(p\omega_j)\cos(q\omega_j)=\cos((p-q)\omega_j).
```

Summing complete pairs gives the same score at the same separation. The measured increase from offset 11 to 12 shows the score need not decrease monotonically. These preset rates differ from the uniform DFT grid. [FNet](https://arxiv.org/abs/2105.03824) is a separate example that applies a Fourier transform to mix features and tokens.

### Course alignment

The [course lesson](https://aiengineeringfromscratch.com/learn/math-foundations/fourier-transform) and the [pinned English notes](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/20-fourier-transform/docs/en.md) cover the same material. The [online repository lesson](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/01-math-foundations/20-fourier-transform/docs/en.md) and local [Python](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/20-fourier-transform/code/fourier.py), [TypeScript](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/20-fourier-transform/code/fourier.ts), [Julia](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/20-fourier-transform/code/fourier.jl) and [analysis guide](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/20-fourier-transform/outputs/prompt-spectral-analyzer.md) informed the checks. The implementations use a fast inverse for convolution where the short lesson snippet calls the direct inverse. The sampled sine example needs a phase correction. The guide's simple alias example covers a single fold. For a general frequency, reduce modulo the sample rate and fold the upper half.

[Previous · Complex Numbers for AI](../19-complex-numbers/README.md) · [Next · Graph Theory for ML](../21-graph-theory/README.md)
