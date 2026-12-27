# 19 · Complex Numbers for AI

[Roadmap](../../ROADMAP.md#phase-01) · [Demo](main.py) · [Quick reference](outputs/complex-arithmetic.md) · [Library checks](compare.py)

## 1. The problem

Two sensor windows have the same measured frequency magnitudes. One is the other shifted by one sample, with the last sample wrapping around. If a monitoring pipeline stores only magnitudes, it cannot tell which window came first. Keeping the phase makes the shift visible and permits reconstruction.

The same geometry lets a model attach different rotation angles to positions. A score between two rotated pairs can depend on their relative offset. This lab uses a small synthetic signal and fixed pairs of features.

## 2. The concept

The square of any real number is nonnegative. Introduce the imaginary unit $i$ with $i^2=-1$. The two square roots of $-1$ are $i$ and $-i$. A complex number $z=a+bi$ stores two real coordinates. Its real part is $a$ and its imaginary part is the coefficient $b$. Plot $a$ horizontally and $b$ vertically.

The [rotation matrix](../03-matrix-transformations/README.md) for a positive quarter turn sends $(a,b)$ to $(-b,a)$. Multiplication by $i$ does exactly that.

```math
i(a+bi)=ai+bi^2=-b+ai.
```

Starting from $1$, four turns give $1\to i\to-1\to-i\to1$. Starting from $3+4i$ they give $3+4i\to-4+3i\to-3-4i\to4-3i\to3+4i$. Two quarter turns reverse any vector. The multiplication rule encodes this fact.

## 3. Under the hood

Addition and subtraction work coordinate by coordinate. Distributing the products gives the cross terms in complex multiplication.

```math
\begin{aligned}
(a+bi)+(c+di)&=(a+c)+(b+d)i,\\
(a+bi)(c+di)&=ac+adi+bci+bdi^2\\
&=(ac-bd)+(ad+bc)i.
\end{aligned}
```

For $(2+3i)(4-i)$ the real part is $8-3(-1)=11$. The imaginary part is $-2+12=10$. The magnitude changes by a factor of $\sqrt{17}$ and the angle decreases by about $14.04^\circ$.

Conjugation reflects across the real axis. For $\overline z=a-bi$ the two cross terms cancel in $z\overline z=a^2+b^2$. This lets us divide by a nonzero complex number using a real denominator.

```math
\begin{aligned}
\frac{5+2i}{1-3i}
&=\frac{(5+2i)(1+3i)}{(1-3i)(1+3i)}\\
&=\frac{5+15i+2i+6i^2}{1+9}
=\frac{-1+17i}{10}=-0.1+1.7i.
\end{aligned}
```

The [arithmetic implementation](plane.py) divides both operands by the largest absolute denominator coordinate before forming the squared denominator. This keeps that denominator between one and two even when its original coordinates are both near $10^{200}$ or $10^{-200}$. The teaching implementation still assumes representable scaled numerators, products and results.

## 4. Mathematics

### Rectangular and polar descriptions

For $z=a+bi$ the magnitude $r$ is the distance from the origin. Its phase $\theta$ measures counterclockwise rotation from the positive real axis.

```math
r=\sqrt{a^2+b^2},\qquad \theta=\operatorname{atan2}(b,a),\qquad
a=r\cos\theta,\quad b=r\sin\theta.
```

For $3+4i$, $r=\sqrt{9+16}=5$ and $\theta\approx0.927295$ radians or $53.1301^\circ$. The two coordinates recover as $5(0.6)=3$ and $5(0.8)=4$. The two-argument arctangent sees both signs. For example $(-1,1)$ and $(1,-1)$ have the same ratio and different directions. Phase at the origin is undefined. At nonzero points it is defined modulo $2\pi$.

### Euler's formula

One turn is $360^\circ=2\pi$ radians. Substitute $i\theta$ into the exponential series. The powers of $i$ cycle through $1,i,-1,-i$. Collect even and odd powers.

```math
\begin{aligned}
e^{i\theta}
&=1+i\theta-\frac{\theta^2}{2!}-i\frac{\theta^3}{3!}
+\frac{\theta^4}{4!}+i\frac{\theta^5}{5!}+\cdots\\
&=\left(1-\frac{\theta^2}{2!}+\frac{\theta^4}{4!}-\cdots\right)
+i\left(\theta-\frac{\theta^3}{3!}+\frac{\theta^5}{5!}-\cdots\right)\\
&=\cos\theta+i\sin\theta.
\end{aligned}
```

Here $k!$ is the product of integers from 1 through $k$ and $0!=1$. At $\theta=\pi$, cosine is $-1$ and sine is zero, giving $e^{i\pi}+1=0$. At all angles $\cos^2\theta+\sin^2\theta=1$.

Write $z=r e^{i\theta}$ and $w=s e^{i\phi}$. Their product is $rs e^{i(\theta+\phi)}$. For $s>0$, division gives $(r/s)e^{i(\theta-\phi)}$. Raising a nonzero $z$ to an integer power $m$ gives $r^m e^{im\theta}$. A unit multiplier changes only direction. Expanding its product gives the real matrix representation.

```math
\begin{bmatrix}a'\\ b'\end{bmatrix}
=
\begin{bmatrix}\cos\phi&-\sin\phi\\ \sin\phi&\cos\phi\end{bmatrix}
\begin{bmatrix}a\\b\end{bmatrix}
=
\begin{bmatrix}a\cos\phi-b\sin\phi\\a\sin\phi+b\cos\phi\end{bmatrix}.
```

### Roots of unity and phasors

The $N$ solutions of $z^N=1$ are $u_k=e^{2\pi i k/N}$ for $k=0,\ldots,N-1$. Each has unit length. Writing $u=e^{2\pi i/N}$, multiplication by $u$ advances one step and $u^N=1$. For $N>1$ the geometric sum satisfies $(1-u)(1+u+\cdots+u^{N-1})=1-u^N=0$. Since $1-u\ne0$, the sum is zero. The single root for $N=1$ sums to one.

A rotating point $p(t)=A e^{i(2\pi ft+\phi)}$ has amplitude $A$, frequency $f$ in cycles per second, time $t$ in seconds and initial angle $\phi$ in radians. The angular speed is $2\pi f$. Its coordinates trace cosine and sine. For $A=2$, $f=3$ and $\phi=0$, a quarter cycle takes $1/12$ second. The angle is $\pi/2$ and the point is $2i$.

### The transform as a rotation exercise

For $N$ samples $x[n]$, the forward discrete Fourier transform (DFT) weights each input by a clockwise unit rotation. The index $k$ counts cycles per window. The inverse reverses the sign and divides by $N$.

```math
X[k]=\sum_{n=0}^{N-1}x[n]e^{-2\pi i kn/N},\qquad
x[n]=\frac1N\sum_{k=0}^{N-1}X[k]e^{2\pi i kn/N}.
```

For $(1,0,-1,0)$ only indices 0 and 2 contribute. Each bin is $1-e^{-i\pi k}=1-(-1)^k$, giving $(0,2,0,2)$. At inverse index 0 the two surviving terms give $(2+2)/4=1$. At index 1 they give $(2i-2i)/4=0$. More generally, substituting the forward sum into the inverse gives an inner sum of $N$ unit rotations. Equal sample indices produce $N$ ones. Different indices cancel by the geometric sum above. That is why the inverse divides by $N$.

The synthetic input uses $t=n/32$ for $n=0,\ldots,31$ and $x[n]=\sin(2\pi 3t)+0.5\sin(2\pi 7t)$. Euler's identity gives $\sin\theta=(e^{i\theta}-e^{-i\theta})/(2i)$. A bin-centered sine of amplitude $A$ at an ordinary positive bin contributes $-iAN/2$ there and $+iAN/2$ at the mirror bin. The observed positive magnitudes are 16 and 8. Their amplitudes are $2(16)/32=1$ and $2(8)/32=0.5$. The zero and even-length Nyquist bins do not get doubled.

A one-sample circular delay changes the input to $y[n]=x[(n-1)\bmod N]$. Reindexing the sum gives $Y[k]=e^{-2\pi i k/N}X[k]$. Magnitudes remain unchanged and bin 3 turns by $-360(3)/32=-33.75^\circ$. This statement assumes wraparound. Padding or dropping a sample creates a different problem.

### Relative positions

The original sinusoidal encoding uses angular rates $\omega_j=10000^{-2j/d}$ for pair index $j$ and even width $d$. Position $m$ gives the pair $(\sin(m\omega_j),\cos(m\omega_j))$. The order is imaginary then real for our unit exponential. Ordinary complex coordinates use real then imaginary.

For a rotary position example, treat two feature pairs as $q$ and $k$. Their ordinary real dot product equals $\operatorname{Re}(\overline q k)$. Rotate the query by $m\omega$ and the key by $n\omega$. The score becomes

```math
\operatorname{Re}\left(\overline{q e^{im\omega}}\, k e^{in\omega}\right)
=\operatorname{Re}\left(\overline q k e^{i(n-m)\omega}\right).
```

Take $q=2+i$, $k=1+2i$ and $\omega=\pi/4$. Then $\overline q k=4+3i$. At offset two the factor is $i$, yielding $-3+4i$ and score $-3$. Shifting both positions equally preserves the score with these fixed features. Swapping the positions reverses the offset. This identity concerns the rotary contribution to a raw dot product. The rest of a transformer is outside the experiment.

## 5. Visualization

The blue arrow marks the input. The green arrow marks the transformed number.

![Product and quotient on the complex plane.](outputs/arithmetic.png)

The labels count steps from the positive real axis. The orange point is both the start and the end of a full turn. The [orbit table](outputs/orbit.csv) includes the repeated endpoint and the unrounded coordinates.

![Eight equally spaced roots and a twelve-step rotation.](outputs/turns.png)

The upper panel shows the displaced samples. The overlapping marks below have the same magnitudes even though the phase has changed.

![Circular delay retains the magnitudes at all four occupied bins.](outputs/phase-delay.png)

## 6. Build from scratch

Run the examples with the lesson directory on the import path. The implementation uses real coordinates and elementary functions. Python's built-in complex numbers are used only in the independent comparisons.

```python
import math
from plane import Pair, unit

z = Pair(3, 4)
assert abs(z) == 5
assert z * Pair(0, 1) == Pair(-4, 3)
assert abs(z * unit(math.pi / 2) - Pair(-4, 3)) < 1e-12
assert abs(Pair(5, 2) / Pair(1, -3) - Pair(-0.1, 1.7)) < 1e-12
```

```python
from rotations import samples, transform

x = samples()
bins = transform(x)
assert abs(abs(bins[3]) - 16) < 1e-12
restored = transform(bins, inverse=True)
assert max(abs(a-b) for a, b in zip(x, restored, strict=True)) < 1e-12
```

## 7. Code explanation

- [plane.py](plane.py) defines a frozen value object. In Java a record with two double components and a multiply method can represent the same value. Python special methods supply operator syntax and reflected scalar operations. Equality remains exact. Tests compare distances against tolerances for rounded calculations.
- [rotations.py](rotations.py) creates a table of $N$ unit roots. The index $(\pm kn)\bmod N$ handles wraparound. For positive $N$, Python produces a nonnegative index even for negative inputs. A Java port should use `Math.floorMod` with a sufficiently wide index product. The inverse uses the same table.
- [main.py](main.py) compares ten seeded points at each of ten angles and reports the largest distance. It checks both real and imaginary reconstruction error. Display rounding never changes the values used in assertions.
- [figures.py](figures.py) rebuilds the figures and [CSV](outputs/orbit.csv). The core demo and checks do not require plotting.

| Operation | Time | Additional storage including output |
| --- | --- | --- |
| Pair operations at fixed precision | $O(1)$ | $O(1)$ |
| Integer power by repeated squaring | $O(\log(1+\lvert m\rvert))$ | $O(1)$ at fixed exponent width |
| Generate roots | $O(N)$ | $O(N)$ |
| Direct DFT or inverse | $O(N^2)$ | $O(N)$ |
| Rotate an even-width feature vector | $O(d)$ | $O(d)$ |

## 8. Execution

Run from the learning project root in Windows PowerShell. [Optional packages](requirements.txt) support library checks and plotting.

```powershell
$lab = '.\01-math-foundations\19-complex-numbers'
$python = '.\.venv\Scripts\python.exe'
& $python -B -S "$lab\main.py"
& $python -B -S -m unittest discover -s $lab
& $python -B -m unittest discover -s $lab -v
& $python -B "$lab\compare.py"
& $python -B "$lab\figures.py"
```

### Core output

```text
Point (3, 4) | magnitude=5  phase=53.1301 deg
Quarter turns | (3, 4) -> (-4, 3) -> (-3, -4) -> (4, -3) -> (3, 4)
Product=(11, 10)  quotient=(-0.1, 1.7)
Euler identity | absolute error=1.225e-16
12 turns of 30 deg | closing error=1.110e-15
8 roots | sum magnitude=5.979e-16  max step error=2.303e-16
Rotation matrix | 10 points x 10 angles  largest distance=0.000e+00
Four samples | (0, 0) (2, 0) (0, 0) (2, 0)
32 samples | nonzero bins above 1e-10
k= 3  value=(0, -16)  magnitude=16  angle=-90.0 deg
k= 7  value=(0, -8)  magnitude=8  angle=-90.0 deg
k=25  value=(0, 8)  magnitude=8  angle=90.0 deg
k=29  value=(0, 16)  magnitude=16  angle=90.0 deg
Full complex reconstruction | max error=5.601e-16
One-sample circular delay | magnitude gap=3.553e-15  phase change at k=3 is -33.75 deg
Rates | (1.0, 0.1, 0.01, 0.001)
Position 1 | (0.84147, 0.5403, 0.09983, 0.995, 0.01, 0.99995, 0.001, 1.0)
Query=0  key=0  offset= 0  dot=4
Query=1  key=3  offset= 2  dot=-3
Query=6  key=8  offset= 2  dot=-3
Query=3  key=1  offset=-2  dot=3
```

A tiny imaginary component after a full turn comes from floating-point rounding. The inverse error uses the full complex difference. Only bins with magnitude above the display threshold have their angles reported.

### Independent checks

```text
Python complex and cmath | 3500 checks  max error=3.972e-15
NumPy | 60 complex signals  DFT gap=1.422e-14  inverse gap=4.163e-16
PyTorch CPU | 100 encodings and pair rotations  max relative-position identity error=2.220e-15
```

All 47 distinct [arithmetic and geometry](tests/test_plane.py) and [signal and position](tests/test_rotations.py) tests passed with and without site packages. Cases include zero divisors, undefined phase, negative powers, an empty transform, one root, odd lengths, a single complex frequency, circular delay, odd feature widths and reversed offsets.

## 9. Production approach

For ordinary Python arithmetic use `3 + 4j` and [cmath](https://docs.python.org/3/library/cmath.html). For arrays use [NumPy FFT](https://numpy.org/doc/stable/reference/routines.fft.html) with an explicit sign, scaling and sample rate. An FFT computes the same transform much faster for typical lengths. Its algorithm belongs to the next lesson. For real input a one-sided output can avoid storing mirrored bins. Verify lengths for odd signals and compare complex results before comparing derived angles.

[compare.py](compare.py) checks complex forward and inverse transforms independently, including non-power-of-two lengths. The CPU PyTorch comparison forms adjacent pairs in float64. [Complex views](https://docs.pytorch.org/docs/stable/generated/torch.view_as_complex.html) depend on shape, dtype and strides. Model implementations may pair features differently. Validate the actual layout before exchanging tensors.

## 10. Real world applications

A monitoring service can send a sampled waveform with its rate, time origin and window length. Magnitudes may suffice for tracking a periodic component. Relative delay or reconstruction requires phase information. This example uses a periodic window and synthetic data.

The [original transformer](https://arxiv.org/abs/1706.03762) adds sinusoidal position features. [Rotary position embeddings](https://arxiv.org/abs/2104.09864) rotate query and key pairs. The lab isolates this geometric operation without training or invoking a model.

### Course alignment

The [phase listing](https://aiengineeringfromscratch.com/phase/math-foundations) links the [course lesson](https://aiengineeringfromscratch.com/learn/math-foundations/complex-numbers). The [English lesson on GitHub](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/01-math-foundations/19-complex-numbers/docs/en.md) and pinned [notes](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/19-complex-numbers/docs/en.md), [Python](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/19-complex-numbers/code/complex_numbers.py), [TypeScript](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/19-complex-numbers/code/complex_numbers.ts) and [reference guide](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/19-complex-numbers/outputs/skill-complex-arithmetic.md) define the scope. Both reference programs normally write their guide. Their numerical demos were run from in-memory source with that final write call omitted. The [local quick reference](outputs/complex-arithmetic.md) is independent.

[Previous · Convex Optimization](../18-convex-optimization/README.md) · [Next · The Fourier Transform](../20-fourier-transform/README.md)
