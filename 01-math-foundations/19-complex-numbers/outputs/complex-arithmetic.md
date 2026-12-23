# Complex arithmetic quick reference

[Lab](../README.md) · [Two-coordinate arithmetic](../plane.py) · [Rotations and signals](../rotations.py)

| Task | Computation | Check |
| --- | --- | --- |
| Add | $(a+bi)+(c+di)=(a+c)+(b+d)i$ | Add coordinates independently |
| Rotate by a quarter turn | $i(a+bi)=-b+ai$ | Four turns restore the point |
| Multiply | $(ac-bd)+(ad+bc)i$ | Magnitudes multiply and phases add modulo $2\pi$ for nonzero inputs |
| Reflect | $\overline z=a-bi$ | $z\overline z$ is real and equals $|z|^2$ |
| Divide | $z/w=z\overline w/|w|^2$ | Reject zero denominator |
| Recover angle | $\operatorname{atan2}(b,a)$ | Check the quadrant and handle zero separately |
| Convert to coordinates | $r(\cos\theta+i\sin\theta)$ | Use radians and nonnegative magnitude |
| Dot product of two real pairs | $\operatorname{Re}(\overline q k)$ | Conjugate one factor |
| Advance a root | Multiply by $e^{2\pi i/N}$ | The index wraps after $N$ steps |
| Recover amplitude | $2|X[k]|/N$ for a bin-centered real tone in an ordinary positive bin | Exclude DC and the even-length Nyquist bin from doubling |

## Before comparing two implementations

- Match the rotation direction, sample interval and angular units. One turn is $2\pi$ radians.
- Compare complex values or wrapped angular differences. At negligible magnitude, a reported phase can be dominated by rounding.
- Record the transform convention. This lab uses a negative forward exponent with no scale and a positive inverse exponent with a factor of $1/N$.
- A real input produces conjugate symmetry. A general complex input need not have this symmetry.
- Keep both coordinates if reconstruction needs timing. A circular delay changes phase while preserving magnitudes.
- Document feature layout. The sinusoidal output here stores sine before cosine. The complex view of a feature pair stores real before imaginary.
- Validate the model's actual pairing, frequency schedule and position offsets before sharing a rotation implementation between clients.

[One complete turn in 30-degree steps](orbit.csv) · [Magnitude and delay](phase-delay.png)
