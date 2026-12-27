"""Small stochastic processes driven by a caller-owned random generator."""

import math
from collections.abc import Callable, Sequence
from random import Random

from chain import count

Function = Callable[[float], float]


def walk(steps: int, dimensions: int, rng: Random) -> list[tuple[int, ...]]:
    """One uniformly chosen axis changes by one unit per tick."""
    count(steps)
    if type(dimensions) is not int or dimensions not in (1, 2):
        raise ValueError("Choose one or two dimensions.")
    pos = [0] * dimensions
    path = [tuple(pos)]
    for _ in range(steps):
        axis = rng.randrange(dimensions)
        pos[axis] += 1 if rng.getrandbits(1) else -1
        path.append(tuple(pos))
    return path


def endpoints(steps: int, trials: int, rng: Random) -> list[int]:
    """Count positive steps in a block of independent bits per 1D walk."""
    count(trials)
    count(steps)
    return [2 * rng.getrandbits(steps).bit_count() - steps for _ in range(trials)]


def brownian(steps: int, dt: float, rng: Random) -> list[float]:
    count(steps)
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("Time step must be finite and positive.")
    path = [0.0]
    for _ in range(steps):
        path.append(path[-1] + math.sqrt(dt) * rng.gauss(0, 1))
    return path


def langevin(
    gradient: Function,
    start: float,
    steps: int,
    dt: float,
    temperature: float,
    rng: Random,
) -> list[float]:
    count(steps)
    if (
        not all(map(math.isfinite, (start, dt, temperature)))
        or dt <= 0
        or temperature < 0
    ):
        raise ValueError("Invalid initial position, time step or temperature.")
    scale = math.sqrt(2 * temperature * dt)
    path = [float(start)]
    for _ in range(steps):
        x = path[-1]
        y = x - dt * gradient(x) + scale * rng.gauss(0, 1)
        if not math.isfinite(y):
            raise ArithmeticError(
                "Nonfinite state. Inspect the gradient and step size."
            )
        path.append(y)
    return path


def metropolis(
    log_target: Function,
    start: float,
    steps: int,
    width: float,
    rng: Random,
    *,
    cooling: float = 1.0
) -> tuple[list[float], float]:
    """Symmetric Gaussian proposals. Cooling below one switches to optimization."""
    count(steps)
    if (
        not steps
        or not 0 < cooling <= 1
        or not math.isfinite(width)
        or width <= 0
        or not math.isfinite(start)
    ):
        raise ValueError("Check proposal count, scale, start and cooling factor.")
    x = start
    current = log_target(x)
    if not math.isfinite(current):
        raise ValueError("Start inside the support of the density.")
    path = [x]
    accepted = 0
    temperature = 1.0
    for _ in range(steps):
        trial = x + rng.gauss(0, width)
        candidate = log_target(trial)
        if math.isnan(candidate) or candidate == math.inf:
            raise ValueError("Invalid proposed log density.")
        change = (candidate - current) / temperature
        if change >= 0 or math.log1p(-rng.random()) < change:
            x, current = trial, candidate
            accepted += 1
        path.append(x)
        temperature = max(temperature * cooling, 1e-12)
    return path, accepted / steps


def diffuse(
    signal: Sequence[float], schedule: Sequence[float], rng: Random
) -> tuple[list[list[float]], list[float], list[float]]:
    """Track the remaining signal coefficient and the accumulated noise separately."""
    x = list(map(float, signal))
    if not x or not all(map(math.isfinite, x)):
        raise ValueError("Expected a finite nonempty signal.")
    history = [x]
    retained = [1.0]
    noise = [0.0] * len(x)
    for beta in schedule:
        if not 0 <= beta < 1:
            raise ValueError("Each beta must be in [0, 1).")
        a, b = math.sqrt(1 - beta), math.sqrt(beta)
        innovation = [b * rng.gauss(0, 1) for _ in x]
        x = [a * v + e for v, e in zip(x, innovation, strict=True)]
        noise = [a * v + e for v, e in zip(noise, innovation, strict=True)]
        history.append(x)
        retained.append(retained[-1] * (1 - beta))
    return history, retained, noise


def project_tone(signal: Sequence[float], cycles: int) -> list[float]:
    """Estimate a known frequency with two orthogonal Fourier coordinates."""
    size = len(signal)
    if type(cycles) is not int or not 0 < 2 * cycles < size:
        raise ValueError("Choose a positive interior frequency bin.")
    angles = [math.tau * cycles * i / size for i in range(size)]
    result = [0.0] * size
    for wave in (math.cos, math.sin):
        basis = [wave(t) for t in angles]
        coefficient = (
            2 * math.fsum(x * b for x, b in zip(signal, basis, strict=True)) / size
        )
        result = [x + coefficient * b for x, b in zip(result, basis, strict=True)]
    return result
