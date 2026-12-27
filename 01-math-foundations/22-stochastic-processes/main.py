"""Compare clustered service delays with independent delays at the same rate."""

import math
from random import Random
from statistics import fmean, pstdev, pvariance

from chain import Chain, word_model
from processes import (
    brownian,
    diffuse,
    endpoints,
    langevin,
    metropolis,
    project_tone,
    walk,
)

SERVICE = Chain([[0.9, 0.1], [0.3, 0.7]])
IID = Chain([[0.75, 0.25], [0.75, 0.25]])
WEATHER = Chain([[0.7, 0.1, 0.2], [0.3, 0.4, 0.3], [0.4, 0.2, 0.4]])


def service_demo() -> None:
    for name, model in (("Independent", IID), ("Persistent", SERVICE)):
        pi = model.power_limit(0)
        path = model.path(0, 100000, Random(22))[1:]
        runs = sum(all(path[i : i + 4]) for i in range(len(path) - 3))
        print(
            f"{name} | slow={pi[1]:.2%}  four slow={pi[1]*model.rows[1][1]**3:.4%}  observed={runs/(len(path)-3):.4%}"
        )
    print("Slow start |", [round(SERVICE.after(1, t)[1], 6) for t in range(6)])
    print("Worst-start TV <= 0.01 | steps =", SERVICE.mixing_time((0.75, 0.25), 0.01))
    print("Weather equilibrium |", [round(x, 6) for x in WEATHER.power_limit(0)])
    words, model = word_model(
        ["cache reads data", "cache stores data", "worker reads logs"]
    )
    sequence = model.path(0, 12, Random(15))
    print("Word chain |", " ".join(words[i] for i in sequence[: sequence.index(1) + 1]))


def paths_demo() -> None:
    for n in (100, 1000, 10000):
        values = endpoints(n, 1000, Random(22))
        print(
            f"Walk n={n} | mean={fmean(values):.3f}  mean absolute={fmean(map(abs,values)):.3f}  RMS={math.sqrt(fmean(x*x for x in values)):.3f}  expected RMS={math.sqrt(n):.3f}"
        )
    print("2D after 100 steps |", walk(100, 2, Random(7))[-1])
    rng = Random(42)
    draws = [brownian(100, 0.01, rng)[-1] for _ in range(3000)]
    print(f"Brownian at t=1 | mean={fmean(draws):.4f}  variance={pvariance(draws):.4f}")


def mixture(x: float) -> float:
    left, right = -0.5 * (x - 3) ** 2, -0.5 * (x + 3) ** 2
    return max(left, right) + math.log1p(math.exp(-abs(left - right)))


def wells(temperature: float) -> list[float]:
    return langevin(
        lambda x: 4 * x * (x * x - 1), -1, 30000, 0.003, temperature, Random(22)
    )


def sampling_demo() -> None:
    for t in (0.05, 0.5, 1.0):
        path = wells(t)
        switches = sum((x < 0) != (y < 0) for x, y in zip(path, path[1:]))
        print(
            f"Double well T={t:g} | sign changes={switches}  positive fraction={fmean(x>0 for x in path):.3f}"
        )
    for start in (-3, 3):
        path, rate = metropolis(mixture, start, 40000, 2, Random(42 + start))
        kept = path[4001:]
        print(
            f"MH start={start:+d} | accepted={rate:.2%}  left={fmean(x<0 for x in kept):.2%}  mean={fmean(kept):.3f}  std={pstdev(kept):.3f}"
        )

    def energy(x: float) -> float:
        return (x - 1) ** 2 + 0.5 * (1 - math.cos(6 * (x - 1)))

    path, _ = metropolis(lambda x: -energy(x), -3, 2000, 0.7, Random(21), cooling=0.99)
    best = min(path, key=energy)
    print(f"Annealing | best x={best:.6f}  energy={energy(best):.3e}")


def signal_demo() -> tuple[list[list[float]], list[float], list[float], list[float]]:
    signal = [math.sin(math.tau * 3 * n / 256) for n in range(256)]
    betas = [0.001 + 0.049 * i / 99 for i in range(100)]
    history, retained, noise = diffuse(signal, betas, Random(22))
    scale = math.sqrt(retained[-1])
    raw = history[-1]
    exact = [(x - e) / scale for x, e in zip(raw, noise, strict=True)]
    estimate = [v / scale for v in project_tone(raw, 3)]
    return history, retained, exact, estimate


if __name__ == "__main__":
    service_demo()
    paths_demo()
    sampling_demo()
    history, retained, exact, estimate = signal_demo()
    print(
        f"Diffusion t=100 | alpha_bar={retained[-1]:.6f}  amplitude factor={math.sqrt(retained[-1]):.6f}"
    )
    for name, values in (
        ("Noisy", history[-1]),
        ("Known frequency", estimate),
        ("Recorded noise", exact),
    ):
        error = math.sqrt(
            fmean((a - b) ** 2 for a, b in zip(values, history[0], strict=True))
        )
        print(f"{name} | RMSE={error:.4e}")
