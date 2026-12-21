"""Run small reproducible failures and their corrected calculations."""

import math
from itertools import repeat

from gradients import (
    POINT,
    backward,
    centered,
    mismatches,
    objective,
    residuals,
    step_study,
)
from precision import (
    ScaleState,
    accumulate,
    bf16,
    fp16,
    fp32,
    magnitudes,
    round_trip,
    unit_gap,
    variance,
)
from stable import (
    binary_loss,
    checked,
    clip,
    cross_entropy,
    layer_norm,
    log_softmax,
    logsumexp,
    sigmoid,
    softmax,
)


def format_study() -> None:
    print("Format     gap above 1    lost half-step    1e-8          100000")
    for name, cast in (
        ("float16", fp16),
        ("bfloat16", bf16),
        ("float32", fp32),
        ("float64", float),
    ):
        gap, lost = unit_gap(cast)
        print(
            f"{name:9} {gap:12.5e}    {lost:12.5e}    {cast(1e-8):.5e}   {cast(100000):g}"
        )
    print("0.1 + 0.2:", 0.1 + 0.2)
    print("float32 consecutive integers:", fp32(2**24), fp32(2**24 + 1))
    print(f"Rounded difference: {fp32(1.0000001)-1:.10e}")
    sums = [accumulate(repeat(1e-7, 100000), fp32, compensate=c) for c in (False, True)]
    print(
        f"Sum of 100000 small terms: plain={sums[0]:.10f}  compensated={sums[1]:.10f}  exact=0.01"
    )
    for base in (10**6, 10**8):
        data = [base + i for i in range(3)]
        a, b = variance(data, fp32)
        print(
            f"Variance at {base}: float32 inputs={tuple(map(fp32,data))}  raw={a:g}  online={b:.8f}"
        )


def probability_study() -> None:
    for shift in (0, 100, -120):
        scores = (shift, shift + 1, shift + 2)
        exps = tuple(fp32(math.exp(x)) for x in scores)
        denominator = fp32(sum(exps))
        try:
            checked("exp", exps)
            checked("denominator", (denominator,))
            if denominator == 0:
                raise ZeroDivisionError("zero denominator")
            status = "finite"
        except (FloatingPointError, ZeroDivisionError) as error:
            status = str(error)
        print(
            f"Scores {scores}: direct float32={status}  stable={tuple(round(v,6) for v in softmax(scores))}"
        )
    print(f"Log-sum-exp of three -1000 scores: {logsumexp([-1000]*3):.9f}")
    pair = (1000.0, -1000.0)
    print(
        f"Extreme pair: p[1]={softmax(pair)[1]}  log p[1]={log_softmax(pair)[1]}  loss={cross_entropy(pair,1)}"
    )
    common = (1e16, 1e16)
    print(
        f"Equal scores: subtract later={logsumexp(common)-common[0]}  shifted loss={cross_entropy(common,0):.9f}"
    )
    print(
        f"Binary: sigmoid(-1000)={sigmoid(-1000)}  loss for label 1={binary_loss(-1000,1)}"
    )


def gradient_study() -> None:
    exact = backward(POINT)
    estimate = centered(objective, POINT, 1e-5)
    if mismatches(exact, estimate):
        raise AssertionError("Unexpected gradient mismatch.")
    faulty = (exact[0] + 1.0,) + exact[1:]
    print(
        f"Linear map: residuals={residuals(POINT)}  half squared error={objective(POINT)}"
    )
    print("Analytic gradient:", exact)
    print(
        f"Checked {len(exact)} entries. Max gap={max(abs(a-b) for a,b in zip(exact,estimate,strict=True)):.3e}"
    )
    print("Injected error detected at:", mismatches(faulty, estimate))
    print("Step       forward error   centered error")
    for h, f, c in step_study()[::2]:
        print(f"{h:.0e}      {f:.3e}       {c:.3e}")


def training_study() -> None:
    data = magnitudes()
    for s in (1, 1024):
        count = sum(round_trip(g, s) == 0 for g in data)
        print(f"FP16 scale={s}: zeros={count}/{len(data)} ({count/len(data):.2%})")
    state = ScaleState()
    for g in (80.0, 80.0, 1e-8):
        before = state.scale
        state, update = state.step((g,))
        action = "skip" if update is None else "accept"
        print(f"Gradient {g:g}: {action}, scale {before:g} -> {state.scale:g}")
    for norm in (False, True):
        out = clip((3.0, 4.0), 2.0, by_norm=norm)
        print(
            f"Clip by {'norm' if norm else 'value'}: {out}  length={math.hypot(*out):.6f}"
        )
    print("Constant normalized row:", layer_norm((5.0,) * 3))
    raw = normalized = (1.0, 0.5, -0.3, 0.8, -0.1)
    for _ in range(10):
        raw = tuple(max(0.0, 2.5 * x + 0.1) for x in raw)
        normalized = layer_norm(max(0.0, 2.5 * x + 0.1) for x in normalized)
    print(
        f"Peak after ten transforms: raw={max(map(abs,raw)):.6f}  normalized={max(map(abs,normalized)):.6f}"
    )


if __name__ == "__main__":
    format_study()
    probability_study()
    gradient_study()
    training_study()
