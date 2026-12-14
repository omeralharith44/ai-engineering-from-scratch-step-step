# Phase 00 exam · Setup & Tooling

[Course map](../../ROADMAP.md#phase-00) · [Last lab](../13-python-for-ai-engineering/README.md) · [Response template](attempt.md) · [Project data](data/predictions.csv)

Review the 13 lessons in the [Phase 00 concept guide](../SUMMARY.md) or open the [printable PDF](../SUMMARY.pdf).

The assessment covers all 13 labs. The maximum is **100 points**. Software tests from the labs carry no exam credit.

Use the question IDs in the [response template](attempt.md) or submit your responses in chat. Include the source files and execution evidence for sections F and G. Use English for project files, code and commands. Keep all inputs synthetic. Use relative paths and omit credentials, personal details and timestamps. No paid account, external service, GPU or running Docker daemon is required.

| Section | Topic | Points |
|---|---|---:|
| A | Theory | 10 |
| B | Engineering decisions | 12 |
| C | Numerical reasoning | 14 |
| D | Code and command reading | 12 |
| E | Debugging | 12 |
| F | Applied Python | 12 |
| G | Integrated project | 28 |

Partial credit follows the point values below. For numerical questions, show the calculation and units. For diagnostic questions, connect the proposed correction to the evidence. Solutions and a graded breakdown are withheld until the first attempt is submitted.

## A · Theory

- **A1 · 2 points** — Two terminals show the same Python version but import different library versions. Explain how this can happen and give one command that distinguishes their environments.
- **A2 · 2 points** — Explain how the working tree, index and latest commit relate to each other during a change.
- **A3 · 2 points** — Describe one difference between a Docker image and a running container. Explain which artifact should hold a report that must survive container replacement.
- **A4 · 2 points** — Distinguish authentication from rate limiting for an API client. Give one observable signal for each.
- **A5 · 2 points** — Explain what a profiler can establish about a slow function and what a debugger can establish about an incorrect result.

## B · Engineering decisions

- **B1 · 4 points** — A CPU finishes a small job in 12 ms. The GPU kernel takes 4 ms, host-to-device copying takes 7 ms and device-to-host copying takes 5 ms. Assume sequential execution. Recommend a path for one request, then describe one change that could alter the decision for many requests. Include how you would check it.
- **B2 · 4 points** — A notebook plot changes after a restart even though its visible cells look identical. Specify an investigation that distinguishes stale state, a different kernel and a changed dataset. Describe the evidence to keep.
- **B3 · 4 points** — A support dataset includes several messages from each conversation. A seeded random split produces unusually high accuracy. Describe a possible failure, propose a split strategy and identify two artifacts needed to reproduce the evaluation.

## C · Numerical reasoning

- **C1 · 4 points** — A contiguous feature matrix has 1,536 rows and 128 columns. Each value uses 4 bytes. Calculate its payload in bytes and MiB. Calculate the payload of three independent copies. State one source of memory beyond these values.
- **C2 · 4 points** — Predicted scores are `[0.9, 0.6, 0.3]` and their aligned labels are `[1, 0, 0]`. Calculate the mean squared error. Then calculate classification accuracy when a score of at least 0.6 predicts class 1. Explain why the two numbers differ in meaning.
- **C3 · 6 points** — A training feature contains `[2, 2, 6, 6]`. A held-out row contains 10. Compute the training mean, population standard deviation and standardized held-out value. A separate two-feature observation is `(2, -1)` with weights `(0.5, 3)`. Calculate its dot product and show each operation. Explain the consequence of fitting the scaler on all rows.

## D · Code and command reading

**D1 · 4 points** — Give the exact two lines printed and identify which part of the state changes between calls.

```python
def collect(value, store=[]):
    store.append(value)
    return tuple(store)

print(collect(3), collect(1))
print(collect(2, []), collect(4))
```

**D2 · 4 points** — Trace the values of `first`, `rest` and `again`. Explain how many values the source produces in total.

```python
from itertools import islice

stream = (n * n for n in range(5))
first = tuple(islice(stream, 2))
rest = list(stream)
again = list(stream)
```

**D3 · 4 points** — The file below has no other changes. Identify what each diff shows and which threshold an ordinary commit would capture.

```text
HEAD threshold: 0.30
git status --short
MM threshold.txt
git diff --cached
-0.30
+0.65
git diff
-0.65
+0.80
```

## E · Debugging

For each case, identify the cause, propose a small fix and describe a regression check.

- **E1 · 4 points** — A tensor pipeline receives scores shaped `(3, 1)` and labels shaped `(3,)`. It computes `(scores - labels).square().mean()`. Give the intermediate shape and explain how you would preserve one prediction per ID even when a batch has one row.
- **E2 · 4 points** — A Bash process runs `python -B report.py | tee report.log`. The script writes one line and exits with code 3. The log is incomplete, but the job reports success. Specify how the launcher should detect failure and prevent publication of an incomplete report.
- **E3 · 4 points** — A non-root Linux worker owns a directory with mode `400` and a file inside it with mode `600`. Parent directories are searchable. The worker can list filenames but cannot open a known file. Explain the failure and propose the smallest permission change that preserves listing. Give one verification command.

## F · Applied Python

Submit both functions in a Python module with automated tests. Use the standard library.

- **F1 · 6 points** — Implement `route(status: int, stop_reason: str, score: float) -> str`. A 429 response returns `"retry"`. Any other non-200 status or any 200 response with a stop reason other than `"end_turn"` returns `"review"`. Only for a complete 200 response, reject a non-finite score or a score outside [0, 1] with `ValueError`. Return `"urgent"` for scores at least 0.75 and `"routine"` otherwise. Include boundary and precedence tests. Behavior earns 4 points and tests earn 2.
- **F2 · 6 points** — Implement `running_means(values, size)` for a single-pass iterable of finite numbers. Return an iterator of means of consecutive non-overlapping groups. Keep the last partial group. Reject a nonpositive size when the function is called. Use at most one group of auxiliary storage. Include tests for an empty source, partial group and demand-driven consumption. Behavior earns 4 points and tests earn 2.

## G · Integrated project

**Build a reproducible offline evaluation report for a Java service.** A service exports [prediction rows](data/predictions.csv). Its downstream consumer accepts a single JSON document on standard output. Use a new submission directory and the supplied file as a read-only input.

Run your entry point from the submission directory using the project interpreter and the arguments `report.py --input <relative-csv-path> --batch-size 5`. The CLI must accept other positive batch sizes. The supplied column `actual` is the observed binary label. Scores of at least 0.65 predict 1.

| Criterion | Evidence | Points |
|---|---|---:|
| G1 | Validate the exact header, unique nonblank IDs, binary labels, finite scores in [0, 1], nonempty input and batch size. Invalid input must cause a nonzero exit, a diagnostic on stderr and no JSON report. | 5 |
| G2 | Process pairs in batches, keeping the final partial batch. Report `count`, `predicted_positive`, `accuracy` and `mse` as JSON numbers over all records. Keep at least six decimal places of precision for fractional metrics. | 5 |
| G3 | Include `input_sha256` computed over the original file bytes and `batch_sizes` in order. Keep the output stable across repeated runs with identical arguments. Record exact reproduction commands and interpreter information. | 4 |
| G4 | Write automated tests using separate fixtures. Cover an invalid row, duplicate ID, threshold boundary, partial batch and unchanged metrics across two batch sizes. | 5 |
| G5 | Provide a Dockerfile and ignore rules for a CPU run, a non-root execution plan and an example command mounting the input read-only. A static review is sufficient. Explain how you would keep the report after the container exits. | 4 |
| G6 | Include a short run log for a successful invocation and a failing fixture. Record one timing or memory measurement with its scope. Describe how a Java consumer would distinguish success from failure and how you would keep generated artifacts out of Git. | 5 |

An attempted submission may earn partial credit. Identify any unexecuted paths in the evidence. Your final grade is the sum of A through G, out of 100.
