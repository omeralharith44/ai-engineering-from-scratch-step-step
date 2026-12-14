# 13 · Python for AI Engineering

[Phase 00](../../ROADMAP.md#phase-00) · [Experiment](main.py) · [Data and batches](windows.py) · [Python pitfalls](pitfalls.py) · [Measurements](measure.py) · [Tests](tests/test_pipeline.py)

## 1. The problem

An API monitor sends service windows for review. A Java service measures latency in milliseconds. A second client reports the same duration in seconds. After both training and test values are converted consistently, a simple classifier changes its decision for window R18.

There is also a quieter failure. A training loop visits 16 examples in its first pass and zero in its second. Both loops exit normally.

## 2. The concept

The [fixture](data/windows.csv) contains 20 synthetic observations. A window has a unique ID, a retry count, a latency in milliseconds and a review label. Label 0 means routine and label 1 means review. Only retries and latency enter the feature vector. The label is the outcome to predict.

A **centroid** is the column-wise mean of the rows in a class. Each class gets one center. The prediction is the class with the smallest squared distance to an observation. An exact tie goes to class 0. This small baseline makes the impact of measurement units visible.

- A **split** assigns different IDs to training and testing. Only training observations determine the preprocessing parameters and class centers.
- A **mini-batch** is a group of observations read together. An **epoch** is one pass over the training data. Here we count two passes to diagnose iteration. Fitting a centroid only needs one pass after preprocessing.
- **Standardization** expresses each value as a number of training standard deviations from its training mean. For nonconstant columns a consistent positive unit conversion cancels out.

## 3. Under the hood

[windows.py](windows.py) reads CSV with `csv.DictReader` and JSON with `json.load`. It selects fields by name, validates values, rejects duplicate IDs and constructs frozen `Window` instances. The application saves and reloads both formats in a temporary directory. Writers open new files exclusively.

The split sorts a copy by ID before using a private `random.Random(seed)` to shuffle it. Seed 7 holds out R18, R16, R12 and R19. Copying preserves caller order. Sorting also makes the result independent of input file order for the same IDs, algorithm and runtime. For long-lived experiments, persist the assigned IDs as in [Lesson 09](../09-data-management/README.md).

Three small experiments expose shared state.

| Behavior | Observation | Design choice |
|---|---|---|
| Repeating an inner list | Updating row 0 also changes row 1 | Build a distinct list per row with a comprehension. |
| Reusing a list default | A later call sees the previous value | Use `None` and allocate inside the call. Use `field(default_factory=list)` for a mutable dataclass field. |
| Reusing a generator | The second pass visits zero observations | Request a fresh iterator from a replayable source on each pass. Reopen a file if the source itself is exhausted. |

A generator pauses at `yield`. The next request resumes its saved local state. Once it signals `StopIteration`, a second loop finishes immediately. The outer `batches` function checks the size immediately. The nested generator delays reading until a batch is requested.

## 4. Mathematics

Let `x` be one feature, `n` the number of training rows, `mu` the column mean, `sigma` the population standard deviation and `z` the standardized value. The population convention divides by `n` because these rows define the scale used in this run.

```text
mu    = sum(x) / n
sigma = sqrt(sum((x - mu)^2) / n)
z     = (x - mu) / sigma
```

For the 16 training rows the retry counts sum to 64. Their mean is 4. The squared deviations sum to 80, so their standard deviation is `sqrt(80 / 16) = sqrt(5)`. The latency values sum to 3,200 ms. Their mean is 200 ms and their squared deviations sum to 160,000 ms², giving `sqrt(160000 / 16) = 100 ms`. A constant feature uses divisor 1 to avoid division by zero.

A dot product multiplies corresponding coordinates and adds them. With `delta = point - center` the squared distance is `dot(delta, delta)`. Taking the square root would leave the ranking unchanged.

Window R18 has six retries and 100 ms latency. The training centers are `(2, 150)` and `(6, 250)`. Subtracting two standardized values cancels their common mean. This lets us divide each raw coordinate difference by the training scale directly.

| Input representation | Squared distance to class 0 | Squared distance to class 1 | Decision |
|---|---:|---:|---|
| Milliseconds | 4² + 50² = 2516 | 0² + 150² = 22500 | Routine |
| Seconds | 4² + 0.05² = 16.0025 | 0² + 0.15² = 0.0225 | Review |
| Standardized | 16/5 + 2500/10000 = 3.45 | 0 + 22500/10000 = 2.25 | Review |

The standardized latency difference from the routine center is `-50 / 100 = -0.5` in milliseconds and `-0.05 / 0.1 = -0.5` in seconds. Both units yield the same standardized distances. A service that changes the input unit alone would still violate the model contract.

## 5. Visualization

```mermaid
flowchart TD
    A["20 windows"] --> B["Order by ID, shuffle with seed 7"]
    B --> C["16 training records"]
    B --> D["4 held-out records"]
    C --> E["Fit two means and scales"]
    E --> F["Transform training rows"]
    C --> F
    E --> G["Transform held-out rows"]
    D --> G
    F --> H["Batches of 6, 6 and 4"]
    H --> I["One center per label"]
    I --> J["Compare squared distances"]
    G --> J
    J --> K["Compare predictions with held-out labels"]
```

## 6. Build from scratch

[main.py](main.py) learns the scales once, then streams labeled feature pairs into the centroid accumulator. Each record contributes once to its class sum. Dividing by the class count gives a short final batch the correct weight.

```python
scale = fit_scaler([features(row) for row in train]) if standardize else tuple
pairs = ((scale(features(row)), row.review) for row in train)
centers = fit_centers(batches(pairs, batch_size))
```

The returned `scale` function is a closure over immutable training means and divisors. In the raw experiment `tuple` preserves the coordinates. Each test row is transformed in the same way as its training rows.

## 7. Code explanation

| Python construct | How the lab uses it | Java connection |
|---|---|---|
| `@dataclass(frozen=True)` | Generates the initializer and value equality. The fields here are immutable. | Similar to a record. Freezing a field alone does not make nested lists immutable. |
| `Sequence` and `Iterable` | The split needs a length. The batcher only needs one pass. | A collection can supply new iterators. A Java stream typically rejects reuse, while an exhausted Python generator can end silently. |
| `with` and `Path` | Close files on errors and resolve the fixture relative to the module. | Similar to try-with-resources. |
| Tuple unpacking and comprehensions | `retries, ms = row.features` names coordinates. A set comprehension checks ID overlap. | Unpacking expects a matching length. |
| `*` and `zip` | A bare star makes options keyword-only. `zip(*training, strict=True)` unpacks rows into columns and rejects unequal widths. | Public type hints document shapes indirectly. Runtime checks still matter. |
| `Counter` and `lambda` | Count rows per label and supply a sorting key. | Comparable to a counting map and a comparator key. |
| `if __name__ == "__main__"` | Importing functions in tests never launches the experiment. | Separates the executable entry point from reusable functions. |

For `n` rows, `d` features, `k` classes and batch size `b`, sorting costs O(n log n). Scaling costs O(nd). The accumulator uses O(kd) space plus O(bd) batch storage. Predicting one row takes O(kd) time. The full lab retains the data and constructs training columns in memory, so its overall space use is O(nd).

## 8. Execution

From the repository root in PowerShell, after [initial setup](../../README.md#quick-start), run the standard library experiment.

```powershell
$lab = '.\00-setup-and-tooling\13-python-for-ai-engineering'
$python = '.\.venv\Scripts\python.exe'
& $python -B "$lab\pitfalls.py"
& $python -B "$lab\main.py"
& $python -B "$lab\main.py" --seed 8
& $python -B -m unittest discover -s $lab -v
```

Default run with seed 7:

```text
CSV and JSON verified | seed=7 train=16 test=4
Test IDs: R18, R16, R12, R19
Batch sizes: [6, 6, 4]
Reused iterator: [16, 0]
Fresh iterator: [16, 16]
raw    ms | correct=2/4 | R18 d0^2=2516.0000 d1^2=22500.0000 prediction=0 actual=1
raw    s  | correct=3/4 | R18 d0^2=16.0025 d1^2=0.0225 prediction=1 actual=1
scaled ms | correct=3/4 | R18 d0^2=3.4500 d1^2=2.2500 prediction=1 actual=1
scaled s  | correct=3/4 | R18 d0^2=3.4500 d1^2=2.2500 prediction=1 actual=1
```

The standardized classifier misses R19. Seed 8 changes the held-out examples and gives four correct standardized decisions. Four synthetic test cases cannot establish generalization. Do not choose a seed by its test score.

## 9. Production approach

[measure.py](measure.py) works without third-party packages. Installing the [optional dependency](requirements.txt) enables the NumPy comparison on Python 3.12 or newer.

```powershell
& $python -B -m pip install -r "$lab\requirements.txt"
& $python -B "$lab\measure.py"
```

The program checks each dot product against the Python implementation before and during timing. It also compares every standardized entry in both splits. The train array has shape `(16, 2)`. Reducing along `axis=0` gives two means and two scales, each shaped `(2,)`. Broadcasting reuses those two values across rows. This is a deliberate use of the behavior investigated in [Lesson 12](../12-debugging-and-profiling/README.md).

One local run used 100,000 pairs and seven timed calls per method. The common dot product was 24983.266429 to six decimal places.

| Method | Median time | Peak traced allocation |
|---|---:|---:|
| List of products | 14.163 ms | 3,198,616 bytes |
| Generator | 11.768 ms | 448 bytes |
| Map with multiplication | 9.042 ms | 56 bytes |
| NumPy on prepared arrays | 0.273 ms | 520 bytes |

Python lists hold references to objects. A contiguous NumPy array stores fixed-width values and can run its numeric loop in compiled code. Timings vary by hardware, workload and system activity. Allocation tracing runs separately and excludes prebuilt inputs. It does not capture every native allocation. Array conversion costs would matter for a service receiving fresh lists.

## 10. Real-world applications

Publish the unit, feature order, fitted statistics and class mapping with a model. Check the incoming schema in both the Java service and the Python consumer. Test that changing the other held-out observations cannot affect a given prediction. In a real monitor, adjacent time windows can be related. Use a chronological or grouped split when random records could leak information.

[Review guide](outputs/prompt-python-review.md) · [Course lesson](https://aiengineeringfromscratch.com/learn/setup-and-tooling/python-for-ai-engineering) · [Reference implementation](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/00-setup-and-tooling/13-python-for-ai-engineering/code/main.py) · [Python generators](https://docs.python.org/3/tutorial/classes.html#generators) · [NumPy broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html)

[Previous · Debugging & Profiling](../12-debugging-and-profiling/README.md) · [Phase 00 exam](../exam/README.md) · [Next · Linear Algebra Intuition](../../01-math-foundations/01-linear-algebra-intuition/README.md)
