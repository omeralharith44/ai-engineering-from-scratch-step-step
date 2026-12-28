# 01 · What Is Machine Learning

[Previous · Stochastic Processes](../../01-math-foundations/22-stochastic-processes/README.md) · [ML Fundamentals](../../ROADMAP.md#phase-02) · [Run the lab](#8-execution) · [Problem framing guide](outputs/problem-framing.md)

## 1. The Problem

A backend warns its operator whenever five or more jobs are waiting. At the end of one minute only three jobs are waiting, but six of ten workers are already busy. The queue rule stays quiet. Does the combination of both measurements give a better warning?

We have two different decisions. Once a minute finishes, checking whether its 95th percentile latency (p95) exceeded 300 ms is a deterministic comparison. A warning for the **next** minute has to be made before that measurement exists. A model can learn how past snapshots relate to later outcomes. The label is `slow` above 300 ms and `normal` otherwise. The threshold is a policy choice for this example.

In the [previous lesson](../../01-math-foundations/22-stochastic-processes/README.md), consecutive slow readings mattered. Here we isolate one snapshot and one future outcome. The simulator draws independent examples within each class. It does not simulate a running queue.

## 2. The Concept

A developer writes a **learning algorithm**. Training runs that algorithm on examples to produce a **model**, a function whose behavior depends on fitted values. Inference applies the fitted function to a new input. The same algorithm can produce a different decision after the training data changes.

These are the six rows in [windows.csv](examples/windows.csv). Each row is a sample. The two current counts are features. The last column is a label observed later.

| Queued jobs $q$ | Busy workers $b$ | Next minute |
| ---: | ---: | --- |
| 1 | 2 | normal |
| 2 | 3 | normal |
| 3 | 1 | normal |
| 5 | 6 | slow |
| 6 | 7 | slow |
| 7 | 5 | slow |

The **nearest centroid** classifier represents each known class by one point at its average location. It predicts the label of the closest center. We used a related distance calculation in [Phase 00](../../00-setup-and-tooling/13-python-for-ai-engineering/README.md). Here we derive what the model learns and test whether it earns a place beside the queue rule.

| Available feedback | Learning setup | Service example |
| --- | --- | --- |
| Historical snapshots paired with outcomes | Supervised | Predict a category (classification) or a numeric p95 in ms (regression). |
| Inputs without target labels | Unsupervised | Find groups of similar workload snapshots. An operator interprets the groups. |
| Some labeled rows and many unlabeled rows | Semi-supervised | Use similar unreviewed incidents alongside reviewed ones. Inferred labels can be wrong. |
| Targets built from the records themselves | Self-supervised | Hide a measurement and use its original value as the target. |
| Actions that influence later states, with rewards | Reinforcement | Learn a scheduling policy from delay and resource costs across successive decisions. |

A two-class label encoded as 0 or 1 still represents a category. Choosing between classification and regression starts with the output the caller needs. Probability-based classifiers often use cross-entropy to penalize low probability on the correct class. Regression can use absolute errors for a linear penalty or squared errors to penalize large misses more heavily. This classifier fits centers using a different objective.

## 3. Under the Hood

`X` has shape `(6, 2)` and stores counts as floats. `y` has shape `(6,)` and contains strings. Row order must agree. Prediction on a batch of one uses shape `(1, 2)` and returns one label. The two centers together have shape `(2, 2)`.

```mermaid
flowchart LR
    A[Historical snapshots] --> S[Separate the rows]
    S --> T[Training features and labels]
    T --> F[Group by known label]
    F --> M[Store mean vectors and labels]
    S --> V[Validation rows]
    V --> C[Check choices]
    M --> C
    C --> L[Freeze the chosen model]
    L --> E[Final evaluation]
    S --> H[Held-out test rows]
    H --> E
    L --> P[Compare distances]
    N[New snapshot only] --> P
    P --> D[Predicted label]
```

1. Define the prediction time, check units and pair each snapshot with its later outcome. Prevent duplicates or related incidents from crossing partitions. Fit any learned preprocessing using training data alone.
2. Inside `fit`, maintain a count and a vector of totals per label. After the first two normal rows the totals are $(3,5)$ and the count is 2. After the third they are $(6,6)$ and 3. Division gives $(2,2)$.
3. Store the labels in sorted order and the mean vectors in matching order. These coordinates are the learned **parameters**. Our metric and tie rule are fixed design choices. A configurable metric would be a **hyperparameter**. The simulator's gap changes the data distribution.
4. Inside `predict`, validate the feature width, subtract each center, square, sum and select the smallest distance. Ties go to the first sorted label. A prediction never updates a center.
5. Compare guesses with separately recorded outcomes. Use validation to make choices and reserve the test partition for a frozen procedure. Reusing test outcomes for tuning makes the estimate optimistic. Using the next minute's p95 as an input would leak the answer.

## 4. Mathematics

### Why an average is the fitted parameter

Each training vector $x_i$ has $d$ coordinates. Its label $y_i$ selects the class center $\mu_{y_i}$. With $n$ training samples, a per-row loss and the total objective are

$$
\ell_i=\lVert x_i-\mu_{y_i}\rVert_2^2,\qquad
J=\sum_{i=1}^n\ell_i.
$$

The [squared Euclidean distance](../../01-math-foundations/14-norms-and-distances/README.md) adds the squares of coordinate differences. Positive and negative errors cannot cancel. During training the label tells us which center to charge, even when another center is closer.

Each class and coordinate contributes a separate sum. Fix class $c$ with $n_c>0$ rows and coordinate $j$. Call its candidate center coordinate $m$. Using the [derivative of a square](../../01-math-foundations/04-calculus-for-ml/README.md),

$$
J_{cj}(m)=\sum_{i:y_i=c}(x_{ij}-m)^2
$$

$$
J'_{cj}(m)=\sum_{i:y_i=c}2(m-x_{ij})
=2n_cm-2\sum_{i:y_i=c}x_{ij}.
$$

Set the slope to zero, divide by $2n_c$ and repeat for each coordinate.

$$
\mu_{cj}=\frac{\sum_{i:y_i=c}x_{ij}}{n_c},\qquad J''_{cj}(m)=2n_c>0.
$$

The positive curvature proves this is the unique minimum for that coordinate. This [convex problem](../../01-math-foundations/18-convex-optimization/README.md) has a direct solution. The algorithm loops over rows to compute totals. It needs no optimizer steps, learning rate or epochs.

### Six rows by hand

For normal rows, queued jobs sum to $1+2+3=6$ and busy workers sum to $2+3+1=6$. For slow rows the totals are $5+6+7=18$ and $6+7+5=18$. Hence

$$
\mu_N=(6/3,6/3)=(2,2),\qquad \mu_S=(18/3,18/3)=(6,6).
$$

On normal rows the fitted squared distances are $(-1)^2+0^2=1$, $0^2+1^2=1$ and $1^2+(-1)^2=2$. Slow rows have the same offsets from their center. Total $J=1+1+2+1+1+2=8$.

For comparison, take the first row of each class as its representative. The costs in each group become $0$, $1^2+1^2=2$ and $2^2+(-1)^2=5$. Total $J=2(0+2+5)=14$. Both choices classify all six rows correctly. **The objective improves while training accuracy stays fixed.** The two representatives are a comparison point, never an initialization required by `fit`.

### One prediction and the entire decision boundary

For a new $x=(q,b)$, $D_c$ denotes squared distance to center $c$. The predicted class $\hat y$ is the label attaining the minimum. Taking a square root preserves the order of nonnegative numbers.

$$
D_c(x)=\sum_{j=1}^d(x_j-\mu_{cj})^2,\qquad \hat y=\arg\min_c D_c(x).
$$

For $(3,6)$, $D_N=(3-2)^2+(6-2)^2=1+16=17$ and $D_S=(3-6)^2+(6-6)^2=9+0=9$. We predict **slow**. These distances have no probability interpretation on their own.

The boundary consists of ties. Expand both squares on each side.

$$
(q-2)^2+(b-2)^2=(q-6)^2+(b-6)^2
$$

$$
q^2+b^2-4q-4b+8=q^2+b^2-12q-12b+72
$$

$$
8q+8b=64\quad\Longrightarrow\quad q+b=8.
$$

The line passes through the midpoint $(4,4)$ at a right angle to the segment between centers. Points above the line predict slow. The alphabetical tie rule assigns the line to normal. Other training samples can change its slope and position.

## 5. Visualization

![Two plots show the same query and a decision boundary moving from eight to ten after one new normal observation.](outputs/boundary.png)

Add one labeled normal observation at $(10,10)$. Its class total becomes $(16,16)$ and its count becomes 4. The new center is $(4,4)$, so the query now has squared distances $1+4=5$ and $9$. The boundary moves to $q+b=10$. The same query now predicts **normal**. A single unusual row can move a small class mean substantially. The original model still predicts slow.

![Validation accuracy rises with a larger class gap. Extra informative features help much more than extra noise in this simulation.](outputs/validation.png)

The [underlying measurements](outputs/validation.csv) vary class separation on the left and the information in extra columns on the right. Both bars at width two use the same result.

## 6. Build From Scratch

The [standard library implementation](centroid.py) accumulates each feature separately. The central part of `fit` divides each sum by the count of its own class.

```python
labels = tuple(sorted(totals))
centers = tuple(tuple(total / counts[c] for total in totals[c]) for c in labels)
return cls(labels, centers)
```

To follow the calculation from the [six-row file](examples/windows.csv) through prediction, [main.py](main.py) uses the following operations.

```python
X, y = hand_data()
model = NearestCentroid.fit(X, y)
distances = model.distances_squared((3, 6))
prediction = model.predict_one((3, 6))
batch = model.predict([(3, 6), (4, 4)])
```

The [JSON example](outputs/six-minute-model.json) stores the two labels, four learned coordinates, feature order, target, distance and tie policy. It belongs to the six-row example. The larger simulation trains a separate model. Reconstructing the example for inference needs no historical rows. Updating a mean incrementally would also require its previous count.

## 7. Code Explanation

| Code | Reason |
| --- | --- |
| `totals[label][j] += value` | A Python dictionary plays the role of a Java map. Each class owns its own list of sums. |
| `@classmethod` and `return cls(...)` | A factory returns a fresh fitted value. This API prevents accidental reuse of state from a previous fit. |
| `@dataclass(frozen=True)` with tuples | Similar to a Java record. Freezing fields alone would still permit mutation of a nested list. |
| `zip(..., strict=True)` | A length error must surface before silently discarding a feature or label. |
| `min(self.labels, key=distances.__getitem__)` | Like a minimum over labels with a comparator that reads the score. Sorted labels make exact ties deterministic. |
| `accuracy(actual, predicted)` | Count correct pairs and divide by the number of pairs. Empty and mismatched batches have no defined score here. |

For $n$ rows, $d$ features and $k$ classes, fitting costs $O(nd + k\log k)$ with expected constant-time dictionary lookup and sorting of labels. Training uses $O(kd)$ extra space. One prediction takes $O(kd)$ time and $O(k+d)$ scratch space. Predicting $B$ rows takes $O(Bkd)$ time plus space for $B$ output labels. The model stores $kd$ coordinates and $k$ labels.

The core expects ordinary finite Python numbers with moderate magnitudes. It rejects empty features, invalid labels, ragged rows and nonfinite distances. Multiplying just the first column by ten changes the hand query's squared distances to 116 and 900. The decision reverses. Preserving units and expected scales is part of the model contract.

## 8. Execution

Run in Windows PowerShell from the learning project root. The first two commands after the variable assignments disable site packages. They work without any third-party imports.

```powershell
$lab = '.\02-ml-fundamentals\01-what-is-machine-learning'
$python = '.\.venv\Scripts\python.exe'
& $python -B -S "$lab\main.py"
& $python -B -S -m unittest discover -s $lab
& $python -B -m unittest discover -s $lab -v
```

The [optional dependencies](requirements.txt) were already available for the recorded run. In a fresh environment, install them with `& $python -m pip install -r "$lab\requirements.txt"`. Run the demo before rendering the figures so the validation CSV exists.

```powershell
& $python -B "$lab\compare.py"
& $python -B "$lab\figures.py"
```

### Recorded service experiment

[The simulator](experiments.py) generates 280 training, 60 validation and 60 test examples with seeds 11, 12 and 13. Every partition is balanced. Independent examples can share the same two counts. A repeated pair of numbers need not describe the same episode.

For each informative column, count successes in ten independent draws. For gap $g$, success probabilities are $0.4-g/20$ for normal and $0.4+g/20$ for slow. Expected counts differ by $10(2g/20)=g$. At $g=4$, the expectations are 2 and 6. A noise column always uses 0.4. This is a controlled way to generate overlapping observations conditional on known labels. No label is supplied to the prediction call.

```text
normal: (2.093, 2.107)
slow: (6.029, 5.957)
Train: 96.79%
Validation: 96.67%
Test: 59/60 = 98.33%
Test random: 40.00%
Test majority: 50.00%
Test queue rule: 88.33%
Miss 31: (4.0, 5.0) predicted slow, actual normal
```

One error in 60 gives $59/60=0.98333\ldots$. The queue rule got 53 right. The model got six more right, a gain of 10 percentage points. A seeded random draw from training frequencies got 24 right. Its expected accuracy is 50% on this balanced task. Always predicting the first most frequent training class gave 30 correct. The model uses the relationship between the two counts and the label. The first two baselines discard both counts.

For the missed row, the unrounded fitted centers give squared distances about 12.006 to normal and 5.031 to slow. A correct calculation can still produce a false alarm. These distributions overlap.

### Controlled experiments and checks

- With less separation we expect more overlap. Across 20 paired validation runs, the average was 48.50% at gap zero, 82.25% at gap two and 97.25% at gap four. The test partition played no role in this sweep.
- At gap two, increasing the width from two to 32 raised accuracy to 100% when every column carried signal. Keeping two informative columns and adding 30 noise columns gave 81.58%. Each setting reuses the first two columns. The small difference from 82.25% is one simulation result.
- On crossed classes, normal points $(1,1),(7,7)$ and slow points $(1,7),(7,1)$ share center $(4,4)$. Every prediction ties. The model gets 50% even in training. This is an example of **underfitting**.
- All 38 [model](tests/test_centroid.py) and [experiment](tests/test_experiments.py) tests passed in each environment. They include all 121 integer combinations in the hand example's domain, invalid inputs, ties, replay, reproducibility and objective checks. Each test counts once.

## 9. Production Approach

[compare.py](compare.py) checks learned centers and predictions against NumPy and [scikit-learn NearestCentroid](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.NearestCentroid.html) with Euclidean distance, uniform priors and no shrinkage. Unlike our factory, scikit-learn fits an estimator instance in place. The same prediction contract can sit behind either implementation.

```python
offsets = queries[:, None, :] - centers[None, :, :]
squared = (offsets**2).sum(axis=2)
predictions = labels[squared.argmin(axis=1)]
```

Broadcasting pairs every query with every center. Shape $(B,k,d)$ becomes $(B,k)$ after summing features and $(B,)$ after choosing one class per row. NumPy moves the loops into compiled operations at the cost of an $O(Bkd)$ intermediate array. Bound memory by batching large requests. The two libraries agreed with Python on 1,200 generated predictions across 24 fits and both hand queries. The largest observed center discrepancy was zero.

**Generalization** means performing well on future examples from the intended population. A large training advantage over validation can signal overfitting, leakage or a changed population. Bias describes systematic error from model assumptions. Variance describes sensitivity to the training sample. Some outcomes remain uncertain given the observed inputs. The standard squared-error decomposition concerns expected squared prediction error. Adding those terms does not directly decompose classification accuracy. Later lessons cover cross-validation, model complexity and regularization.

For a Java service, validate named counts, order and units before converting to a vector. Inject an immutable fitted model into a Python prediction handler. Keep the model version with the response. Observe subsequent outcomes, workload shifts, missed events and warning volume. Split future evaluations chronologically and group related incidents. A model trained on balanced synthetic examples cannot establish live benefit.

## 10. Real World Applications

The same method classified three flower species using the four measurements in [Iris](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html). The comparison used 90 training, 30 validation and 30 test rows, stratified by species. All implementations agreed. Validation and test each gave 28/30 correct. Random guessing from training labels got 9/30 on test. The larger simulator and Iris serve different purposes and their accuracies are not directly comparable.

A centroid is a useful starting point for compact groups on comparable scales. Several separated groups within one class, a curved boundary, outliers and unequal costs can all defeat this rule. No algorithm wins on every possible task. For exact conversions or an observed threshold use direct code. For a forecast, compare with a simple working policy and document the cost of errors in the [decision record](outputs/problem-framing.md).

### Course alignment

The [phase instructions](https://aiengineeringfromscratch.com/phase/ml-fundamentals), [lesson page](https://aiengineeringfromscratch.com/learn/ml-fundamentals/what-is-machine-learning) and [repository notes](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/02-ml-fundamentals/01-what-is-machine-learning/docs/en.md) introduce the same classifier. The [pinned reference](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/02-ml-fundamentals/01-what-is-machine-learning) was read locally. Its full Python demo uses 300 samples and a training-frequency baseline. The shorter page example uses 200 samples and uniform guesses. The reference demo varies separation, feature count and class count. This lab adds a deterministic service rule, a held-out validation experiment, a noise control and a reusable framing guide. The reference had no separate software tests.

[Previous · Stochastic Processes](../../01-math-foundations/22-stochastic-processes/README.md) · [Next · Linear Regression from Scratch](../02-linear-regression/README.md)
