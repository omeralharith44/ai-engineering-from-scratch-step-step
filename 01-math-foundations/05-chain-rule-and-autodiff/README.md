# 05 · Chain Rule & Automatic Differentiation

[Phase 01](../../ROADMAP.md#phase-01) · [Trace](main.py) · [Engine](autodiff.py) · [Models](network.py) · [PyTorch checks](compare.py) · [Debugging guide](outputs/skill-autodiff.md)

## 1. The problem

[Lesson 04](../04-calculus-for-ml/README.md) fitted a line using derivatives written specifically for the model. The first batch gave mean squared error 5 and gradients (−10, −4). Keep those numbers as a reference. The goal is to reproduce them by recording elementary operations, then train a nonlinear network with the same engine.

A correct prediction can hide a broken derivative. In the [disconnected-weight test](tests/test_network.py), copying the number inside a weight into a new leaf preserves every prediction and the loss of 5. The gradient on the original weight becomes zero. The model can still move the bias, making the bug harder to notice.

## 2. The concept

A **local derivative** describes how one operation responds to one of its direct inputs, with other inputs fixed. A **gradient at a node** describes how the final scalar objective responds to that node.

Suppose a weight changes a prediction three times as fast as the weight changes. If one additional unit of prediction changes loss locally at a rate of −6, the combined rate is −6 × 3 = −18 per unit of weight. If the same weight appears in several branches, each branch contributes a rate and those contributions add.

For u = g(x) and y = f(u), a small change Δx gives Δu ≈ g′(x)Δx. In turn Δy ≈ f′(u)Δu. Substitution gives Δy ≈ f′(g(x))g′(x)Δx. Taking the limit at a differentiable point yields the chain rule.

```math
\frac{dy}{dx}=\frac{dy}{du}\frac{du}{dx}=f'(g(x))g'(x)
```

The prime denotes a derivative. Evaluate the outer slope at the intermediate value u and the inner slope at x. The argument matters. For example, sin(x²) has slope cos(x²) × 2x. At x = 2 radians are used inside sine, u = 4, and the slope is 4 cos(4) ≈ −2.614574.

## 3. Under the hood

A **computational graph** connects each operation to its inputs. It is directed and acyclic because each new result uses previously available values. A **leaf** is an input with no producing operation in this graph. A shared leaf can have many consumers.

1. **Forward pass.** Evaluate the expression. Each result stores its numerical value and one edge per differentiable operand use. Each edge holds the input object and its local slope evaluated at the forward values.
2. **Topological order.** Visit dependencies before their consumers. An explicit stack avoids a recursion limit. Object identity keeps equal-valued inputs distinct. Schedule each node once.
3. **Reverse pass.** Seed the scalar output with 1 because dL/dL = 1. Visit consumers before their dependencies. Multiply the incoming gradient by the local slope on each edge, then add that contribution to its parent.
4. **Update.** Read the parameter gradients and create the next parameter tuple. Build a fresh graph for the next forward evaluation. Calling `backward()` alone leaves all forward values unchanged.

The graph records a particular execution. It can change with data-dependent control flow. A numeric constant contributes to a local derivative but needs no gradient buffer here. Wrapping an input in `Value` requests a path back to it.

## 4. Mathematics

### One path from a single weight

With input 3 and the fixed contribution 4, let a = 3w, p = a + 4, r = p − 10 and S = r². Here p is the prediction, r is the signed residual and S is the squared error of a single example.

| Node | Forward at w = 1 | Local slope toward its input | Derivative of S at the node |
|---|---:|---:|---:|
| S = r² | (−3)² = 9 | 2r = −6 | 1 |
| r = p − 10 | 7 − 10 = −3 | 1 | 1 × (−6) = −6 |
| p = a + 4 | 3 + 4 = 7 | 1 | −6 × 1 = −6 |
| a = 3w | 3 × 1 = 3 | 3 | −6 × 1 = −6 |
| w | 1 | Leaf | −6 × 3 = −18 |

Thus the derivative at w is −18. The output of a square is positive here, while its local slope is negative. Store the sign of the residual.

### Two rows and shared parameters

Use ŷ = wx + b with weight w = 1 and bias b = 4. Both rows use the same two leaf objects. Define rᵢ = wxᵢ + b − yᵢ for input xᵢ and target yᵢ. Let qᵢ = rᵢ² and L = (q₁ + q₂)/2.

```math
\frac{\partial L}{\partial w} =
\sum_{i=1}^{2}
\underbrace{\frac{\partial L}{\partial q_i}}_{1/2}
\underbrace{\frac{\partial q_i}{\partial r_i}}_{2r_i}
\underbrace{\frac{\partial r_i}{\partial w}}_{x_i}
\quad
\frac{\partial L}{\partial b} =
\sum_{i=1}^{2}\frac{1}{2}(2r_i)(1)
```

The symbol ∂ holds the other parameters fixed. The sum adds all paths to the same parameter. Each square receives 1/2 from the mean.

| Input and target | Prediction | Residual | Square | ∂L/∂rᵢ | Contribution to w | Contribution to b |
|---|---:|---:|---:|---:|---:|---:|
| (1, 6) | 1 × 1 + 4 = 5 | −1 | 1 | 0.5 × (−2) = −1 | −1 × 1 = −1 | −1 × 1 = −1 |
| (3, 10) | 1 × 3 + 4 = 7 | −3 | 9 | 0.5 × (−6) = −3 | −3 × 3 = −9 | −3 × 1 = −3 |

The loss is (1 + 9)/2 = 5. The weight receives −1 − 9 = −10. The bias receives −1 − 3 = −4. A simultaneous update at rate 0.05 gives (1 − 0.05 × (−10), 4 − 0.05 × (−4)) = (1.5, 4.2). Re-evaluate both rows to obtain (0.3² + 1.3²)/2 = (0.09 + 1.69)/2 = 0.89.

### Reuse and local rules

For y = x × x + x at x = 3, the output is 3 × 3 + 3 = 12. The first product slot contributes 3, the second contributes 3 and the direct addition contributes 1. This gives dy/dx = 7. Each multiplication slot must survive even when both point to the same x.

For a node z, write g = ∂L/∂z. A contribution sent to input a is g × ∂z/∂a. Constants are omitted from the graph.

| Operation z | Contribution to a | Contribution to b |
|---|---|---|
| a + b | g | g |
| a − b | g | −g |
| ab | gb | ga |
| a / b | g / b | −ga / b², b ≠ 0 |
| aⁿ, constant exponent | gn aⁿ⁻¹ where defined | |
| exp(a) | gz | |
| log(a) | g / a for a > 0 | |
| sin(a) | g cos(a) | |
| tanh(a) | g(1 − z²) | |
| ReLU(a) | g for a > 0, zero for a < 0 | |

At the ReLU corner, the one-sided slopes disagree. This lab chooses zero at a = 0, matching the comparison run. For a constant exponent of zero the engine returns the constant 1 and a zero derivative. It rejects non-real powers and nonfinite local slopes.

### Forward mode and reverse mode

The **forward pass** computes values in either mode. **Forward-mode differentiation** also carries the derivative in one chosen input direction. A dual number stores a value a and a tangent u as a + uε. The formal symbol ε obeys ε² = 0. It is distinct from a small finite-difference step.

```math
(a+u\epsilon)(b+v\epsilon)=ab+(ub+av)\epsilon+uv\epsilon^2=ab+(ub+av)\epsilon
```

At x = 2, the pair (2, 1) means the current input is 2 and its rate with respect to itself is 1. Multiplying the pair by itself gives (4, 1 × 2 + 2 × 1) = (4, 4). Applying sine gives (sin(4), 4 cos(4)). The reverse engine starts with 1 at the output, passes cos(4) to the square, and adds two contributions of 2 cos(4) at x.

For the line loss, seed (w, b) with rates (1, 0) for the weight derivative or (0, 1) for the bias derivative. A rate pair (2, −3) yields the directional rate (−10) × 2 + (−4) × (−3) = −8. Reverse mode uses a single sweep for both parameters when the output is one scalar.

### A neuron with five differentiable inputs

Set z = w₁x₁ + w₂x₂ + b and y = max(0, z). At (w₁, w₂, x₁, x₂) = (0.5, −1.5, 3, 2), z = 1.5 − 3 + b. With b = 0.1 we get −1.4 and zero gradients. With b = 2.5 we get 1 and the five derivatives in the order (w₁, w₂, x₁, x₂, b) are (3, 2, 0.5, −1.5, 1). The PyTorch comparison also tests b = 1.5, exactly at the corner.

## 5. Visualization

The arrows below follow the reverse pass. The multiplication by 0.5 happens once on each route. The two branches meet again at the shared weight and bias.

```mermaid
flowchart TD
    L["Mean loss 5 · seed 1"] -->|"× 0.5"| A["First square · gradient 0.5"]
    L -->|"× 0.5"| B["Second square · gradient 0.5"]
    A -->|"× -2"| R["First residual · gradient -1"]
    B -->|"× -6"| S["Second residual · gradient -3"]
    R -->|"× 1 gives -1"| W["Weight · total -10"]
    S -->|"× 3 gives -9"| W
    R -->|"× 1 gives -1"| C["Bias · total -4"]
    S -->|"× 1 gives -3"| C
```

The [debugging guide](outputs/skill-autodiff.md) follows one branch in both directions.

## 6. Build from scratch

The [scalar engine](autodiff.py) provides reverse mode through `Value` and a smaller forward mode through `Dual`. The following expression uses ordinary Python syntax and the overloaded operators on these objects.

```python
from autodiff import Value
from network import line_loss

weight = Value(1.0)
bias = Value(4.0)
loss = line_loss(weight, bias)
loss.backward()
print(loss.data, weight.grad, bias.grad)
```

It prints `5.0 -10.0 -4.0`. The loss function contains arithmetic alone. It has no hand-coded derivative for the line.

### Training XOR

The four rows of the exclusive-or truth table use +1 when the bits differ and −1 when they agree. A single affine score cannot separate them by sign. For negative scores at (0, 0) and (1, 1), the sum of those two scores must be negative. For positive scores at (0, 1) and (1, 0), their sum must be positive. Both sums equal w₁ + w₂ + 2b for an affine model. A nonlinear hidden layer removes this constraint.

The [network](network.py) consists of four hidden neurons and one output neuron. Each computes a weighted sum plus a bias, followed by tanh. The function tanh(z) = (exp(z) − exp(−z)) / (exp(z) + exp(−z)) produces a signed value between −1 and 1 for finite real inputs. A score is interpreted by its sign. A score of zero counts as a miss.

- Four hidden neurons each have two weights and one bias. That is 4 × 3 = 12 parameters.
- One output neuron has four weights and one bias. That is 5 more, giving 17 in total.
- A private generator uses seed 42, independent weights sampled uniformly from [−1, 1] and zero biases. All four rows share the same parameter objects within each forward graph.
- The training objective is mean squared error over four rows. The reference run uses a sum and learning rate 0.05. The mean gradient is one quarter as large, so the lab uses rate 4 × 0.05 = 0.20 for equivalent updates.

## 7. Code explanation

### Recording an operation

For a product of two tracked values, the derivative with respect to either operand equals the other operand. The returned object retains both uses.

```python
edges = ((self, other.data), (other, self.data))
return Value(self.data * other.data, edges)
```

In Python, `a * b` dispatches to `__mul__`. The reflected operation `__rmul__` allows `3 * a`. A Java implementation could expose `a.multiply(b)` with explicit methods. The graph needs object identity even for nodes holding the same number. Python's plain `Value` class keeps identity-based equality and hashing. A Java record comparing fields by value would need special attention here.

### Scheduling a shared dependency

The stack stores a node and whether its dependencies have been scheduled. The first visit schedules a later completion and pushes the parents. The completion appends the node to the order. Reverse traversal then handles an operation before each of its parents.

```python
for node in order:
    node.grad = 0.0
self.grad = seed
for node in reversed(order):
    for parent, local_slope in node._edges:
        parent.grad += node.grad * local_slope
        _finite(parent.grad)
```

For u = x² and L = u + (3u + 2)², one route reaches u immediately and another passes through the square. At x = 2 the contributions to u are 1 and 2 × 14 × 3 = 84. Wait for the total of 85 before sending 85 × 4 = 340 to x. The [graph tests](tests/test_autodiff.py) include this case and a chain of 3,000 additions.

With V nodes and E operand uses, scheduling and reverse propagation together take O(V + E) time. The graph stores O(V + E) data. For these bounded-arity operations the traversal needs O(V) temporary space. With P independent parameters, central differences use 2P function evaluations. Forward mode without batching needs P directions for every coordinate derivative of one scalar loss. Reverse mode computes them together after one recorded forward evaluation.

## 8. Execution

Use Windows PowerShell at the learning project root. Core commands require only the standard library. The detailed run disables site packages.

```powershell
$lab = '.\01-math-foundations\05-chain-rule-and-autodiff'
$python = '.\.venv\Scripts\python.exe'
& $python -B "$lab\main.py"
& $python -B -S "$lab\main.py" --details
& $python -B -m unittest discover -s $lab -v
```

Default output

```text
Lesson 04 | w=1 b=4 mean loss=5
x=1 | error=-1 dL/dr=-1 dw contribution=-1 db contribution=-1
x=3 | error=-3 dL/dr=-3 dw contribution=-9 db contribution=-3
Reverse | dw=-10 db=-4
Forward | dw=-10 db=-4
Central | dw=-10.000000 db=-4.000000
After update | w=1.5 b=4.2 mean loss=0.89
XOR | 17 initial gradients | max absolute difference=4.70e-11
step=  0 | mean loss=1.037266
step= 20 | mean loss=0.729157
step= 60 | mean loss=0.150270
step=100 | mean loss=0.043593
input=(0, 0) target=-1 score=-0.8528
input=(0, 1) target=+1 score=+0.7713
input=(1, 0) target=+1 score=+0.8011
input=(1, 1) target=-1 score=-0.7533
Correct signs on training rows = 4/4
```

![Sign regions after zero, twenty and one hundred updates](outputs/xor.svg)

The fill shows the sign of the actual network score at 85 × 85 grid samples per panel. Dark markers show the training labels. The point at (1, 1) still has a positive score of about 0.0413 after 20 updates. At the final step both equal-bit inputs have negative scores. All four points were used during training. The colors between them illustrate the fitted function. There are no labeled intermediate examples.

All 37 [engine](tests/test_autodiff.py) and [model](tests/test_network.py) tests passed with and without site packages. The tests cover repeated operands, distinct leaves of equal value, deep graphs, disconnected weights, derivative domains, simultaneous updates, agreement at multiple parameter settings and the truth table.

## 9. Production approach

The [optional comparison](compare.py) uses the [PyTorch dependency](requirements.txt) in CPU double precision. It constructs a matrix implementation independent of the scalar neuron loops and compares the initial state plus every update.

```powershell
& $python -B "$lab\compare.py"
```

```text
PyTorch 2.15.0+cpu | CPU float64
Line | leaf gradients after fresh graphs = (-10, -4), (-20, -8), reset, (-10, -4)
ReLU | all five gradients matched below, at and above zero
XOR | gradcheck passed | 101 states matched for scores, loss, 17 parameters and gradients
```

The [PyTorch autograd notes](https://docs.pytorch.org/docs/stable/notes/autograd.html) describe the dynamic graph built while tensor operations run. Scalar [backward](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.backward.html) starts with an implicit unit seed. Leaf gradients can accumulate across calls. In the comparison each call builds a fresh expression using the same leaf tensor. Clearing `theta.grad` before the third call restores the original result. In a typical training loop, call `optimizer.zero_grad()` before independent steps and `optimizer.step()` after computing gradients.

The teaching engine deliberately resets all reachable gradients at the start of each call. It stores scalar slopes as floats, so it supports first-order derivatives only. The forward-mode subset implements addition, subtraction, multiplication, sine and tanh. The lab has no tensor broadcasting, device management or higher-order graph construction.

For gradient checks, hold inputs fixed, select smooth test points and compare against central differences at a scale-appropriate step. Here h = 1e−5 and all 17 initial checks use 34 extra forward evaluations. The tensor comparison also runs PyTorch gradcheck. In-place edits, a detached tensor used to build a loss, or an inconsistent reduction can invalidate an otherwise plausible comparison.

## 10. Real-world applications

- **Shared weights.** Reusing a parameter across rows or positions creates multiple gradient contributions. The same addition rule applies to branches that share an intermediate result.
- **Custom objectives.** Compare a new loss against a small numerical check before relying on a long training run. Inspect individual parameter gradients when the forward loss looks correct.
- **Serving predictions.** Training needs a graph to differentiate through. A Java prediction service usually needs only the forward function, the trained parameters and the exact feature and output conventions. This lab stops at CPU training and verification.

[Course lesson](https://aiengineeringfromscratch.com/learn/math-foundations/chain-rule-and-autodiff) · [Reference implementation](https://github.com/rohitg00/ai-engineering-from-scratch/blob/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/05-chain-rule-and-autodiff/code/autodiff.py)

[Previous · Calculus for ML — Derivatives & Gradients](../04-calculus-for-ml/README.md) · [Next · Probability & Distributions](../06-probability-and-distributions/README.md)
