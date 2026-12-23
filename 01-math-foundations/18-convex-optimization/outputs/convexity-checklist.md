# Convexity and optimality checks

[Lesson](../README.md) · [Numerical probes](../curvature.py) · [Constraint checks](../constraints.py)

## Name the decision variables first

- List the parameters that move, the fixed data and the objective domain. Record units and any discrete choices.
- Write a minimization problem with a convex objective over a convex feasible set. A standard sufficient representation uses affine equalities and convex inequalities in the form g ≤ 0.
- A failed composition rule means the expression needs more analysis. Algebraic cancellation or a different constraint representation may simplify it.
- Recheck convexity after a change of variables. Squared loss is convex in a linear prediction with fixed features. A product of two trainable factors changes that question.

## Find evidence of the right strength

| Evidence | What it establishes | Limit |
| --- | --- | --- |
| A verified point above a chord | A counterexample on the tested domain | Check scale and rounding |
| No sampled violations | A reproducible search result | Leaves untested points |
| Hessian with negative directional curvature at an interior point | Failure of convexity on a neighborhood | Requires a twice differentiable objective there |
| Positive semidefinite Hessian everywhere on an open convex domain | Convexity | A semidefinite Hessian does not decide uniqueness |
| Positive definite Hessian everywhere on an open convex domain | Strict convexity | A minimum still needs to exist |
| Uniform positive lower curvature bound | Strong convexity on that domain | A restricted, open domain can exclude the minimizer |
| Sum or pointwise maximum of convex functions | Convexity on the common convex domain | A corner can prevent ordinary differentiation |
| Convex function composed with an affine map | Convexity in the input | A nonlinear map needs a separate argument |

For differentiable convex functions, the tangent plane bounds the graph from below. A zero gradient gives a global minimum in the unconstrained case. On a boundary use feasible directions or a constraint certificate. Equality multipliers have no sign restriction.

## Select a method

| Structure | Candidate | Check |
| --- | --- | --- |
| Smooth quadratic with positive definite Hessian | Direct solve or conjugate gradient | Rank, conditioning, true residual |
| Smooth objective with inexpensive gradients | Gradient descent or L-BFGS | Step size, line search, gradient and loss |
| Small smooth problem with reliable curvature | Damped Newton | Descent direction, factorization, accepted step |
| Convex set with a cheap projection | Projected gradient | Projected step, feasibility and optimality |
| Smooth loss plus an L1 penalty | Proximal gradient | Shrinkage and subgradient conditions |
| Smooth nonlinear constraints | SLSQP or a suitable constrained solver | Solver status, feasibility and multipliers |
| Large nonconvex model | Mini-batch first-order methods | Several starts, validation and stability |

## Audit the returned point

1. Recompute the objective and all constraints directly at the reported point.
2. For smooth convex programs, check stationarity, primal feasibility, signs of inequality multipliers and complementary slackness. These conditions are sufficient. A constraint qualification such as Slater's condition supplies standard necessity and strong-duality guarantees.
3. Use a dual lower bound with feasible multipliers and compare it with a feasible primal value. In the lab, the infeasible point (3, 3) with multiplier zero gives a misleading zero difference when the budget is four.
4. Separate a reached loss threshold from a small gradient, a failed line search and an exhausted iteration budget. Record the scale and stopping rule.
5. Compare derivatives analytically, by finite differences or with automatic differentiation. An accurate gradient does not certify a global minimum.
6. Report the model's scope and evaluate predictive behavior separately. A mathematically optimal fit can make poor predictions on new workloads.
