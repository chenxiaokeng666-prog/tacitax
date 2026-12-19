# How it works

## First derivatives

A converged solve satisfies $R(u, x) = 0$. Differentiating gives

$$
\frac{\partial R}{\partial u}\, \dot{u} = -\frac{\partial R}{\partial x}\, \dot{x}.
$$

`implicit` registers this as a JAX `custom_jvp` rule. The linear solve goes through
`lax.custom_linear_solve`, which JAX can transpose, so the one rule also provides reverse
mode. JAX can differentiate the rule itself, which provides second derivatives.

A `custom_vjp` rule would not do. JAX cannot apply forward mode to it, and forward mode is
often the cheaper way to compute a colored Jacobian.

The dense default factors $\partial R / \partial u$ once. All columns of a Jacobian, and the
transposed solves, reuse the factors.

## Why tracing a solver loses the sparsity

asdex finds a pattern by following which inputs reach which outputs through a function's
operations. In a solver, that path runs through a loop and dense linear algebra, where
everything appears to depend on everything. A custom derivative rule doesn't help, because
detection traces the original function, not the rule.

## The Jacobian pattern

For detection only, tacitax replaces each solve with a simple function that has the right
pattern. It runs asdex on the residual, which contains no iterations, to get the patterns of
$\partial R/\partial u$ and $\partial R/\partial x$. Then it combines them:

1. **Match** each unknown with an equation that contains it. If that is impossible, the system
   is structurally singular and an error is raised.
2. **Build a graph** in which unknown $i$ points to the unknowns in its matched equation.
3. **Follow it.** Unknown $i$ depends on every input in every equation reachable from $i$.

This is the pattern of $(\partial R/\partial u)^{-1}\, \partial R/\partial x$. Independent
blocks stay independent, and sequential coupling gives a triangular pattern.

To find the solves, `implicit` marks each one in the traced program together with its
residual. `vmap` transforms both alike, so batched solves need no special treatment.

## The Hessian pattern

Differentiating $R(u(x), x) = 0$ twice shows that the curvature of $u$ comes from the curvature
of the residual equations, passed through the same inverse. With $w = (u, x)$:

$$
\ddot{u} = -\left(\frac{\partial R}{\partial u}\right)^{-1}
\left[ \dot{w}^T\, \frac{\partial^2 R}{\partial w^2}\, \dot{w} \right].
$$

So tacitax finds the pairs of variables that each residual equation is curved in. Every
unknown that depends on the equation inherits those pairs. A residual that is linear in $w$
has none, so the solve has no curvature.

Equations that share no variables are analyzed together to save time. Variables that appear in
more than 32 equations, such as a final time, are set aside when grouping.

## What the patterns guarantee

Patterns are **structural**: they hold for any input values, given the
[captured constants](sparse-derivatives.md#captured-values-are-part-of-the-pattern). They are
built never to omit an entry that can be nonzero, provided asdex's own detection is
conservative. The test suite checks this against numerical derivatives of random systems. One
known exception is a function whose
[custom derivative rule](sparse-derivatives.md#custom-derivative-rules-can-be-missed) disagrees
with its operations.

They can contain extra entries:

- entries that cancel numerically, which structure alone cannot reveal
- Hessian entries from solved unknowns that the function never uses
- Hessian pairs where both variables appear in more than 32 equations
- everything entering a `scan`, `while_loop` or `cond` that contains a solve

Extra entries cost time, not accuracy.

## Coloring

Columns that share no row can be computed with one product. asdex groups them by graph
coloring, and the number of colors is the number of products. Hessians use their symmetry to
need fewer. For local collocation, the number of colors depends on the size of a segment, not
on how many there are.
