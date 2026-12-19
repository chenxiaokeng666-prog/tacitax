# Solvers

tacitax works with any solver JAX can trace. For most uses we suggest
[optimistix](https://github.com/patrick-kidger/optimistix), which has Newton, chord, dogleg,
Levenberg-Marquardt and fixed-point solvers that run on CPU and GPU.

optimistix already differentiates implicitly. Wrapping it in `implicit` adds sparsity
detection. Install it separately with `pip install optimistix`.

## Newton and related methods

```python
import jax
import jax.numpy as jnp
import optimistix as optx
from tacitax import implicit, jacobian_sparsity

with jax.enable_x64(True):
    M = jnp.array([[4.0, 1.0, 0.5], [1.0, 5.0, 1.0], [0.2, 2.0, 6.0]])


def residual(u, x):
    return M @ u + 0.1 * u**3 - x


def solve(x):
    solver = optx.Newton(rtol=1e-10, atol=1e-10)
    sol = optx.root_find(residual, solver, jnp.zeros(3), x, max_steps=50, throw=False)
    error = jnp.abs(residual(sol.value, x)).max()
    converged = (sol.result == optx.RESULTS.successful) & (error < 1e-8)
    return sol.value, {"converged": converged, "steps": sol.stats["num_steps"]}


f = implicit(solve, residual, has_aux=True)
with jax.enable_x64(True):
    u, aux = jax.vmap(f)(jnp.ones((4, 3)))
    bool(aux["converged"].all())  # => True
```

Two details matter:

- **`throw=False`** makes a failed solve return its flag instead of raising from compiled
  code.
- **Check the residual as well as the result.** It confirms that the equations are satisfied,
  whatever test the solver used to stop.

To change method, replace `optx.Newton` with `optx.Chord`, `optx.Dogleg` or
`optx.LevenbergMarquardt`. Newton is a good first choice. Dogleg and Levenberg-Marquardt are
meant to cope better with poor starting points. Chord reuses one Jacobian, so its steps are
cheaper, but it needs a better start.

`optx.Newton` accepts bounds through `root_find`'s `options={"lower": ..., "upper": ...}`,
which clip each unknown.

## Block Gauss-Seidel

Write one sweep through the blocks as a function returning the updated unknowns, and find its
fixed point. The residual given to `implicit` stays the same.

```python
def sweep(u, x, relaxation=0.8):
    first = jnp.linalg.solve(M[:2, :2], x[:2] - M[:2, 2] * u[2] - 0.1 * u[:2] ** 3)
    last = (x[2] - M[2, :2] @ first - 0.1 * u[2] ** 3) / M[2, 2]
    return u + relaxation * (jnp.append(first, last) - u)


def solve_gs(x):
    solver = optx.FixedPointIteration(rtol=1e-10, atol=1e-10)
    sol = optx.fixed_point(sweep, solver, jnp.zeros(3), x, max_steps=200, throw=False)
    return sol.value, {"converged": sol.result == optx.RESULTS.successful}


gs = implicit(solve_gs, residual, has_aux=True)
with jax.enable_x64(True):
    bool(jnp.allclose(gs(jnp.ones(3))[0], f(jnp.ones(3))[0]))  # => True
```

Relaxation is the last line of the sweep. The derivatives and sparsity match Newton's, because
both come from the residual:

```python
def many(x):
    return jax.vmap(gs)(x.reshape(4, 3))[0].ravel()


with jax.enable_x64(True):
    jacobian_sparsity(many, jnp.ones(12)).nnz  # => 36
```

## Nested solves

A residual may call another function made by `implicit`. Derivatives and sparsity pass through
both levels.

## A full example

[`tacitax.examples.sellar`](../src/tacitax/examples/sellar.py) uses optimistix's Newton solver inside an
optimization, and compares it with and without sparse derivatives.
