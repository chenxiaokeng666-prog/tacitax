# Nonlinear programs

Optimizers such as IPOPT and Uno accept sparse constraint Jacobians and sparse Lagrangian
Hessians. This page builds both for a small optimal control problem whose time steps are
implicit solves.

## The problem

Steer $\dot{s} = -s^3 + c$ from $s = 1$ to $s = 0.2$ in one second with the least control
effort. Each step uses the backward Euler method, so its end state is defined implicitly.

```python
import jax
import jax.numpy as jnp
import numpy as np
from tacitax import hessian, implicit, jacobian

N = 20
H = 1.0 / N


def residual(u, start, control):
    return u - start - H * (control - u**3)


def solve(start, control):
    def newton(_, u):
        return u - residual(u, start, control) / (1 + 3 * H * u**2)

    return jax.lax.fori_loop(0, 10, newton, start)


step = implicit(solve, residual)
```

The variables are the state at the start of each step, then the controls. The constraints make
each step end where the next one starts, and the last one end at 0.2:

```python
def objective(x):
    return H * (x[N:] ** 2).sum()


def constraints(x):
    starts, controls = x[:N], x[N:]
    ends = jax.vmap(step)(starts, controls)
    return ends - jnp.append(starts[1:], 0.2)


def lagrangian(x, sigma, lam):
    return sigma * objective(x) + lam @ constraints(x)
```

## The derivatives

```python
with jax.enable_x64(True):
    x0 = jnp.concatenate([jnp.linspace(1.0, 0.2, N), jnp.zeros(N)])
    lam0 = jnp.ones(N)

    grad = jax.jit(jax.grad(objective))
    cons = jax.jit(constraints)
    jac = jax.jit(jacobian(constraints, x0))
    hess = jax.jit(hessian(lagrangian, x0, 1.0, lam0, tril=True))

    jac(x0).nse  # => 59
    hess(x0, 1.0, lam0).nse  # => 60
```

The Jacobian has 59 nonzeros out of 800 entries. The Hessian's lower triangle has 60 out of
820.

## Connecting to IPOPT

[cyipopt](https://github.com/mechmotum/cyipopt) takes an object with the methods below. Values
must come in the same order as the structure, and tacitax keeps that order fixed.

```python
class Control:
    def objective(self, x):
        return float(objective(x))

    def gradient(self, x):
        return np.asarray(grad(x))

    def constraints(self, x):
        return np.asarray(cons(x))

    def jacobianstructure(self):
        rows, cols = np.asarray(jac(x0).indices).T
        return rows, cols

    def jacobian(self, x):
        return np.asarray(jac(x).data)

    def hessianstructure(self):
        rows, cols = np.asarray(hess(x0, 1.0, lam0).indices).T
        return rows, cols

    def hessian(self, x, lam, sigma):
        return np.asarray(hess(x, sigma, lam).data)
```

Fix the initial state with equal bounds, and solve:

```py
import cyipopt

lower = np.full(2 * N, -10.0)
upper = np.full(2 * N, 10.0)
lower[0] = upper[0] = 1.0

# Creating the problem and solving it both call the methods above.
with jax.enable_x64(True):
    nlp = cyipopt.Problem(
        n=2 * N,
        m=N,
        problem_obj=Control(),
        lb=lower,
        ub=upper,
        cl=np.zeros(N),
        cu=np.zeros(N),
    )
    x, info = nlp.solve(np.asarray(x0))
```

## Using Uno

Uno's Python interface, `unopy`, needs the same pieces, passed as functions.
[`tacitax.examples.sellar`](../src/tacitax/examples/sellar.py) uses it, and compares the result with JAX's
dense derivatives.

![XDSM of the chain: each station is an independent solve, and a link constraint compares neighbors.](images/sellar_chain.svg)

## Practical notes

- **Supply the Hessian.** Second derivatives usually reduce the number of iterations, and the
  sparse Hessian costs only a few products.
- **Check convergence of the inner solves.** A failed solve gives the optimizer a wrong value
  without warning. [Return a flag](implicit-solves.md#reporting-convergence) and test it in
  the callbacks.
- **Solve tightly.** Make inner tolerances well below the optimizer's.
- **Each callback repeats the solves.** If they dominate the cost, compute several results in
  one jitted function and cache them by `x`.
- **On a GPU**, only these arrays move to the CPU at each iteration. Time both: for small
  problems the CPU is often faster.
