# tacitax

tacitax gives solvers written in JAX two things:

- **Implicit derivatives.** JAX differentiates the equations a solver satisfies, not its
  iterations. Forward mode, reverse mode and second derivatives all work.
- **Sparsity through solves.** It finds the structure of Jacobians and Hessians of functions
  that contain solves, so they can be computed with a few products instead of one per
  variable.

The second is why this package exists. Sparsity detectors trace a function's operations, and
a solver's iterations appear to couple everything to everything. tacitax reads the
structure from the residual instead.

It has no solvers of its own. It works with any solver JAX can trace, and fits well with
[optimistix](solvers.md). Sparse differentiation is built on
[asdex](https://github.com/adrhill/asdex). The idea of wrapping a solver and its residual
comes from [ImplicitAD.jl](https://github.com/byuflowlab/ImplicitAD.jl).

## Installation

```
pip install tacitax
```

This includes optimistix and Uno, which the examples use.

It needs Python 3.12 or later and JAX 0.11. JAX 0.12 is excluded until asdex supports it. For
a GPU, also install the CUDA build of JAX, for example `pip install "jax[cuda12]<0.12"`. On
Windows, do this inside WSL2.

## Double precision

Tight solver tolerances need 64-bit numbers, and JAX uses 32-bit by default. Turn them on with a
context manager, which leaves other code in the same program alone:

```python
import jax
import jax.numpy as jnp

with jax.enable_x64(True):
    jnp.ones(3).dtype.name  # => "float64"

jnp.ones(3).dtype.name  # => "float32"
```

**Keep the calls inside the block too**, not only the code that builds the functions. A compiled
function called outside it runs in 32-bit, even if it was built inside. JAX may only warn about
it, or may stop with an error about mismatched types. Functions can be defined anywhere.

If the whole program should use 64-bit numbers, `jax.config.update("jax_enable_x64", True)` at
the start does that instead.

## A first example

Write the residual, and a solver that drives it to zero:

```python
from tacitax import implicit, jacobian, jacobian_sparsity


def residual(u, x):
    return jnp.array([4 * u[0] + u[1] - jnp.sin(x[0]), u[0] + 5 * u[1] + u[1] ** 3 - x[1]])


def solve(x):
    def step(_, u):
        return u - jnp.linalg.solve(jax.jacfwd(residual)(u, x), residual(u, x))

    return jax.lax.fori_loop(0, 10, step, jnp.zeros(2))


f = implicit(solve, residual)
```

`f` is called like `solve`, and can be differentiated, jitted and vmapped:

```python
with jax.enable_x64(True):
    jax.jacrev(f)(jnp.array([0.3, 0.8])).shape  # => (2, 2)
```

Now use it inside a larger function. Here 100 solves share nothing, so the Jacobian is block
diagonal:

```python
def many(x):
    return jax.vmap(f)(x.reshape(100, 2)).ravel()


with jax.enable_x64(True):
    x = jnp.linspace(0.0, 1.0, 200)
    jacobian_sparsity(many, x).nnz  # => 400

    jac = jax.jit(jacobian(many, x))
    jac(x).shape  # => (200, 200)
```

The Jacobian has 200 columns but takes only two products to compute.

## Contents

- [Implicit solves](implicit-solves.md): writing the solver and residual, convergence flags,
  linear solvers.
- [Sparse derivatives](sparse-derivatives.md): Jacobians, Hessians and their patterns.
- [Solvers](solvers.md): using optimistix, block Gauss-Seidel and relaxation.
- [Optimization](optimization.md): supplying derivatives to IPOPT and similar.
- [Sellar demonstration](sellar.md): a chain of coupled problems, from the solve to the optimum.
- [How it works](how-it-works.md): the mathematics, and what the patterns guarantee.
- [API reference](api.md)
