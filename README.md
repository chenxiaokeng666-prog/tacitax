# tacitax

Implicit derivatives, and sparse Jacobians and Hessians, for solvers written in JAX.

Wrap a solver and its residual with `implicit`, and JAX differentiates the equations instead
of the iterations. Sparse Jacobians and Hessians can then be detected *through* the solve,
which tracing the solver cannot do. It works with your own solvers or with
[optimistix](https://github.com/patrick-kidger/optimistix). It is built on
[asdex](https://github.com/adrhill/asdex) and inspired by
[ImplicitAD.jl](https://github.com/byuflowlab/ImplicitAD.jl).

```python
import jax
import jax.numpy as jnp
from tacitax import implicit, jacobian

jax.config.update("jax_enable_x64", True)


def residual(u, x):
    return jnp.array([4 * u[0] + u[1] - jnp.sin(x[0]), u[0] + 5 * u[1] + u[1] ** 3 - x[1]])


def solve(x):
    def step(_, u):
        return u - jnp.linalg.solve(jax.jacfwd(residual)(u, x), residual(u, x))

    return jax.lax.fori_loop(0, 10, step, jnp.zeros(2))


f = implicit(solve, residual)


def constraints(x):  # 100 independent solves
    return jax.vmap(f)(x.reshape(100, 2)).ravel()


x = jnp.linspace(0.0, 1.0, 200)
jac = jax.jit(jacobian(constraints, x, output_format="bcoo"))  # 2 products, not 200
J = jac(x)
```

## Using Newton solvers from Optimistix

You don't need to write the solver. Here optimistix's Newton method solves the same residual,
and returns a flag saying whether it converged:

```python
import optimistix as optx


def solve_newton(x):
    solver = optx.Newton(rtol=1e-10, atol=1e-10)
    sol = optx.root_find(residual, solver, jnp.zeros(2), x, max_steps=50, throw=False)
    return sol.value, sol.result == optx.RESULTS.successful


g = implicit(solve_newton, residual, has_aux=True)
u, converged = jax.vmap(g)(x.reshape(100, 2))
bool(converged.all())  # => True

jac = jax.jit(jacobian(lambda x: jax.vmap(g)(x.reshape(100, 2))[0].ravel(), x))
jac(x).shape  # => (200, 200)
```

optimistix differentiates implicitly by itself. Wrapping it adds the sparsity. See
[Solvers](docs/solvers.md) for other methods, Gauss-Seidel and relaxation.

## What sparsity buys in an optimization

[`examples/sellar`](examples/sellar/sellar.py) optimizes a chain of Sellar problems with
[Uno](https://github.com/cvanaret/Uno). Each station is a coupled solve with three design
variables, linked to its neighbors by a constraint. Both versions use the same optimistix
solver and exact first and second derivatives. "Without" uses JAX's own dense derivatives.

![XDSM of the optimization: Uno sends the design variables to a Newton solver around the two Sellar disciplines, then to the objective and the link between stations, which return the objective and constraints.](docs/images/sellar_xdsm.svg)

This diagram is an [XDSM](https://github.com/mdolab/pyXDSM). Blocks on
the diagonal run in the numbered order, and the gray lines show the data passed between them.
Uno chooses the design variables $z_1$, $z_2$ and $x$ (drawn as $x_{z1}$, $x_{z2}$ and $x_x$).
Newton drives the residuals $R$ of the two disciplines to zero at every station, and Uno gets
back the total objective $f$ and the constraints $g$. `tacitax` wraps the Newton loop.

| Stations | Variables | Jacobian + Hessian entries, without | With | Solve time, without | With |
|---|---|---|---|---|---|
| 10 | 30 | 1,335 | 138 | 0.02 s | 0.02 s |
| 100 | 300 | 134,850 | 1,398 | 0.6 s | 0.03 s |
| 300 | 900 | 1,214,550 | 4,198 | 15 s | 0.07 s |
| 3,000 | 9,000 | not run | 41,998 | not run | 0.5 s |

Where both ran, they took the same iterations to the same design. The sparse Jacobian and
Hessian take 3 products each at 100 and 300 stations. Much of the saving is in the optimizer,
which no longer factors dense matrices.

Times are from one desktop CPU (Ryzen 7 7800X3D) and exclude compilation. Detecting the
sparsity and compiling took 2 to 7 s with tacitax, and about 2 s without, so for a single small
problem the dense version finishes first. Run it with `pixi run -e examples sellar`.

## Documentation

Start with the [introduction](docs/index.md), which covers installation.

- [Implicit solves](docs/implicit-solves.md)
- [Sparse derivatives](docs/sparse-derivatives.md)
- [Solvers](docs/solvers.md)
- [Nonlinear programs](docs/nonlinear-programs.md)
- [How it works](docs/how-it-works.md)
- [API reference](docs/api.md)

## Development

```
pixi run test
pixi run -e examples test    # also tests the Sellar example, which needs unopy
```

The tests run every `python` block in the documentation and check the values shown after
`# =>`. Blocks marked `py` are not run.

## License

MIT. See [LICENSE](LICENSE).
