# tacitax

`tacitax`  _(/ˈtæsɪˌtæks/)_ provides implicit derivatives, and sparse Jacobians and Hessians, for solvers written in JAX.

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


def residual(u, x):
    return jnp.array([4 * u[0] + u[1] - jnp.sin(x[0]), u[0] + 5 * u[1] + u[1] ** 3 - x[1]])


def solve(x):
    def step(_, u):
        return u - jnp.linalg.solve(jax.jacfwd(residual)(u, x), residual(u, x))

    return jax.lax.fori_loop(0, 10, step, jnp.zeros(2))


f = implicit(solve, residual)


def constraints(x):  # 100 independent solves
    return jax.vmap(f)(x.reshape(100, 2)).ravel()


with jax.enable_x64(True):
    x = jnp.linspace(0.0, 1.0, 200)
    jac = jax.jit(jacobian(constraints, x))  # 2 products, not 200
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
with jax.enable_x64(True):
    u, converged = jax.vmap(g)(x.reshape(100, 2))
    bool(converged.all())  # => True

    jac = jax.jit(jacobian(lambda x: jax.vmap(g)(x.reshape(100, 2))[0].ravel(), x))
    jac(x).shape  # => (200, 200)
```

optimistix differentiates implicitly by itself. Wrapping it adds the sparsity. See
[Solvers](docs/solvers.md) for other methods, Gauss-Seidel and relaxation.

## What sparsity buys in an optimization

[`tacitax.examples.sellar`](src/tacitax/examples/sellar.py) optimizes a chain of Sellar problems with
[Uno](https://github.com/cvanaret/Uno). Each station is a coupled solve with three design
variables, linked to its neighbors by a constraint. Both versions use the same optimistix
solver and exact first and second derivatives. "Without" uses JAX's own dense derivatives.

Each station solves its own two coupled disciplines. Newton's method adjusts $y_1$ and $y_2$
until both residuals are zero, and `tacitax` wraps that loop:

![XDSM of one station: Newton sends y1 and y2 to two disciplines, which return residuals. The converged values go to the objective.](docs/images/sellar_station.svg)

The optimizer sees a chain of these. The stations don't feed each other, so all the solves run
at once under `vmap`. Only the link, a limit on how much $z_1$ changes between neighbors, ties
them together. That is why the derivatives are sparse:

![XDSM of the chain: Uno sends each station its own design variables. Each station returns its constraints and its share of the objective, and a separate link compares z1 between neighbors.](docs/images/sellar_chain.svg)

These diagrams are [XDSMs](https://github.com/mdolab/pyXDSM). Blocks are on the diagonal. Data
enters a block from above or below and leaves it to the left or right.

| Stations | Variables | Jacobian + Hessian entries, without | Jacobian + Hessian entries, with | Without (CPU) | With (CPU) | With (GPU) |
|---|---|---|---|---|---|---|
| 10 | 30 | 870 + 465 | 78 + 60 | 0.01 s | 0.01 s | 0.24 s |
| 100 | 300 | 89,700 + 45,150 | 798 + 600 | 0.4 s | 0.02 s | 0.24 s |
| 300 | 900 | 809,100 + 405,450 | 2,398 + 1,800 | 12 s | 0.05 s | 0.29 s |
| 3,000 | 9,000 | 80,991,000 + 40,504,500 | 23,998 + 18,000 | not run | 0.4 s | 0.5 s |
| 30,000 | 90,000 | 8,099,910,000 + 4,050,045,000 | 239,998 + 180,000 | not run | 4.3 s | 2.3 s |

The Hessian is counted as its lower triangle, which is what Uno receives. Where both versions ran,
they took the same iterations to the same design. The dense version was not run beyond 300
stations: at 30,000, its two matrices alone would fill about 97 GB.

The sparse Jacobian and Hessian take 3 products each at 100 and 300 stations. Much of the saving
is in the optimizer, which no longer factors dense matrices.

**The GPU pays off only for large problems.** It runs the solves and derivatives, while Uno always
runs on the CPU. Its time hardly changes from 10 to 300 stations, because the fixed cost of each
call dominates. Here it overtakes the CPU somewhere between 3,000 and 30,000 stations.

Times are the median of repeated runs on one desktop (Ryzen 7 7800X3D and RTX 5070 Ti, under
WSL2) and exclude setup. Detecting the sparsity and compiling took 2 to 4 s up to 3,000 stations
and about 24 s at 30,000. The dense version took about 1 s to compile, so for a single small
problem it finishes first.

To run it, install `optimistix` and `unopy`, then:

```
python -m tacitax.examples.sellar
```

## Documentation

Start with the [introduction](docs/index.md), which covers installation.

- [Implicit solves](docs/implicit-solves.md)
- [Sparse derivatives](docs/sparse-derivatives.md)
- [Solvers](docs/solvers.md)
- [Optimization](docs/optimization.md)
- [How it works](docs/how-it-works.md)
- [API reference](docs/api.md)

## Development

```
pixi run test
```

The tests run every `python` block in the documentation and check the values shown after
`# =>`. Blocks marked `py` are not run.

## License

MIT. See [LICENSE](LICENSE).
