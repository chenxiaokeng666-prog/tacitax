"""optimistix solvers wrapped by ``implicit``."""

import jax
import jax.numpy as jnp
import numpy as np
import optimistix as optx
import pytest

from tacitax import hessian_sparsity, implicit, jacobian_sparsity

M = jnp.array([[4.0, 1.0, 0.5], [1.0, 5.0, 1.0], [0.2, 2.0, 6.0]])
BLOCKS = np.kron(np.eye(4), np.ones((3, 3))).astype(bool)
X = jnp.linspace(0.1, 1.0, 12)


def residual(u, x):
    return M @ u + 0.1 * u**3 - x


def report(sol):
    return sol.value, {
        "converged": sol.result == optx.RESULTS.successful,
        "iterations": sol.stats["num_steps"],
    }


def root_solve(solver, max_steps=100):
    def solve(x):
        return report(
            optx.root_find(residual, solver, jnp.zeros(3), x, max_steps=max_steps, throw=False)
        )

    return implicit(solve, residual, has_aux=True)


def gauss_seidel(relaxation):
    """Solve u[:2] and then u[2] in turn, with under-relaxation."""

    def sweep(u, x):
        first = jnp.linalg.solve(M[:2, :2], x[:2] - M[:2, 2] * u[2] - 0.1 * u[:2] ** 3)
        last = (x[2] - M[2, :2] @ first - 0.1 * u[2] ** 3) / M[2, 2]
        return u + relaxation * (jnp.append(first, last) - u)

    def solve(x):
        solver = optx.FixedPointIteration(rtol=1e-12, atol=1e-12)
        return report(
            optx.fixed_point(sweep, solver, jnp.zeros(3), x, max_steps=200, throw=False)
        )

    return implicit(solve, residual, has_aux=True)


TOL = {"rtol": 1e-12, "atol": 1e-12}
SOLVERS = {
    "newton": root_solve(optx.Newton(**TOL)),
    "dogleg": root_solve(optx.Dogleg(**TOL)),
    "levenberg_marquardt": root_solve(optx.LevenbergMarquardt(**TOL)),
    "gauss_seidel": gauss_seidel(1.0),
    "relaxed_gauss_seidel": gauss_seidel(0.7),
}


def dense(pattern):
    out = np.zeros(pattern.shape, bool)
    out[np.asarray(pattern.rows), np.asarray(pattern.cols)] = True
    return out


@pytest.mark.parametrize("name", SOLVERS)
def test_solution_derivatives_and_sparsity(name):
    u, aux = jax.jit(jax.vmap(SOLVERS[name]))(X.reshape(4, 3))
    assert aux["converged"].all()
    np.testing.assert_allclose(jax.vmap(residual)(u, X.reshape(4, 3)), 0, atol=1e-9)

    def fn(x):
        return jax.vmap(SOLVERS[name])(x.reshape(4, 3))[0].ravel()

    exact = jax.vmap(lambda u: jnp.linalg.inv(M + jnp.diag(0.3 * u**2)))(u)
    expected = jax.scipy.linalg.block_diag(*exact)
    np.testing.assert_allclose(jax.jacfwd(fn)(X), expected, atol=1e-8)
    np.testing.assert_allclose(jax.jacrev(fn)(X), expected, atol=1e-8)
    np.testing.assert_array_equal(dense(jacobian_sparsity(fn, X)), BLOCKS)
    np.testing.assert_array_equal(dense(hessian_sparsity(lambda x: fn(x).sum(), X)), BLOCKS)


def test_iteration_limit_is_reported():
    f = root_solve(optx.Newton(**TOL), max_steps=2)
    assert not f(jnp.full(3, 50.0))[1]["converged"]
