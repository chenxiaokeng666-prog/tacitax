import asdex
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tacitax import implicit, jacobian, jacobian_sparsity

N = 8
X = jnp.linspace(0.2, 1.4, N)


def residual(u, x, p):
    """Tridiagonal and not symmetric, so a missing transpose would show."""
    lower = jnp.concatenate([jnp.zeros(1), u[:-1]])
    upper = jnp.concatenate([u[1:], jnp.zeros(1)])
    return 4 * u + 0.1 * u**3 - lower - 0.5 * p * upper - x


def solve(x, p):
    def step(_, u):
        return u - jnp.linalg.solve(jax.jacfwd(residual)(u, x, p), residual(u, x, p))

    return jax.lax.fori_loop(0, 12, step, jnp.zeros_like(x))


def analytic(u, x, p):
    ones = jnp.ones(N - 1)
    return jnp.diag(4 + 0.3 * u**2) - jnp.diag(ones, -1) - 0.5 * p * jnp.diag(ones, 1)


def thomas(a, b):
    """Solve with the three diagonals of a dense matrix."""
    pad = jnp.zeros(1)
    lower = jnp.concatenate([pad, jnp.diag(a, -1)])
    upper = jnp.concatenate([jnp.diag(a, 1), pad])
    return jax.lax.linalg.tridiagonal_solve(lower, jnp.diag(a), upper, b[:, None])[:, 0]


def gmres(a, b):
    return jax.scipy.sparse.linalg.gmres(lambda v: a @ v, b, tol=1e-13, atol=1e-13)[0]


colored = jacobian(residual, X, X, 1.0)
sparse = jacobian(residual, X, X, 1.0, output_format="bcoo")
plain = implicit(solve, residual)
VARIANTS = {
    "analytic": implicit(solve, residual, drdy=analytic),
    "colored": implicit(solve, residual, drdy=colored),
    "tridiagonal": implicit(solve, residual, drdy=analytic, linear_solver=thomas),
    "sparse": implicit(solve, residual, drdy=sparse, linear_solver=gmres),
}


@pytest.mark.parametrize("name", VARIANTS)
def test_derivatives_match_the_default(name):
    f = VARIANTS[name]
    for argnum in (0, 1):
        expected = jax.jacfwd(plain, argnum)(X, 1.3)
        np.testing.assert_allclose(jax.jacfwd(f, argnum)(X, 1.3), expected, atol=1e-10)
        np.testing.assert_allclose(jax.jacrev(f, argnum)(X, 1.3), expected, atol=1e-10)


@pytest.mark.parametrize("name", VARIANTS)
def test_second_derivatives_match_the_default(name):
    def objective(f):
        return lambda z: (f(z[:-1], z[-1]) ** 2).sum()

    z = jnp.append(X, 1.3)
    expected = jax.hessian(objective(plain))(z)
    np.testing.assert_allclose(jax.hessian(objective(VARIANTS[name]))(z), expected, atol=1e-9)


@pytest.mark.parametrize("name", VARIANTS)
def test_vmap_and_sparsity(name):
    def fn(x):
        return jax.vmap(VARIANTS[name], (0, None))(x.reshape(3, N), 1.3).ravel()

    x = jnp.tile(X, 3)
    pattern = jacobian_sparsity(fn, x)
    assert pattern.nnz == 3 * N**2
    np.testing.assert_allclose(
        jacobian(fn, x, sparsity=pattern)(x)[:N, :N], jax.jacfwd(plain)(X, 1.3), atol=1e-10
    )


def test_supplied_matrix_is_used():
    doubled = implicit(solve, residual, drdy=lambda *a: 2 * analytic(*a))
    np.testing.assert_allclose(
        jax.jacfwd(doubled)(X, 1.0), 0.5 * jax.jacfwd(plain)(X, 1.0), atol=1e-12
    )


def test_scalar_solution():
    f = implicit(jnp.sqrt, lambda u, x: u**2 - x, drdy=lambda u, x: 2 * u)
    np.testing.assert_allclose(jax.grad(f)(4.0), 0.25)


def test_wrong_shape():
    f = implicit(solve, residual, drdy=lambda u, x, p: jnp.diag(analytic(u, x, p)))
    with pytest.raises(ValueError, match="drdy returned shape"):
        jax.jacfwd(f)(X, 1.0)


def balance(u, x):
    """One equation involves every unknown, which favors reverse mode."""
    r = 3 * u + 0.1 * u**3 - x
    return r.at[0].add(0.1 * (u[1:] ** 2).sum())


def solve_balance(x):
    def step(_, u):
        return u - jnp.linalg.solve(jax.jacfwd(balance)(u, x), balance(u, x))

    return jax.lax.fori_loop(0, 15, step, x / 3)


def test_dense_row_is_colored_in_reverse():
    coloring = asdex.jacobian_coloring_from_sparsity(jacobian_sparsity(balance, X, X))
    assert (coloring.mode, coloring.num_colors) == ("rev", 2)


@pytest.mark.parametrize("drdy", [jax.jacrev(balance), jacobian(balance, X, X)])
def test_reverse_mode_drdy(drdy):
    f = implicit(solve_balance, balance, drdy=drdy)
    expected = jax.jacfwd(implicit(solve_balance, balance))(X)
    np.testing.assert_allclose(jax.jacfwd(f)(X), expected, atol=1e-12)
    np.testing.assert_allclose(jax.jacrev(f)(X), expected, atol=1e-12)


def test_residual_with_custom_vjp():
    @jax.custom_vjp
    def reverse_only(u, x):
        return balance(u, x)

    reverse_only.defvjp(
        lambda u, x: (balance(u, x), (u, x)), lambda saved, g: jax.vjp(balance, *saved)[1](g)
    )
    default = implicit(solve_balance, reverse_only)
    f = implicit(solve_balance, reverse_only, drdy=jax.jacrev(reverse_only))
    expected = jax.jacfwd(implicit(solve_balance, balance))(X)
    np.testing.assert_allclose(jax.jacrev(f)(X), expected, atol=1e-12)
    for jac in (jax.jacfwd(default), jax.jacrev(default), jax.jacfwd(f)):
        with pytest.raises(TypeError, match="custom_vjp"):
            jac(X)
