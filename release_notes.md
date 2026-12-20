***********************************
# Release Notes for tacitax 0.0.1

Dec 19, 2026

tacitax 0.0.1 is the first release of tacitax. It provides implicit derivatives, and sparse Jacobians
and Hessians, for solvers written in JAX. Wrap a solver and its residual with `implicit`, and JAX
differentiates the equations instead of the iterations. The sparsity of functions that contain those
solves can then be detected, so their derivatives need fewer products.

It requires Python 3.12 or later and JAX 0.11. JAX 0.12 is excluded until asdex supports it.

This is an early release, so names and arguments may change.

Thank you to the authors of [asdex](https://github.com/adrhill/asdex), which provides the sparsity
detection and coloring, and of [ImplicitAD.jl](https://github.com/byuflowlab/ImplicitAD.jl), which
inspired this package.

## New Features

- Add `implicit` to differentiate a solver through its residual, in forward mode, reverse mode and for second derivatives
- Add `jacobian_sparsity` and `hessian_sparsity` to detect sparsity through wrapped solves
- Add `jacobian` and `hessian` to compute sparse derivatives by coloring
- Support any solver that JAX can trace, including those in [optimistix](https://github.com/patrick-kidger/optimistix)
- Support returning extra results from a solver, such as a convergence flag
- Support supplying the linear solver, or the residual's Jacobian, used for derivatives
- Return sparse BCOO matrices by default from `jacobian` and `hessian` [#2](https://github.com/robfalck/tacitax/pull/2)
- Add an example that optimizes a chain of Sellar problems with Uno, run with `python -m tacitax.examples.sellar` [#1](https://github.com/robfalck/tacitax/pull/1)

## Bug Fixes

N/A

## Known Limitations

- Custom derivative rules can be missed. If a `custom_jvp` or `custom_vjp` rule has a derivative that the function's operations don't show, the pattern can omit entries. The derivatives are then wrong, with no error. See [how to check](https://github.com/robfalck/tacitax/blob/main/docs/sparse-derivatives.md#custom-derivative-rules-can-be-missed).
- Solves inside `scan`, `while_loop` or `cond` are assumed to depend on everything entering the loop. The derivatives are correct, but the pattern is denser than it needs to be.
- Solves that don't converge give inaccurate derivatives, with no warning. Return a convergence flag and check it.

## Miscellaneous

- Add CPU and GPU times for the Sellar example to the README [#3](https://github.com/robfalck/tacitax/pull/3)
- Add a demonstration page for the Sellar example, and explain how solves are found in a JAX program [#4](https://github.com/robfalck/tacitax/pull/4)
- Publish to PyPI when a GitHub release is published [#4](https://github.com/robfalck/tacitax/pull/4)
- Test on macOS, require ruff's checks to pass, and test new dependency versions weekly [#4](https://github.com/robfalck/tacitax/pull/4)
