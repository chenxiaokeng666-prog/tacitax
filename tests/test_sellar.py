"""Check the Sellar example, where unopy is installed."""

import jax
import numpy as np
import pytest

pytest.importorskip("unopy")

from tacitax.examples import sellar  # noqa: E402


@pytest.mark.filterwarnings("ignore:Detected a fully dense", "ignore:Coloring used")
def test_one_station_is_the_original_problem():
    design, result = sellar.optimize(sellar.sparse_derivatives, 1)
    assert result["optimal"]
    np.testing.assert_allclose(result["objective"], 3.18339, atol=1e-4)
    np.testing.assert_allclose(design, [1.9776, 0.0, 0.0], atol=1e-3)


def test_sparse_and_dense_agree():
    sparse, a = sellar.optimize(sellar.sparse_derivatives, 10)
    dense, b = sellar.optimize(sellar.dense_derivatives, 10)
    assert a["optimal"] and b["optimal"]
    assert a["iterations"] == b["iterations"]
    assert (a["jacobian"], a["hessian"]) == (78, 60)
    np.testing.assert_allclose(sparse, dense, atol=1e-8)
    # The limit on z1 between neighbors matters, so the stations really are linked.
    assert np.isclose(abs(np.diff(sparse[::3])).max(), sellar.Z1_STEP, atol=1e-6)


def test_command_line(capsys):
    sellar.main(["2", "--only", "sparse"])
    out = capsys.readouterr().out
    assert "sparse" in out and "dense" not in out
    with pytest.raises(SystemExit):
        sellar.main(["0"])


def test_uses_double_precision_without_changing_the_global_setting():
    with jax.enable_x64(False):
        _, result = sellar.optimize(sellar.sparse_derivatives, 1)
        assert not jax.config.jax_enable_x64
    np.testing.assert_allclose(result["objective"], 3.183394, atol=1e-6)
