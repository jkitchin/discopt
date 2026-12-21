"""#2741: the free-FIM rank decision and inverse must not depend on parameter units.

``fisher`` used an unscaled ``matrix_rank`` on the free FIM. Writing ``k2`` in
units 1e8 times smaller (``y = k1·x + 1e-8·k2·x²``) left the model identical
but made ``cond(F)`` 2.5e17, so the block was read as rank 1, a spurious
"singular" warning was raised, and ``pinv`` returned ``se(k2)/k2 = 1.3e-18``
instead of 0.084 -- an absurdly precise parameter, silently.
"""

import warnings

import discopt.modeling as dm
import numpy as np
import pytest
from discopt.estimate import _free_fim_inverse, fisher

X = np.linspace(0.1, 1.0, 10)


def _spread(scale, k2):
    m = dm.Model("spread")
    k1 = m.continuous("k1", lb=-1e9, ub=1e9)
    kk = m.continuous("k2", lb=-1e9, ub=1e9)
    ys = [k1 * xi + scale * kk * xi**2 for xi in X]
    m.minimize(k1 * k1 + kk * kk)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        info = fisher({"k1": 1.0, "k2": k2}, [k1, kk], ys, 0.01, model=m)
    singular = [w for w in caught if "singular" in str(w.message)]
    return info, singular


@pytest.mark.parametrize("scale", [1e-8, 1e-4, 1e4, 1e8])
def test_relative_standard_errors_are_unit_invariant(scale):
    ref, ref_warn = _spread(1.0, 0.3)
    info, singular = _spread(scale, 0.3 / scale)
    assert not ref_warn and not singular
    assert ref.rank == 2 and info.rank == 2
    se_ref = np.sqrt(np.diag(ref.covariance))
    se = np.sqrt(np.diag(info.covariance))
    np.testing.assert_allclose(se[0], se_ref[0], rtol=1e-6)
    np.testing.assert_allclose(se[1] * scale, se_ref[1], rtol=1e-6)
    # Well-posed: the scaled inverse is inv(F) to round-off.
    np.testing.assert_allclose(info.covariance, np.linalg.inv(info.fim), rtol=1e-6)


@pytest.mark.parametrize("ratio", [1e-3, 1.0, 1e3])
def test_unidentifiable_combination_is_flagged_at_every_scale(ratio):
    """y = (a + r·b)·x: singular at every r, with both parameters nan."""
    m = dm.Model("unident")
    a = m.continuous("a", lb=-1e9, ub=1e9)
    b = m.continuous("b", lb=-1e9, ub=1e9)
    resp = [(a + ratio * b) * float(x) for x in X]
    m.minimize(a * a + b * b)
    with pytest.warns(RuntimeWarning, match=r"singular.*\['a', 'b'\]"):
        info = fisher({"a": 1.0, "b": 1.0}, [a, b], resp, sigma=0.1, model=m)
    assert info.rank == 1
    assert np.all(np.isnan(info.covariance))


def test_decoupled_identifiable_parameter_keeps_its_exact_variance():
    """A parameter outside the unidentified combination gets 1/F_cc, the others nan."""
    m = dm.Model("partial")
    a = m.continuous("a", lb=-1e9, ub=1e9)
    b = m.continuous("b", lb=-1e9, ub=1e9)
    c = m.continuous("c", lb=-1e9, ub=1e9)
    resp = [(a + b) * float(x) for x in X] + [c * float(x) ** 2 for x in X]
    m.minimize(a * a + b * b + c * c)
    with pytest.warns(RuntimeWarning, match=r"\['a', 'b'\]"):
        info = fisher({"a": 1.0, "b": 1.0, "c": 1.0}, [a, b, c], resp, sigma=0.1, model=m)
    assert info.rank == 2
    cov = info.covariance
    assert np.all(np.isnan(cov[:2])) and np.all(np.isnan(cov[:, :2]))
    np.testing.assert_allclose(cov[2, 2], 1.0 / info.fim[2, 2], rtol=1e-10)


def test_uninformed_parameter_is_nan_not_zero_variance():
    """A parameter no response depends on has zero information: nan, not variance 0."""
    m = dm.Model("uninformed")
    a = m.continuous("a", lb=-10, ub=10)
    b = m.continuous("b", lb=-10, ub=10)
    resp = [a * float(x) for x in X]
    m.minimize(a * a + b * b)
    with pytest.warns(RuntimeWarning, match=r"\['b'\]"):
        info = fisher({"a": 1.0, "b": 1.0}, [a, b], resp, sigma=0.1, model=m)
    assert info.rank == 1
    assert np.all(np.isnan(info.covariance[1])) and np.all(np.isnan(info.covariance[:, 1]))
    np.testing.assert_allclose(info.covariance[0, 0], 1.0 / info.fim[0, 0], rtol=1e-12)


def test_indefinite_block_keeps_signed_inverse():
    """An observed-Hessian FIM can be indefinite; full rank must still give inv(F)."""
    D = np.diag([1e-6, 1.0, 1e6])
    S = np.array([[2.0, 0.5, 0.1], [0.5, -1.0, 0.3], [0.1, 0.3, 1.5]])
    F = D @ S @ D
    cov, rank, unident = _free_fim_inverse(F)
    assert rank == 3 and not unident.any()
    np.testing.assert_allclose(cov, np.linalg.inv(F), rtol=1e-9)


def test_zero_diagonal_with_coupling_is_not_unidentified():
    """[[0, 1], [1, 0]] is nonsingular (an indefinite observed Hessian off a minimum)."""
    F = np.array([[0.0, 1e6], [1e6, 3.0]])
    cov, rank, unident = _free_fim_inverse(F)
    assert rank == 2 and not unident.any()
    np.testing.assert_allclose(cov, np.linalg.inv(F), rtol=1e-12, atol=1e-20)
    cov, rank, unident = _free_fim_inverse(np.array([[0.0, 1.0], [1.0, 0.0]]))
    assert rank == 2 and not unident.any()
    np.testing.assert_allclose(cov, [[0.0, 1.0], [1.0, 0.0]], atol=1e-15)
