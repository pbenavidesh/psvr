"""Non-finite input and the extreme-range target, at the binding.

The Python binding validates before the core is reached (`binding/_core.cpp`: non-finite Omega, y not strictly positive and finite),
so the guard added to `smo_fit` itself (PSVR_STATUS.md 18.1) is NOT reachable from Python; it protects callers that skip the
binding (the standalone driver, any future caller), and its evidence is the ASAN/UBSan fuzz in `dev/asan_nonfinite/`, not this file.
What IS reachable and was undefined behaviour before the saturating cast: a finite, strictly positive target with an extreme range.
This file pins that, and the binding's own `y` validation (non-finite Omega is already pinned in `test_layout.py`).
"""
import numpy as np
import pytest

import psvr

N = 25


def _problem():
    g = np.random.default_rng(7)
    X = g.standard_normal((N, 3))
    D = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
    Om = np.asfortranarray(np.exp(-D / 2.0) + 1e-6 * np.eye(N))
    y = 1.0 + g.random(N)
    return Om, y


def _fit(Om, y, max_iter=100000):
    return psvr.smo_fit(Om, y, C=10.0, eps=1.0, tol=1e-3, max_iter=max_iter, n_check=-1, n_freeze=5,
                        block_k4_enabled=True, alpha_couple=0.5, trace=False)


def test_valid_input_still_converges():
    Om, y = _problem()
    r = _fit(Om, y)
    assert r["converged"] and r["iterations"] > 0


@pytest.mark.parametrize("bad", [np.nan, np.inf, 0.0])
def test_binding_rejects_a_non_finite_or_non_positive_target(bad):
    Om, y = _problem()
    y[3] = bad
    with pytest.raises(ValueError, match="strictly positive and finite"):
        _fit(Om, y)


def test_finite_extreme_target_is_not_undefined_behaviour():
    # y = 1e-300 is valid (finite, > 0) but makes n_freeze * y_bar / y_k exceed the range of the integer type; the
    # unguarded cast was undefined behaviour (UBSan: "5.15e+301 is outside the range of representable values").
    # This asserts only the observable contract (finite duals); UBSan is what sees the UB (dev/asan_nonfinite/).
    Om, y = _problem()
    y[3] = 1e-300
    r = _fit(Om, y, max_iter=2000)
    assert np.all(np.isfinite(r["alpha"])) and np.all(np.isfinite(r["alpha_star"]))
