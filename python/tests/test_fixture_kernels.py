"""Kernel parity against the R build (long double accumulator): REPORT only.

Reference = psvr:::kernel_*_cpp from the R build; subject = this binding over
the standalone core (double accumulator). Drift is expected; thresholds are
derived in scripts/scaling_study.py and recorded in PHASE1_DRIFT.md.
"""
import numpy as np
import pytest

import psvr
from conftest import deviation

KERNELS = ["rbf", "linear", "poly2", "poly3", "poly4"]


def _call(fx, name, A, B):
    p = fx.provenance["kernel_params"][name]
    if name == "rbf":
        return psvr.kernel_rbf(A, B, p["sigma"])
    if name == "linear":
        return psvr.kernel_linear(A, B)
    return psvr.kernel_poly(A, B, float(p["coef0"]), int(p["degree"]))


@pytest.fixture(scope="module")
def X(fx):
    return fx.arr("kern/X1"), fx.arr("kern/X2")


@pytest.mark.parametrize("name", KERNELS)
@pytest.mark.parametrize("which", ["self", "cross", "neg"])
def test_kernel_vs_r(fx, X, report, name, which):
    X1, X2 = X
    A, B = {"self": (X1, X1), "cross": (X1, X2), "neg": (X1, np.asfortranarray(-X1))}[which]
    got = _call(fx, name, A, B)
    ref = fx.arr(f"kern/{name}/{which}")
    assert got.shape == ref.shape == (A.shape[0], B.shape[0])
    assert np.isfinite(got).all()
    # LAYOUT TRIPWIRE, not a drift threshold: 1e-6 * max|K| is ~10 orders of
    # magnitude above the measured drift (~1e-16 * max|K|, PHASE1_DRIFT.md), so
    # it can only fire on a scrambled/transposed matrix, which is wrong at O(1).
    # Do not tighten it into a tolerance.
    assert np.max(np.abs(got - ref)) <= 1e-6 * max(1.0, np.abs(ref).max())
    report("kernel vs R build (N1=80, N2=37, p=7)", kernel=name, block=which,
           **deviation(got, ref))


@pytest.mark.parametrize("name", KERNELS)
@pytest.mark.parametrize("a", [1, -1])
def test_symmetric_assembly_vs_r(fx, X, report, name, a):
    # Omega_s = 1/2 (Omega + a Omega*) assembled in numpy from two binding
    # calls, same operation order as R's sym_kernel_matrix().
    X1, _ = X
    K = _call(fx, name, X1, X1)
    Kneg = _call(fx, name, X1, np.asfortranarray(-X1))
    Os = 0.5 * (K + float(a) * Kneg)
    ref = fx.arr(f"kern/{name}/sym_{'even' if a == 1 else 'odd'}")
    assert np.max(np.abs(Os - ref)) <= 1e-6 * max(1.0, np.abs(ref).max())  # layout tripwire
    report("symmetric Omega_s vs R build", kernel=name, a=a, **deviation(Os, ref))
