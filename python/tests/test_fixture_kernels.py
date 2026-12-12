"""Kernel parity against the R build (long double accumulator), ASSERTED against
the deterministic per-entry bounds of tests/bounds.py.

Reference = psvr:::kernel_*_cpp from the R build; subject = this binding over the
standalone core (double accumulator). `use` = max_ij |py - R| / B_ij; use <= 1
passes. The measured figures are still reported (bit-equal fraction, max ulp,
max relative error) next to the bound, but only the bound is a gate.
"""
import numpy as np
import pytest

import psvr
from bounds import bound_sym, kernel_bound
from conftest import deviation

KERNELS = ["rbf", "linear", "poly2", "poly3", "poly4"]


def _params(fx, name):
    p = fx.provenance["kernel_params"][name]
    return dict(kind="poly" if name.startswith("poly") else name,
                sigma=p.get("sigma") if name == "rbf" else None,
                coef0=float(p["coef0"]) if name.startswith("poly") else None,
                degree=int(p["degree"]) if name.startswith("poly") else None)


def _call(fx, name, A, B):
    p = fx.provenance["kernel_params"][name]
    if name == "rbf":
        return psvr.kernel_rbf(A, B, p["sigma"])
    if name == "linear":
        return psvr.kernel_linear(A, B)
    return psvr.kernel_poly(A, B, float(p["coef0"]), int(p["degree"]))


def _bound(fx, name, A, B, ref):
    k = _params(fx, name)
    return kernel_bound(k["kind"], A, B, ref, sigma=k["sigma"], coef0=k["coef0"], degree=k["degree"])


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
    bound = _bound(fx, name, A, B, ref)
    diff = np.abs(got - ref)
    use = float(np.max(diff / bound))
    assert use <= 1.0, f"{name}/{which}: max |py - R| / bound = {use:.3g} (bound violated)"
    report("kernel vs R build (N1=80, N2=37, p=7): asserted <= bound", kernel=name, block=which,
           use=use, **deviation(got, ref))


@pytest.mark.parametrize("name", KERNELS)
@pytest.mark.parametrize("a", [1, -1])
def test_symmetric_assembly_vs_r(fx, X, report, name, a):
    """Omega_s = 0.5 (K + a K*): composed ABSOLUTE bound (tests/bounds.py::bound_sym)."""
    X1, _ = X
    Xn = np.asfortranarray(-X1)
    K, Kn = _call(fx, name, X1, X1), _call(fx, name, X1, Xn)
    Os = 0.5 * (K + float(a) * Kn)
    tag = "even" if a == 1 else "odd"
    ref = fx.arr(f"kern/{name}/sym_{tag}")
    KR, KnR = fx.arr(f"kern/{name}/self"), fx.arr(f"kern/{name}/neg")
    # R's own symmetrisation IS this formula applied to R's own blocks (an identity, bit for bit)
    assert np.array_equal((0.5 * (KR + float(a) * KnR)).view(np.int64), ref.view(np.int64))
    bound, kappa = bound_sym(_bound(fx, name, X1, X1, KR), _bound(fx, name, X1, Xn, KnR), KR, KnR)
    diff = np.abs(Os - ref)
    use = float(np.max(diff / bound))
    assert use <= 1.0, f"{name} a={a}: max |dOs| / bound = {use:.3g}"
    with np.errstate(divide="ignore", invalid="ignore"):
        cond = np.where(kappa > 0, np.abs(ref) / kappa, 1.0)
    iw = np.unravel_index(np.argmax(diff / np.where(kappa > 0, kappa, 1.0)), diff.shape)
    report("symmetric Omega_s vs R build: asserted <= composed bound", kernel=name, a=a, use=use,
           max_abs_over_kappa=float(np.max(diff / np.where(kappa > 0, kappa, 1.0))),
           cond_at_that_entry=float(cond[iw]), **deviation(Os, ref))
