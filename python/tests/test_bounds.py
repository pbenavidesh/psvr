"""The bound is only a useful gate if it separates defects from rounding-level variation.

No R needed: the reference is the R fixture (psvr_fixtures.*) and the mutants are
numpy re-implementations of the core's kernel loops with one change each. The same
experiment on a compiled shim, over many more cells and with the detection floor,
is scripts/bound_mutation.py (results/bound_mutation.json).
"""
import numpy as np
import pytest

import bounds as B
from test_fixture_kernels import KERNELS, _bound


# ------------------------------------------------------------ the formulas --
@pytest.mark.parametrize("p", [1, 2, 3, 7, 28, 224, 1000, 2000])
def test_eps_dot_vs_gamma(p):
    """eps_dot(p) lies between gamma_{p-1} (py alone) and gamma_{p+1} (the simple dominating form)."""
    e = float(B.eps_dot(p))
    assert float(B.gamma(max(p - 1, 0))) <= e <= float(B.gamma(p + 1))


def test_gamma_values():
    assert float(B.gamma(1)) == pytest.approx(2.0 ** -53 / (1 - 2.0 ** -53), rel=1e-15)
    assert float(B.eps_dot(1)) == pytest.approx(2.0 ** -53, rel=1e-3)   # one product, no additions: only the cast


def test_old_envelopes_are_not_bounds():
    """The Phase-1 constants were empirical: the rbf one fails as soon as |z| is large."""
    p = 7
    sigma_small = np.sqrt(p) / 12.0
    s = np.array([[2.67 * p]])                      # a typical squared distance
    z = float(s[0, 0] / (2 * sigma_small ** 2))
    derived = float(B.bound_rbf(np.array([[np.exp(-z)]]), s, p, sigma_small)[0, 0] / np.exp(-z))
    old = 6.5 * np.sqrt(p) * 2.0 ** -53
    assert derived > 100 * old       # the derived bound carries |z|; the constant did not


# ---------------------------------------------------------------- mutants --
@pytest.fixture(scope="module")
def inputs(fx):
    return fx.arr("kern/X1")


def _terms(X, name, sigma):
    return (X[:, None, :] - X[None, :, :]) ** 2 if name == "rbf" else X[:, None, :] * X[None, :, :]


def _prm(fx, name):
    prm = fx.provenance["kernel_params"][name]
    return prm if isinstance(prm, dict) else {}     # R's empty list serialises as []


def _kernel(fx, X, name, *, order="fwd", acc=np.float64, drop_last=False, bad_sigma=False, flip_c=False):
    prm = _prm(fx, name)
    t = _terms(X, name, prm.get("sigma"))
    if drop_last:
        t = t[..., :-1]
    if order == "rev":
        t = t[..., ::-1]
    if order == "pairwise":                    # NB numpy only goes pairwise above 8 elements: at p = 7 this is
        #                                         effectively sequential; the real pairwise check is scripts/bound_mutation.py
        s = t.sum(axis=-1)                      # numpy pairwise summation
    else:
        s = np.add.accumulate(t.astype(acc), axis=-1)[..., -1].astype(np.float64)
    if name == "rbf":
        sg = prm["sigma"]
        return np.exp(-s / (sg * sg if bad_sigma else 2.0 * sg * sg))
    if name == "linear":
        return s
    c, d = float(prm["coef0"]), int(prm["degree"])
    base = s + (-c if flip_c else c)
    return base * base if d == 2 else np.power(base, float(d))


def _use(fx, X, name, K):
    ref = fx.arr(f"kern/{name}/self")
    return float(np.max(np.abs(K - ref) / _bound(fx, name, X, X, ref)))


@pytest.mark.parametrize("name", KERNELS)
@pytest.mark.parametrize("variant", [dict(order="rev"), dict(order="pairwise"), dict(acc=np.longdouble)],
                         ids=["reversed", "pairwise", "longdouble"])
def test_gate_accepts_rounding_level_variants(fx, inputs, name, variant):
    use = _use(fx, inputs, name, _kernel(fx, inputs, name, **variant))
    assert use <= 1.0, f"{name} {variant}: a correct reordering was rejected (use = {use:.3g})"


MUTANTS = {
    "float32 accumulator": dict(acc=np.float32),
    "last term dropped": dict(drop_last=True),
}


@pytest.mark.parametrize("name", KERNELS)
@pytest.mark.parametrize("mutant", list(MUTANTS), ids=list(MUTANTS))
def test_gate_rejects_defects(fx, inputs, name, mutant):
    use = _use(fx, inputs, name, _kernel(fx, inputs, name, **MUTANTS[mutant]))
    assert use > 1.0, f"{name}: mutant '{mutant}' passed the gate (use = {use:.3g})"


def test_gate_rejects_wrong_constants(fx, inputs):
    assert _use(fx, inputs, "rbf", _kernel(fx, inputs, "rbf", bad_sigma=True)) > 1.0
    for name in ("poly2", "poly3", "poly4"):
        assert _use(fx, inputs, name, _kernel(fx, inputs, name, flip_c=True)) > 1.0


@pytest.mark.parametrize("name", ["linear", "poly2", "rbf"])
def test_detection_floor(fx, inputs, report, name):
    """A relative error theta on the accumulated sum is seen once theta is ~ eps_dot(p)."""
    p = inputs.shape[1]
    e = float(B.eps_dot(p))
    seen = {}
    for mult in (0.1, 1.0, 10.0, 100.0):
        prm = _prm(fx, name)
        t = _terms(inputs, name, prm.get("sigma"))
        s = np.add.accumulate(t, axis=-1)[..., -1] * (1.0 + mult * e)
        if name == "rbf":
            K = np.exp(-s / (2.0 * prm["sigma"] ** 2))
        elif name == "linear":
            K = s
        else:
            K = (s + float(prm["coef0"])) ** 2
        seen[mult] = _use(fx, inputs, name, K)
    assert seen[100.0] > 1.0           # 100 x eps_dot is always seen
    assert seen[0.1] <= 1.0            # 0.1 x eps_dot is below the floor on this data
    report("detection floor (theta = mult * eps_dot(p)): use", kernel=name, p=p,
           **{f"mult_{m:g}": v for m, v in seen.items()})
