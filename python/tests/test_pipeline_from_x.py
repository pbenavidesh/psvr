"""Models 1 and 2 end to end from X: binding kernel -> jitter -> Algorithm 2 -> smo_fit, against R.

This is the one place Part B could have produced a finding. The preparation stages are bit-identical to R
GIVEN THE SAME INPUT MATRIX (test_omega_projection_spectral.py), so any divergence here is the input
drift (Part A bound) being amplified downstream, and the question is by whom.

Asserted: byte-exact preparation from R's raw kernel (so the ports add nothing); the structural outcome
(`converged`) matches. REPORTED, not asserted, per the policy in conftest.py: iteration counts, alpha, b,
the dual objective and the fitted values. An SMO trajectory is not a bounded function of Omega: a 1e-16
perturbation can reorder a tie among KKT violators and send the iterates down a different, equally
tolerance-satisfying path, so any threshold here would be invented.
"""
import numpy as np
import pytest

import psvr
from psvr._rnum import LONGDOUBLE_IS_X87
from psvr._kernels import kernel_matrix, prepare_omega_m1, prepare_omega_m2, sym_kernel_matrix
from bounds import spec_kernel_bound, spec_sym_bound
from conftest import fixture_keys, ulp_distance

CASES = fixture_keys("psvr_fixtures", "solver_cases")
BITS = lambda a: np.ascontiguousarray(a, dtype=np.float64).view(np.int64)


def _spec(fx, name):
    p = fx.provenance["kernel_params"][name]
    if name == "rbf":
        return {"type": "rbf", "sigma": p["sigma"]}
    if name == "linear":
        return {"type": "linear"}
    return {"type": "polynomial", "degree": int(p["degree"]), "coef0": float(p["coef0"])}


@pytest.mark.parametrize("cn", CASES)
def test_pipeline_from_x_vs_r(fx, report, cn):
    m = fx.solver_cases[cn]
    o = m["opts"]
    X, y = fx.arr(f"solver/{cn}/X"), fx.arr(f"solver/{cn}/y")
    spec = _spec(fx, m["kernel"])
    raw_R, Om_R = fx.arr(f"solver/{cn}/Omega_raw"), fx.arr(f"solver/{cn}/Omega")
    sym = m["model"] != "mape"
    raw = sym_kernel_matrix(spec, X, m["a"]) if sym else kernel_matrix(spec, X)
    # stage 0: the ported kernel assembly against R's raw matrix inside the Part A bound, before anything downstream
    if sym:
        Kp, Kn = kernel_matrix(spec, X), kernel_matrix(spec, X, np.asfortranarray(-X))
        kb, _ = spec_sym_bound(spec, X, Kp, Kn)
    else:
        kb = spec_kernel_bound(spec, X, X, raw_R)
    assert np.all(np.abs(raw - raw_R) <= kb), f"{cn}: ported kernel assembly outside the Part A bound"
    prep = (lambda r: prepare_omega_m2(r)[0]) if sym else prepare_omega_m1

    if sym and not LONGDOUBLE_IS_X87:
        pytest.skip("Algorithm 2 bit-identity needs x87 long double (see test_omega_projection_spectral.py)")
    assert np.array_equal(BITS(prep(raw_R)), BITS(Om_R))           # the ports add no divergence
    Om_py = np.asfortranarray(prep(raw))
    mu_R = fx.arr(f"solver/{cn}/mu")[0] if fx.has(f"solver/{cn}/mu") else 0.0
    mu_py = prepare_omega_m2(raw)[1]["mu"] if sym else 0.0

    kw = dict(C=float(o["C"]), eps=float(o["eps"]), tol=float(o["tol"]), max_iter=int(o["max_iter"]),
              n_check=int(o["n_check"]), n_freeze=int(o["n_freeze"]), block_k4_enabled=bool(o["block_k4_enabled"]),
              alpha_couple=float(o["alpha_couple"]), trace=False)
    for k in ("alpha_init", "alpha_star_init"):
        if fx.has(f"solver/{cn}/{k}"):
            kw[k] = fx.arr(f"solver/{cn}/{k}")
    r = psvr.smo_fit(Om_py, y, **kw)
    assert np.isfinite(r["alpha"]).all() and np.isfinite(r["b"])
    assert bool(r["converged"]) == bool(m["converged"])

    aR, sR = fx.arr(f"solver/{cn}/alpha"), fx.arr(f"solver/{cn}/alpha_star")
    bR = fx.arr(f"solver/{cn}/b")[0]
    sc = kw["eps"] / 100.0

    def obj(a, s):                                  # the dual objective both solutions are scored on (R's Omega)
        bt = a - s
        return float(0.5 * bt @ Om_R @ bt + (y * (sc - 1)) @ a + (y * (1 + sc)) @ s)

    fR = Om_R @ (aR - sR) + bR
    fP = Om_R @ (r["alpha"] - r["alpha_star"]) + r["b"]
    cmax = 100.0 * kw["C"] / y.min()
    report("Models 1/2 from X vs R (kernel drift -> jitter -> Algorithm 2 -> SMO)", case=cn, N=y.size,
           raw_drift=float(np.abs(raw - raw_R).max() / np.abs(raw_R).max()), mu_R=mu_R, mu_py=mu_py,
           iters_R=int(m["iterations"]), iters_py=int(r["iterations"]),
           alpha_bit_equal=bool(np.array_equal(BITS(r["alpha"]), BITS(aR))),
           dalpha_over_Cmax=float(max(np.abs(r["alpha"] - aR).max(), np.abs(r["alpha_star"] - sR).max()) / cmax),
           dobj_rel=abs(obj(aR, sR) - obj(r["alpha"], r["alpha_star"])) / abs(obj(aR, sR)),
           dfit_over_y_max=float(np.max(np.abs(fR - fP) / y)))


@pytest.mark.parametrize("cn", ["m1_rbf", "m1_rbf_lognorm", "m1_poly3", "m2_even_rbf", "m1_rbf_extreme", "m2_odd_rbf_extreme"])
def test_solver_sensitivity_to_one_ulp_in_one_entry(fx, report, cn):
    """R's own Omega bytes with ONE symmetric pair of entries moved by ONE ulp, 30 random positions: a
    property of the SOLVER, not of the kernel drift. On the fixtures the extreme-y cases (both RBF, same data
    set) change trajectory in most trials and the benign ones do not. That the cause is the y range is NOT
    established (see PHASE1_DRIFT.md section 5: a benign data set also changed 2/20 on a new seed).
    REPORTED; asserted: converged still matches."""
    rng = np.random.default_rng(7)
    m = fx.solver_cases[cn]
    o = m["opts"]
    y, Om = fx.arr(f"solver/{cn}/y"), fx.arr(f"solver/{cn}/Omega")
    kw = dict(C=float(o["C"]), eps=float(o["eps"]), tol=float(o["tol"]), max_iter=int(o["max_iter"]),
              n_check=int(o["n_check"]), n_freeze=int(o["n_freeze"]), block_k4_enabled=bool(o["block_k4_enabled"]),
              alpha_couple=float(o["alpha_couple"]), trace=False)
    aR, sR = fx.arr(f"solver/{cn}/alpha"), fx.arr(f"solver/{cn}/alpha_star")
    N, cmax = y.size, 100.0 * kw["C"] / y.min()
    changed, worst_it, da = 0, 0, []
    for _ in range(30):
        P = Om.copy(order="F")
        i, j = rng.integers(0, N, 2)
        P[i, j] = P[j, i] = np.nextafter(P[i, j], np.inf)
        r = psvr.smo_fit(P, y, **kw)
        assert bool(r["converged"]) == bool(m["converged"])
        d = abs(int(r["iterations"]) - int(m["iterations"]))
        changed += d > 0
        worst_it = max(worst_it, d)
        da.append(max(np.abs(r["alpha"] - aR).max(), np.abs(r["alpha_star"] - sR).max()) / cmax)
    report("SMO trajectory vs one ulp in one Omega entry (30 trials)", case=cn, y_ratio=float(y.max() / y.min()),
           trials_with_different_iteration_count=changed, max_iteration_difference=worst_it,
           max_dalpha_over_Cmax=float(max(da)), median_dalpha_over_Cmax=float(np.median(da)))
