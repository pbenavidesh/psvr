"""smo_fit through the binding vs the R build's result on identical bytes.

This mixes two effects (flavour: long double y-mean/bias sums + BLAS dgemv in
R, plain double + self-contained matvec here; and the binding). The binding is
isolated separately in test_binding_vs_driver.py. REPORT only.
"""
import numpy as np
import pytest

import psvr
from conftest import deviation, ulp_distance

CASES = ["m1_rbf", "m1_poly3", "m2_even_rbf", "m2_odd_rbf", "m2_even_poly2",
         "m1_rbf_nok4", "m1_rbf_trace", "m1_rbf_cap", "m1_rbf_warm",
         "m1_rbf_lognorm", "m1_rbf_extreme", "m2_even_rbf_lognorm",
         "m2_odd_rbf_extreme", "m2_odd_poly2neg",
         "m1_linear_cap", "m2_even_poly4_cap", "m1_rbf_lognorm_cap"]


def ybar_probe(y, n_freeze=5):
    """The y-dependent quantities whose flavour (long double in the R build,
    double standalone) can change iterates: y_bar (-> tol_eff) and the
    ceil/floor freeze thresholds. Long double = numpy longdouble (x87, 64-bit
    mantissa on x86-64), summed sequentially like the core."""
    N = y.size
    d = np.float64(0.0)
    for v in y:
        d += v
    l = np.longdouble(0.0)
    for v in y:
        l += np.longdouble(v)
    yb_d = float(d / np.float64(N))
    yb_l = float(l / np.longdouble(N))
    a_d, a_l = np.ceil(n_freeze * yb_d / y), np.ceil(n_freeze * yb_l / y)
    s_d, s_l = np.floor(n_freeze * y / yb_d), np.floor(n_freeze * y / yb_l)
    return (int(ulp_distance(np.array([yb_d]), np.array([yb_l]))[0]),
            int((a_d != a_l).sum() + (s_d != s_l).sum()))


def run_case(fx, cn):
    meta = fx.solver_cases[cn]
    o = meta["opts"]
    Om = fx.arr(f"solver/{cn}/Omega")
    y = fx.arr(f"solver/{cn}/y")
    kw = dict(C=float(o["C"]), eps=float(o["eps"]), tol=float(o["tol"]),
              max_iter=int(o["max_iter"]), n_check=int(o["n_check"]),
              n_freeze=int(o["n_freeze"]),
              block_k4_enabled=bool(o["block_k4_enabled"]),
              alpha_couple=float(o["alpha_couple"]), trace=bool(o["trace"]))
    for k in ("alpha_init", "alpha_star_init"):
        if fx.has(f"solver/{cn}/{k}"):
            kw[k] = fx.arr(f"solver/{cn}/{k}")
    return Om, y, kw, psvr.smo_fit(Om, y, **kw)


@pytest.mark.parametrize("cn", CASES)
def test_solver_vs_r(fx, report, cn):
    meta = fx.solver_cases[cn]
    Om, y, kw, r = run_case(fx, cn)
    N = y.size
    assert r["alpha"].shape == r["alpha_star"].shape == (N,)
    assert np.isfinite(r["alpha"]).all() and np.isfinite(r["b"])
    assert bool(r["converged"]) == bool(meta["converged"])  # structural, not numeric
    a_ref, s_ref = fx.arr(f"solver/{cn}/alpha"), fx.arr(f"solver/{cn}/alpha_star")
    b_ref = fx.arr(f"solver/{cn}/b")[0]
    da, ds = deviation(r["alpha"], a_ref), deviation(r["alpha_star"], s_ref)
    beta_got, beta_ref = r["alpha"] - r["alpha_star"], a_ref - s_ref
    yb_ulp, flips = ybar_probe(y, int(kw["n_freeze"]))
    row = dict(case=cn, N=N, converged=bool(r["converged"]),
               iters_R=int(meta["iterations"]), iters_py=int(r["iterations"]),
               iters_equal=int(meta["iterations"]) == int(r["iterations"]),
               ybar_ulp=yb_ulp, freeze_flips=flips,
               alpha_bit_equal=bool(da["bit_equal_frac"] == 1.0),
               alpha_max_abs=da["max_abs"], alpha_star_max_abs=ds["max_abs"],
               beta_max_abs=float(np.abs(beta_got - beta_ref).max()),
               b_ulp=int(ulp_distance(np.array([r["b"]]), np.array([b_ref]))[0]),
               joint_R=int(meta["joint_updates"]), joint_py=int(r["joint_updates"]))
    if kw["trace"]:
        dh = fx.arr(f"solver/{cn}/delta_history")
        ah = fx.arr(f"solver/{cn}/active_history")
        row["delta_hist_len_equal"] = bool(dh.size == r["delta_history"].size)
        row["delta_hist_max_abs"] = (float(np.abs(dh - r["delta_history"]).max())
                                     if dh.size == r["delta_history"].size else float("nan"))
        row["active_hist_equal"] = bool(ah.size == r["active_history"].size
                                        and np.array_equal(ah, r["active_history"]))
    report("solver vs R build (same Omega bytes, same opts)", **row)


@pytest.mark.parametrize("cn", CASES)
def test_preparation_recipe_from_raw_kernel(fx, report, cn):
    """Omega the core receives == R's pre-preparation kernel + the documented
    recipe, BYTE FOR BYTE (an identity: pure additions on the diagonal). This is
    the part of Phase 2's Omega preparation that can be checked exactly,
    starting from R's own kernel and therefore independent of kernel drift."""
    meta = fx.solver_cases[cn]
    raw = fx.arr(f"solver/{cn}/Omega_raw")
    Om = fx.arr(f"solver/{cn}/Omega")
    prep = raw.copy(order="F")
    d = np.diag_indices(prep.shape[0])
    prep[d] = prep[d] + meta["preparation"]["diag_jitter"]
    mu = fx.arr(f"solver/{cn}/mu")[0] if fx.has(f"solver/{cn}/mu") else 0.0
    if mu != 0.0:
        prep[d] = prep[d] + mu
    assert np.array_equal(prep.view(np.int64), Om.view(np.int64))
    spec = meta["preparation"]["spectral"]
    report("Omega preparation recipe (byte-exact from R's raw kernel)", case=cn,
           jitter=meta["preparation"]["diag_jitter"],
           spectral=spec["branch"] if spec else "n/a (Model 1)",
           mu=float(mu))
