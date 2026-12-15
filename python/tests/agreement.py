"""The cross-implementation agreement guarantee (R psvr vs this port), as executable definitions.

Used by (a) crossimpl/ (the live R-vs-Python gate, its own CI job) and (b) tests/test_cross_fixture.py (the
same comparison against COMMITTED R output, no R at run time). Derivation and conditions: CROSS_IMPL.md.

A functional fit/predict pipeline is defined here ONLY so the end-to-end user path can be compared before an
estimator exists; it composes the package's functions and adds no numerics of its own.
"""
from __future__ import annotations

import numpy as np

import psvr
from bounds import lu_forward_bound, spec_kernel_bound, spec_sym_bound
from psvr._kernels import (JITTER, kernel_matrix, prepare_omega_m1, prepare_omega_m2, sym_kernel_matrix)
from psvr._lssvr import assemble_bordered_system, resolve_precondition, solve_bordered

# SCOPE (fix/g2-scope; PSVR_STATUS.md 22.2, 24.9.1): this envelope is a statement about the FITTED VALUES ON THE
# TRAINING SAMPLES (`spread_fit`, the quantity it was calibrated on). It is asserted on that term only. The held-out
# term `spread_pred` is REPORTED and never judged against it: no envelope was ever declared or calibrated for
# held-out predictions under Models 1-2 (CROSS_IMPL.md says so for Models 3-4 only).
# Envelope for the MAPE-SVR (SMO) models, calibrated on python/scripts/task2_rho_sweep.py (360 cells,
# 3 tolerances, rho_y 1.5..3e4, Omega perturbed at 1e-12): max over cells with rho_y >= 3 of
#   max_k |f - f'|/y_k  /  (tol * sqrt(rho_y))   =  10.17.     NO safety factor; it is a sample maximum.
# polynomial / linear: NO envelope is declared (nan). Their sweeps (results/task2_rho_sweep_{polynomial,linear}.md,
# 8 seeds x 5 rho_y, cap 4e5 iterations) converge ONLY at rho_y = 1.5 (15 of 16 cells there, 0 of 64 at rho_y >= 10),
# so there is nothing to calibrate beyond one rho_y: the guarantee for them is G1 (certificates) alone.
# OPEN DEBT (value untouched): this constant is a single-solver self-sensitivity statistic used as a cross-implementation
# bound; see python/DESIGN.md "Open debt: what SMO_ENVELOPE_C calibrates, and what it is used for".
SMO_ENVELOPE_C = {"rbf": 10.2, "polynomial": float("nan"), "linear": float("nan")}
SMO_ENVELOPE_EXPONENT = 0.5


def spec_of(kernel: str, sigma=1.5, degree=2, coef0=1.0) -> dict:
    return {"rbf": {"type": "rbf", "sigma": sigma}, "linear": {"type": "linear"},
            "polynomial": {"type": "polynomial", "degree": degree, "coef0": coef0}}[kernel]


def cross_kernel(spec, Xnew, X, a):
    """K(Xnew, X) or its symmetrised form 0.5 (K(Xnew, X) + a K(Xnew, -X))."""
    K = kernel_matrix(spec, Xnew, X)
    if a is None:
        return K
    return 0.5 * (K + a * kernel_matrix(spec, Xnew, np.asfortranarray(-X)))


def fit_predict(model, spec, X, y, Xnew, a=None, *, C=10.0, eps=5.0, tol=1e-3, max_iter=1_000_000, gamma=10.0,
                precondition="auto"):
    """End-to-end Python fit and prediction. model in {"mape", "rmspe"}; a in {None, 1, -1}."""
    X, Xnew = np.asfortranarray(X), np.asfortranarray(Xnew)
    out = {}
    if model == "mape":
        raw = kernel_matrix(spec, X) if a is None else sym_kernel_matrix(spec, X, a)
        Om = np.asfortranarray(prepare_omega_m1(raw) if a is None else prepare_omega_m2(raw)[0])
        r = psvr.smo_fit(Om, y, C=C, eps=eps, tol=tol, max_iter=max_iter, n_check=-1, n_freeze=5,
                         block_k4_enabled=True, alpha_couple=0.5, trace=False)
        beta = r["alpha"] - r["alpha_star"]
        jit = JITTER["m1"] if a is None else JITTER["m2"]
        # R's decision function PRUNES to the support vectors, sv_idx = which(abs(beta) > tol) (R/mape_svr.R:155,
        # mape_sym_svr.R:179), zeroes the pruned entries in the training fitted values and predicts against X[sv]. The
        # pruned function is what is compared, on both sides (fix/sv-pruning-parity; CROSS_IMPL.md). alpha / alpha*
        # stay full length. Same operations, same order as the estimator, so the two are bit-identical.
        sv = np.flatnonzero(np.abs(beta) > tol)
        beta_sv = np.zeros_like(beta)
        beta_sv[sv] = beta[sv]
        out.update(alpha=r["alpha"], alpha_star=r["alpha_star"], b=float(r["b"]), converged=bool(r["converged"]),
                   iterations=int(r["iterations"]), Omega=Om, support=sv, fitted=Om @ beta_sv - jit * beta_sv + r["b"])
        out["pred"] = (np.full(Xnew.shape[0], float(r["b"])) if sv.size == 0 else
                       cross_kernel(spec, Xnew, np.asfortranarray(X[sv]), a) @ beta[sv] + r["b"])
    else:
        raw = kernel_matrix(spec, X) if a is None else sym_kernel_matrix(spec, X, a)
        A, rhs = assemble_bordered_system(raw, y, gamma, resolve_precondition(precondition, y))
        sol = solve_bordered(A, rhs)
        alpha = sol[1:] / y if resolve_precondition(precondition, y) else sol[1:]
        fitted = y - (JITTER["m3"] + y * y / gamma) * alpha
        out.update(alpha=alpha, b=float(sol[0]), A=A, sol=sol, fitted=fitted, converged=True, iterations=0)
        out["pred"] = cross_kernel(spec, Xnew, X, a) @ alpha + sol[0]
    return out


def fit_predict_estimator(model, spec, X, y, Xnew, a=None, *, C=10.0, eps=5.0, tol=1e-3, max_iter=1_000_000,
                          gamma=10.0, precondition="auto"):
    """The USER path: ``MapeSVR`` / ``RmspeLSSVR`` ``.fit(X, y).predict(Xnew)``, given the same hyper-parameters
    the functional path gets.

    The bounds in CROSS_IMPL.md are stated on the functional layer's quantities (the prepared Omega, the bordered
    system A, the fitted values). They are recomputed here from ``fit_predict``, and the estimator's outputs are
    asserted BIT-IDENTICAL to that path's alpha, alpha*, b, convergence flag, iteration count and held-out
    predictions. That assertion is what makes "the bounds apply unchanged" true for the estimator: it adds no
    numerics, so every bound derived on the functional layer holds for it exactly. The returned dict is the
    functional one with the estimator's values (equal bit for bit) in place."""
    import warnings

    from psvr import MapeSVR, RmspeLSSVR
    fn = fit_predict(model, spec, X, y, Xnew, a, C=C, eps=eps, tol=tol, max_iter=max_iter, gamma=gamma,
                     precondition=precondition)
    kern = dict(kernel=spec["type"], sym_type={None: "none", 1: "even", -1: "odd"}[a])
    kern.update({k: spec[k] for k in ("sigma", "degree", "coef0") if k in spec})
    if model == "mape":
        est = MapeSVR(C=C, epsilon=eps, tol=tol, max_iter=max_iter, **kern)
    else:
        est = RmspeLSSVR(Gamma=gamma, precondition=precondition, **kern)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")           # non-convergence is reported through converged_, as in the judge
        est.fit(np.asarray(X), np.asarray(y))
        pred = est.predict(np.asarray(Xnew))
    bits = lambda v: np.ascontiguousarray(v, dtype=np.float64).view(np.int64)
    out = dict(fn)
    if model == "mape":
        assert np.array_equal(bits(est.alpha_), bits(fn["alpha"])), "estimator alpha differs from the functional layer"
        assert np.array_equal(bits(est.alpha_star_), bits(fn["alpha_star"])), "estimator alpha* differs"
        assert est.converged_ == fn["converged"] and est.n_iter_ == fn["iterations"]
        assert np.array_equal(est.support_, fn["support"]), "estimator support_ differs from the functional layer"
        assert np.array_equal(bits(est.dual_coef_), bits((fn["alpha"] - fn["alpha_star"])[fn["support"]])), \
            "estimator pruned dual_coef_ differs from the functional layer"
        out.update(alpha=est.alpha_, alpha_star=est.alpha_star_, converged=est.converged_, iterations=est.n_iter_)
    else:
        assert np.array_equal(bits(est.dual_coef_), bits(fn["alpha"])), "estimator alpha differs from the functional layer"
        out.update(alpha=est.dual_coef_)
    assert bits([est.intercept_])[0] == bits([fn["b"]])[0], "estimator intercept differs"
    assert np.array_equal(bits(pred), bits(fn["pred"])), "estimator predictions differ from the functional layer"
    out.update(b=est.intercept_, pred=pred, via="estimator")
    return out


# ------------------------------------------------------------------------ metrics ----
def mape(f, y):
    return float(100.0 * np.mean(np.abs(f - y) / y))


def rmspe(f, y):
    return float(100.0 * np.sqrt(np.mean(((f - y) / y) ** 2)))


# ------------------------------------------------------------- LS-SVR (models 3, 4) ----
def _kernel_drift_bound(spec, X1, X2, K_ref, a):
    """Part-A per-entry bound on |K_py - K_R| for K(X1, X2), or on its symmetrised form (a = +-1)."""
    if a is None:
        return spec_kernel_bound(spec, X1, X2, K_ref)
    Kn = kernel_matrix(spec, X1, np.asfortranarray(-X2))
    from bounds import bound_sym
    return bound_sym(spec_kernel_bound(spec, X1, X2, K_ref), spec_kernel_bound(spec, X1, np.asfortranarray(-X2), Kn),
                     K_ref, Kn)[0]


def ls_agreement(spec, a, X, y, Xnew, py, ref, gamma, precond):
    """Derived guarantee for Models 3/4 (no solver tolerance involved: a direct solve).

    Returns dict(sol_use, pred_use, pred_bound_max, kappa, eta, bound_x):
      * ||x_py - x_R||_inf / ||x_R||_inf  <=  lu_forward_bound(A_py, d_in)   (x = (b, alpha_bar), the solved system;
        d_in from the Part A kernel bound pushed through the assembly: Omega -> (P P') o Omega when preconditioned);
      * per held-out point  |f_py - f_R| <= sum_j dK_xj |alpha_R,j|  +  (sum_j |K_xj| + 1) ||dalpha||_inf-ish, where
        ||d(b, alpha)||_inf <= bound_x ||x_R||_inf and alpha = alpha_bar / y so ||dalpha|| <= ||dx|| / min(y) (precond).
      `use` = observed / bound (<= 1 passes).
    First-order in the drift (second-order terms dK * d alpha are below 1e-12 of the bound)."""
    N = y.size
    raw_py = kernel_matrix(spec, X) if a is None else sym_kernel_matrix(spec, X, a)
    Bk = _kernel_drift_bound(spec, X, X, raw_py, a)
    P = 1.0 / y if precond else np.ones(N)
    dA = np.zeros((N + 1, N + 1))
    dA[1:, 1:] = np.outer(P, P) * Bk
    dA[0, 1:] = dA[1:, 0] = 0.0              # border P: exact (1/y is one correctly-rounded division on both sides)
    A = py["A"]
    d_in = float(np.linalg.norm(dA, np.inf) / np.linalg.norm(A, np.inf))
    kappa, eta, bx = lu_forward_bound(A, d_in=d_in)
    xR = np.concatenate(([ref["b"]], ref["alpha"] * (y if precond else 1.0)))
    xP = py["sol"]
    sol_obs = float(np.linalg.norm(xP - xR, np.inf) / np.linalg.norm(xR, np.inf))
    dx = bx * np.linalg.norm(xR, np.inf)
    dalpha = dx / (y.min() if precond else 1.0)
    Kx = cross_kernel(spec, Xnew, X, a)
    dK = _kernel_drift_bound(spec, Xnew, X, Kx, a)
    bound_pt = dK @ np.abs(ref["alpha"]) + (np.abs(Kx).sum(axis=1)) * dalpha + dx
    obs_pt = np.abs(py["pred"] - ref["pred"])
    return dict(sol_use=sol_obs / bx if np.isfinite(bx) else float("nan"), bound_x=bx, kappa=kappa, eta=eta,
                d_in=d_in, pred_use=float(np.max(obs_pt / bound_pt)), pred_bound_max=float(bound_pt.max()))


# ----------------------------------------------------------- MAPE-SVR (models 1, 2) ----
def dual_objective(Om, y, alpha, alpha_star, eps):
    be = alpha - alpha_star
    return float(-0.5 * be @ Om @ be + y @ be - (eps / 100.0) * (y * (alpha + alpha_star)).sum())


def kkt_ratio(Om, y, alpha, alpha_star, eps, C, tol):
    """The solver's own stopping quantity on THIS Omega: WSS1 Delta / tol_pair (<= 1 means inside tolerance)."""
    sc = eps / 100.0
    Ob = Om @ (alpha - alpha_star)
    ta, ts = y * (1 - sc) - Ob, y * (1 + sc) - Ob
    ck, tb = 100.0 * C / y, 1e-10
    iu = np.concatenate([np.flatnonzero(alpha < ck - tb), np.flatnonzero(alpha_star > tb)])
    idn = np.concatenate([np.flatnonzero(alpha > tb), np.flatnonzero(alpha_star < ck - tb)])
    up = np.concatenate([ta[alpha < ck - tb], ts[alpha_star > tb]])
    dn = np.concatenate([ta[alpha > tb], ts[alpha_star < ck - tb]])
    i, j = int(np.argmax(up)), int(np.argmin(dn))
    return float((up[i] - dn[j]) / (tol * max(y[iu[i]], y[idn[j]])))


def smo_envelope(rho_y, tol, kernel="rbf"):
    """Empirical envelope for max_k |f_py - f_R| / y_k between two CONVERGED SMO fits (see SMO_ENVELOPE_C)."""
    return SMO_ENVELOPE_C[kernel] * tol * rho_y ** SMO_ENVELOPE_EXPONENT


def fw_gap(Om, y, alpha, alpha_star, eps, C):
    """Solver-independent certificate: F(x) - F* <= gap(x) = max_{z feasible} grad F(x)'(x - z), F = -dual.
    (Frank-Wolfe gap; an LP over 0 <= alpha, alpha* <= 100 C / y, sum alpha = sum alpha*.)"""
    from scipy.optimize import linprog
    sc, n = eps / 100.0, y.size
    Ob = Om @ (alpha - alpha_star)
    g = np.concatenate([Ob + y * (sc - 1.0), -Ob + y * (1.0 + sc)])
    ck = 100.0 * C / y
    res = linprog(g, A_eq=np.concatenate([np.ones(n), -np.ones(n)])[None, :], b_eq=[0.0],
                  bounds=[(0.0, c) for c in np.concatenate([ck, ck])], method="highs")
    assert res.status == 0
    return float(g @ np.concatenate([alpha, alpha_star]) - res.fun)


def mape_agreement(Om_py, y, py, ref, eps, C, tol, kernel="rbf"):
    """Guarantee for Models 1/2 between two CONVERGED fits.

    RIGOROUS, asserted (G1), all on the Omega the python side solved (R's differs by <= the Part A drift):
      kkt_*       each solution satisfies the solver's own stopping rule (Delta / tol_pair <= 1);
      feas_*      sum(alpha) = sum(alpha*) and the box |beta_k| <= 100C/y_k hold to 1e-9 relative;
      dobj_ok     |D_py - D_R| <= max(gap_py, gap_R)  (both lie in [D*-gap, D*]; gap = Frank-Wolfe certificate).
    RIGOROUS, reported: the energy-norm bound on the fitted values. F(x) - F* >= (1/2) d' Omega d with
      d = beta - beta*, so with E = sqrt(2 gap_py) + sqrt(2 gap_R):  |(Omega d)_k| <= sqrt(Omega_kk) E; `vacuity` =
      max_k of that over y_k. It is > 1 at high rho_y: the certificate cannot pin predictions, the point of CROSS_IMPL.md.
    EMPIRICAL, asserted (G2): spread_fit = max_k |f_py(x_k) - f_R(x_k)|/y_k <= smo_envelope(rho_y, tol, kernel), over the
    TRAINING samples. Held-out predictions are not covered (see the SCOPE note at SMO_ENVELOPE_C)."""
    rho = float(y.max() / y.min())
    ck = 100.0 * C / y
    gp, gr = fw_gap(Om_py, y, py["alpha"], py["alpha_star"], eps, C), fw_gap(Om_py, y, ref["alpha"], ref["alpha_star"], eps, C)
    Dp, Dr = dual_objective(Om_py, y, py["alpha"], py["alpha_star"], eps), dual_objective(Om_py, y, ref["alpha"], ref["alpha_star"], eps)
    feas = lambda a, s: bool(abs(a.sum() - s.sum()) <= 1e-9 * (1 + (a + s).sum()) and np.all(a <= ck * (1 + 1e-12)) and np.all(s <= ck * (1 + 1e-12)) and a.min() >= 0 and s.min() >= 0)
    E = np.sqrt(2 * max(gp, 0)) + np.sqrt(2 * max(gr, 0))
    spread_fit = float(np.max(np.abs(py["fitted"] - ref["fitted"]) / y))
    env = smo_envelope(rho, tol, kernel)
    return dict(kkt_py=kkt_ratio(Om_py, y, py["alpha"], py["alpha_star"], eps, C, tol),
                kkt_ref=kkt_ratio(Om_py, y, ref["alpha"], ref["alpha_star"], eps, C, tol),
                feas_py=feas(py["alpha"], py["alpha_star"]), feas_ref=feas(ref["alpha"], ref["alpha_star"]),
                gap_py=gp, gap_ref=gr, dobj=abs(Dp - Dr), dobj_ok=bool(abs(Dp - Dr) <= max(gp, gr) * (1 + 1e-9) + 1e-9 * abs(Dp)),
                vacuity=float(np.max(np.sqrt(np.diag(Om_py)) * E / y)),
                rho_y=rho, spread_fit=spread_fit, envelope=env, use_fit=spread_fit / env)


# ------------------------------------------------------------------- one case, judged ----
def judge_case(c, ref, hyper, path="functional"):
    """Fit case ``c`` in Python and judge it against R's output ``ref`` (dict: fitted, pred, b[0], alpha,
    [alpha_star], converged, [precondition_applied]). Returns (row, failures). Shared by crossimpl/run.py (live R)
    and tests/test_cross_fixture.py (committed R output)."""
    spec = spec_of(c["kernel"], hyper["sigma"], hyper["degree"], hyper["coef0"])
    ref = dict(ref)
    ref["b"] = float(np.atleast_1d(ref["b"])[0])
    fit = {"functional": fit_predict, "estimator": fit_predict_estimator}[path]
    py = fit(c["model"], spec, c["X"], c["y"], c["Xnew"], c["a"], C=hyper["C"], eps=hyper["eps"],
             tol=hyper["tol"], max_iter=hyper["max_iter"], gamma=hyper["gamma"])
    fails = []
    row = dict(id=c["id"], model=c["model"], kernel=c["kernel"], a=c["a"], rho=c["rho"])
    row["mape_test_py"], row["mape_test_R"] = mape(py["pred"], c["ynew"]), mape(ref["pred"], c["ynew"])
    row["rmspe_test_py"], row["rmspe_test_R"] = rmspe(py["pred"], c["ynew"]), rmspe(ref["pred"], c["ynew"])
    row["spread_fit"] = float(np.max(np.abs(py["fitted"] - ref["fitted"]) / c["y"]))
    row["spread_pred"] = float(np.max(np.abs(py["pred"] - ref["pred"]) / c["ynew"]))
    row["conv_py"], row["conv_R"] = py["converged"], bool(ref["converged"])
    if row["conv_py"] != row["conv_R"]:
        fails.append((c["id"], f"convergence flag differs: py {row['conv_py']} R {row['conv_R']}"))
    if c["model"] == "rmspe":
        r = ls_agreement(spec, c["a"], c["X"], c["y"], c["Xnew"], py, dict(ref, y=c["y"]), hyper["gamma"],
                         bool(ref["precondition_applied"]))
        row.update(r)
        row["use"] = max(r["sol_use"], r["pred_use"])
        row["tier"] = "LS (derived bound)"
        if not (row["use"] <= 1.0):
            fails.append((c["id"], f"LS bound violated: use={row['use']:.3g}"))
    else:
        m = mape_agreement(py["Omega"], c["y"], py, ref, hyper["eps"], hyper["C"], hyper["tol"], c["kernel"])
        row.update(m)
        row["tier"] = "SMO (G1 certificates + G2 envelope)"
        if not (py["converged"] and row["conv_R"]):
            row["tier"] += " [NOT CONVERGED: outside the guarantee]"
            row["use_fit"] = float("nan")
        else:
            # ASSERTED: use_fit = spread_fit / envelope (training-sample fitted values; nan: no envelope declared).
            # REPORTED, NOT ASSERTED: spread_pred (held-out); no `use` key exists for MAPE rows, by design.
            if m["kkt_py"] > 1 or m["kkt_ref"] > 1:
                fails.append((c["id"], f"solution outside the KKT tolerance: {m['kkt_py']:.3f} / {m['kkt_ref']:.3f}"))
            if not (m["feas_py"] and m["feas_ref"]):
                fails.append((c["id"], "infeasible dual solution"))
            if not m["dobj_ok"]:
                fails.append((c["id"], f"dual objectives differ by more than the certified gaps: {m['dobj']:.3g} > max({m['gap_py']:.3g}, {m['gap_ref']:.3g})"))
            if not np.isfinite(m["envelope"]):
                row["tier"] = "SMO (G1 certificates only: no envelope declared for this kernel)"
            elif row["use_fit"] > 1:
                fails.append((c["id"], f"SMO envelope exceeded on the training fit: use_fit={row['use_fit']:.3g}"))
    return row, fails
