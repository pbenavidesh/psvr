"""Task 2, measurement 1: is the 5.5 % a defect of the port or a property of the problem?

DEVELOPMENT SCRIPT. Needs no R: it consumes the committed fixtures (R's Omega, R's duals) and the port.

For `m1_rbf_extreme` (and `m2_odd_rbf_extreme` via its own prepared Omega) take

    solution R   (duals R's SMO returned, the committed fixture)
    solution py  (duals the port's SMO returns from the port's own Omega)

and evaluate BOTH on BOTH Omegas (R's, and the port's), so "different solution" is separated from
"different problem". Dual objective (to maximise), as specified:

    D(beta) = -0.5 beta' Omega beta + sum y beta - (eps/100) sum y (alpha + alpha*)

Because the solver stops at tol = 1e-3 (relative to y), two converged solutions are NOT expected to agree
to 1e-10 in D: the stopping rule only certifies a KKT gap. So each solution is also given a
SOLVER-INDEPENDENT certificate of how far from optimal it can be: the Frank-Wolfe gap

    gap(x) = max_{z feasible} grad F(x)' (x - z)  >=  F(x) - F*          (F = -D convex)

computed with an LP over the box 0 <= alpha, alpha* <= 100C/y_k and sum alpha = sum alpha*. F(x)-F* <= gap(x)
holds for any convex F, whatever produced x. And a TIGHT solve (tol 1e-10) gives F* itself on each Omega.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tests"))
import psvr  # noqa: E402
from conftest import Fixtures  # noqa: E402
from psvr._kernels import kernel_matrix, prepare_omega_m1  # noqa: E402

JIT = 1e-6


def dual_obj(Om, y, a, s, eps):
    b = a - s
    return float(-0.5 * b @ Om @ b + y @ b - (eps / 100.0) * (y * (a + s)).sum())


def fw_gap(Om, y, a, s, eps, C):
    """F - F* <= gap. Gradient of F = -D wrt (alpha, alpha*)."""
    sc = eps / 100.0
    Ob = Om @ (a - s)
    ga = Ob + y * (sc - 1.0)        # = -tau_alpha
    gs = -Ob + y * (1.0 + sc)       # = +tau_astar
    g = np.concatenate([ga, gs])
    x = np.concatenate([a, s])
    ck = 100.0 * C / y
    n = y.size
    res = linprog(g, A_eq=np.concatenate([np.ones(n), -np.ones(n)])[None, :], b_eq=[0.0],
                  bounds=[(0.0, c) for c in np.concatenate([ck, ck])], method="highs")
    assert res.status == 0
    return float(g @ x - res.fun)


def kkt_delta(Om, y, a, s, eps, C, tol):
    """The solver's own stopping quantity on this Omega: WSS1 Delta = max_up tau - min_down tau."""
    sc = eps / 100.0
    Ob = Om @ (a - s)
    ta, ts = y * (1 - sc) - Ob, y * (1 + sc) - Ob
    ck, tb = 100.0 * C / y, 1e-10
    up = np.concatenate([ta[a < ck - tb], ts[s > tb]])
    dn = np.concatenate([ta[a > tb], ts[s < ck - tb]])
    ids_up = np.concatenate([np.flatnonzero(a < ck - tb), np.flatnonzero(s > tb)])
    ids_dn = np.concatenate([np.flatnonzero(a > tb), np.flatnonzero(s < ck - tb)])
    iu, jd = np.argmax(up), np.argmin(dn)
    delta = up[iu] - dn[jd]
    tol_pair = tol * max(y[ids_up[iu]], y[ids_dn[jd]])
    return float(delta), float(tol_pair), float(delta / tol_pair)


def fitted(Om, y, a, s, b):
    be = a - s
    return Om @ be - JIT * be + b          # R: as.numeric(Omega %*% beta) - 1e-6 beta + b


def mape(f, y):
    return float(100.0 * np.mean(np.abs(f - y) / y))


def b_of(Om, y, a, s, eps, C):
    """Bias exactly as the solver recovers it (free duals), to score a duals-only candidate on any Omega."""
    sc = eps / 100.0
    Ob = Om @ (a - s)
    ck, tv = 100.0 * C / y, 1e-10
    ta, ts = y * (1 - sc) - Ob, y * (1 + sc) - Ob
    v = np.concatenate([ta[(a > tv) & (a < ck - tv)], ts[(s > tv) & (s < ck - tv)]])
    return float(v.mean())


def run(case, fx, quiet=False):
    m = fx.solver_cases[case]
    o = m["opts"]
    X, y = fx.arr(f"solver/{case}/X"), fx.arr(f"solver/{case}/y")
    Om_R = fx.arr(f"solver/{case}/Omega")
    aR, sR = fx.arr(f"solver/{case}/alpha"), fx.arr(f"solver/{case}/alpha_star")
    bR = float(fx.arr(f"solver/{case}/b")[0])
    kp = fx.provenance["kernel_params"][m["kernel"]]
    spec = {"type": "rbf", "sigma": kp["sigma"]}
    C, eps, tol = float(o["C"]), float(o["eps"]), float(o["tol"])
    kw = dict(C=C, eps=eps, tol=tol, max_iter=int(o["max_iter"]), n_check=int(o["n_check"]),
              n_freeze=int(o["n_freeze"]), block_k4_enabled=bool(o["block_k4_enabled"]),
              alpha_couple=float(o["alpha_couple"]), trace=False)
    sym = m["model"] != "mape"
    if sym:
        from psvr._kernels import sym_kernel_matrix, prepare_omega_m2
        Om_py = np.asfortranarray(prepare_omega_m2(sym_kernel_matrix(spec, X, m["a"]))[0])
    else:
        Om_py = np.asfortranarray(prepare_omega_m1(kernel_matrix(spec, X)))
    r = psvr.smo_fit(Om_py, y, **kw)
    aP, sP, bP = r["alpha"], r["alpha_star"], float(r["b"])
    tight = dict(kw, tol=1e-10, max_iter=20_000_000)
    tR, tP = psvr.smo_fit(np.asfortranarray(Om_R), y, **tight), psvr.smo_fit(Om_py, y, **tight)

    print(f"\n===== {case}: N={y.size}, y ratio {y.max()/y.min():.3g}, C={C}, eps={eps}, tol={tol}")
    print(f"iterations  R {m['iterations']}  port {r['iterations']}   tight(1e-10): on R's Omega {tR['iterations']} (conv {tR['converged']}), "
          f"on port's Omega {tP['iterations']} (conv {tP['converged']})")
    print(f"max |Omega_R - Omega_py| / max|Omega| = {np.abs(Om_R-Om_py).max()/np.abs(Om_R).max():.2e}")
    sols = {"R duals": (aR, sR, bR), "port duals": (aP, sP, bP),
            "tight on R's Omega": (tR["alpha"], tR["alpha_star"], tR["b"]),
            "tight on port's Omega": (tP["alpha"], tP["alpha_star"], tP["b"])}
    omegas = {"R's Omega": Om_R, "port's Omega": Om_py}
    ck = 100.0 * C / y
    rows = []
    for on, Om in omegas.items():
        ref = tR if on == "R's Omega" else tP
        Fstar = dual_obj(Om, y, ref["alpha"], ref["alpha_star"], eps)   # D* from the tight solve on THIS Omega
        for sn, (a, s, b) in sols.items():
            D = dual_obj(Om, y, a, s, eps)
            gap = fw_gap(Om, y, a, s, eps, C)
            dl, tp, ratio = kkt_delta(Om, y, a, s, eps, C, tol)
            f = fitted(Om, y, a, s, b)
            rows.append((on, sn, D, (Fstar - D) / abs(Fstar), gap / abs(Fstar), dl, ratio,
                         float((a - s).sum()), float(max((a - ck).max(), (s - ck).max(), -a.min(), -s.min())), mape(f, y)))
    print(f"\n{'evaluated on':<14}{'solution':<24}{'dual objective D':>20}{'(D*-D)/|D*|':>13}{'FW gap/|D*|':>13}"
          f"{'KKT Delta':>11}{'Delta/tol_pair':>15}{'sum beta':>10}{'box viol':>10}{'train MAPE %':>13}")
    for r_ in rows:
        print(f"{r_[0]:<14}{r_[1]:<24}{r_[2]:>20.12f}{r_[3]:>13.2e}{r_[4]:>13.2e}{r_[5]:>11.3e}{r_[6]:>15.3f}{r_[7]:>10.1e}{r_[8]:>10.1e}{r_[9]:>13.5f}")

    # prediction spreads (fitted values, % of y) on R's Omega, the common ground
    def fv(sn, on):
        a, s, b = sols[sn]
        return fitted(omegas[on], y, a, s, b)
    print("\nmax_k |f_i - f_j| / y_k  (fitted values; each solution's own Omega unless stated)")
    pairs = [("R duals", "R's Omega", "port duals", "port's Omega"),
             ("R duals", "R's Omega", "port duals", "R's Omega"),
             ("tight on R's Omega", "R's Omega", "tight on port's Omega", "port's Omega"),
             ("R duals", "R's Omega", "tight on R's Omega", "R's Omega"),
             ("port duals", "port's Omega", "tight on port's Omega", "port's Omega")]
    for s1, o1, s2, o2 in pairs:
        d = np.abs(fv(s1, o1) - fv(s2, o2)) / y
        print(f"  {s1} @ {o1}  vs  {s2} @ {o2}:  max {d.max():.3e}   median {np.median(d):.3e}")
    # dual-variable difference of the two tight solutions
    dd = np.abs((tR['alpha'] - tR['alpha_star']) - (tP['alpha'] - tP['alpha_star'])).max() / ck.max()
    print(f"  max|beta_tightR - beta_tightP| / C_max = {dd:.3e}")
    return rows


if __name__ == "__main__":
    fx = Fixtures()
    for c in (sys.argv[1:] or ["m1_rbf_extreme", "m2_odd_rbf_extreme"]):
        run(c, fx)
