"""Task 2, measurement 2: how does prediction spread at a FIXED KKT tolerance scale with rho_y = max(y)/min(y)?

DEVELOPMENT SCRIPT, no R. One sweep, bounded; reports the shape, derives nothing.

Design
  * synthetic Model-1 problems, N = 80, p = 3, RBF sigma = 1.5, C = 10, eps = 5 (the fixture's settings);
  * y = rho^(u - 1/2), u = affine-normalised (X w + 0.3 noise) in [0, 1], so min y = rho^-1/2, max y = rho^1/2
    EXACTLY (rho_y = rho), and y depends smoothly on X (a fit that means something, not noise);
  * for each (rho, seed) build Omega the way the port does (kernel + 1e-6 jitter), and Omega' = Omega with every
    entry multiplied by (1 + 1e-12 z_ij), z symmetric standard normal (so a 1e-12 relative perturbation, the size
    of the Part A kernel drift);
  * solve both with the default solver options at tol in {1e-2, 1e-3, 1e-4};
  * ALSO solve each Omega to tol = 1e-10 (the 'exact' optimum) so spread can be split into
    (a) distance of a tol-stopped iterate from the optimum, and (b) sensitivity of the OPTIMUM itself.

Reported per cell (over seeds): spread_fit = max_k |f - f'| / y_k, |dMAPE| in percentage points,
relative dual-objective difference, the largest KKT Delta / tol_pair of the two solves (must be <= 1 for both: same tolerance),
and the distance of each tol-stopped iterate from the optimum, max_k |f - f*| / y_k.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import psvr  # noqa: E402
from psvr._kernels import kernel_matrix, prepare_omega_m1  # noqa: E402
from task2_dual_objective import dual_obj, fitted, kkt_delta, mape  # noqa: E402

import os
KERNEL = os.environ.get("KERNEL", "rbf")      # rbf | polynomial | linear (poly: degree 2, coef0 1)
SPEC = {"rbf": {"type": "rbf", "sigma": 1.5}, "linear": {"type": "linear"},
        "polynomial": {"type": "polynomial", "degree": 2, "coef0": 1.0}}[KERNEL]
SUFFIX = "" if KERNEL == "rbf" else "_" + KERNEL
N, P_, SIGMA, C, EPS = 80, 3, 1.5, 10.0, 5.0
RHOS = [float(v) for v in os.environ.get("RHOS", "1.5,3,10,30,100,300,1000,3000,10000,30000").split(",")]
TOLS = [float(v) for v in os.environ.get("TOLS", "1e-2,1e-3,1e-4").split(",")]
SEEDS = int(os.environ.get("SEEDS", "12"))
MAXIT = int(os.environ.get("MAXIT", "5000000"))   # cap for every solve; non-converged cells are reported (conv column)
PERT = 1e-12


def make(rho, seed):
    g = np.random.default_rng(seed)
    X = g.standard_normal((N, P_))
    z = X @ np.array([1.0, -0.7, 0.4]) + 0.3 * g.standard_normal(N)
    u = (z - z.min()) / (z.max() - z.min())
    y = rho ** (u - 0.5)
    Om = np.asfortranarray(prepare_omega_m1(kernel_matrix(SPEC, X)))
    Z = g.standard_normal((N, N))
    Z = (Z + Z.T) / np.sqrt(2.0)
    Om2 = np.asfortranarray(Om * (1.0 + PERT * Z))
    Om2 = np.asfortranarray(0.5 * (Om2 + Om2.T))
    return X, y, Om, Om2


def solve(Om, y, tol, max_iter=None):
    max_iter = MAXIT if max_iter is None else max_iter
    return psvr.smo_fit(Om, y, C=C, eps=EPS, tol=tol, max_iter=max_iter, n_check=-1, n_freeze=5,
                        block_k4_enabled=True, alpha_couple=0.5, trace=False)


def main():
    rows = []
    for rho in RHOS:
        for seed in range(SEEDS):
            X, y, Om, Om2 = make(rho, seed)
            # optimum on each Omega
            t1, t2 = solve(Om, y, 1e-10), solve(Om2, y, 1e-10)
            f1s = fitted(Om, y, t1["alpha"], t1["alpha_star"], t1["b"])
            f2s = fitted(Om2, y, t2["alpha"], t2["alpha_star"], t2["b"])
            Dstar = dual_obj(Om, y, t1["alpha"], t1["alpha_star"], EPS)
            opt_spread = float((np.abs(f1s - f2s) / y).max())
            for tol in TOLS:
                r1, r2 = solve(Om, y, tol), solve(Om2, y, tol)
                f1 = fitted(Om, y, r1["alpha"], r1["alpha_star"], r1["b"])
                f2 = fitted(Om2, y, r2["alpha"], r2["alpha_star"], r2["b"])
                D1 = dual_obj(Om, y, r1["alpha"], r1["alpha_star"], EPS)
                D2 = dual_obj(Om, y, r2["alpha"], r2["alpha_star"], EPS)   # common ground: score both on Omega
                k1 = kkt_delta(Om, y, r1["alpha"], r1["alpha_star"], EPS, C, tol)[2]
                k2 = kkt_delta(Om2, y, r2["alpha"], r2["alpha_star"], EPS, C, tol)[2]
                rows.append(dict(
                    rho=rho, seed=seed, tol=tol, conv=bool(r1["converged"] and r2["converged"]),
                    it1=int(r1["iterations"]), it2=int(r2["iterations"]),
                    spread_fit=float((np.abs(f1 - f2) / y).max()),
                    dmape_pp=abs(mape(f1, y) - mape(f2, y)),
                    dD_rel=abs(D1 - D2) / abs(Dstar),
                    subopt_rel=float(max((Dstar - D1), (Dstar - D2)) / abs(Dstar)),
                    kkt_ratio=float(max(k1, k2)),
                    dist_opt=float(max((np.abs(f1 - f1s) / y).max(), (np.abs(f2 - f2s) / y).max())),
                    opt_spread=opt_spread, it_changed=bool(r1["iterations"] != r2["iterations"])))
        print(f"rho={rho:g} done", file=sys.stderr, flush=True)
    return rows


def q(a, p):
    return float(np.percentile(a, p))


def report(rows):
    out = []
    out.append("# Task 2 sweep: prediction spread vs rho_y at fixed KKT tolerance\n")
    out.append(f"N={N}, p={P_}, kernel={KERNEL} (RBF sigma={SIGMA}), C={C}, eps={EPS}; {SEEDS} seeds per cell; Omega perturbed by (1 + {PERT:g} z_ij) "
               "(symmetric z). `spread` = max_k |f - f'|/y_k between the two solves; "
               "`dist_opt` = max_k |f - f*|/y_k, f* from a tol=1e-10 solve on the same Omega; "
               "`opt_spread` = the same spread between the two tol=1e-10 solves (sensitivity of the OPTIMUM). "
               "`conv` = fraction of cells in which both solves converged; `KKT` = the larger Delta/tol_pair of the two (must be <= 1).\n")
    for tol in TOLS:
        out.append(f"\n## tol = {tol:g}\n")
        out.append("| rho_y | conv | spread med | spread p90 | spread max | dMAPE med (pp) | dD/D med | subopt (D*-D)/D* med | dist_opt med | opt_spread max | KKT max | trajectory changed |")
        out.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        meds = []
        for rho in RHOS:
            R = [r for r in rows if r["tol"] == tol and r["rho"] == rho]
            s = np.array([r["spread_fit"] for r in R])
            meds.append(np.median(s))
            out.append(f"| {rho:g} | {np.mean([r['conv'] for r in R]):.2f} | {np.median(s):.2e} | {q(s,90):.2e} | {s.max():.2e} | "
                       f"{np.median([r['dmape_pp'] for r in R]):.2e} | {np.median([r['dD_rel'] for r in R]):.1e} | "
                       f"{np.median([r['subopt_rel'] for r in R]):.1e} | {np.median([r['dist_opt'] for r in R]):.2e} | "
                       f"{max(r['opt_spread'] for r in R):.1e} | {max(r['kkt_ratio'] for r in R):.2f} | "
                       f"{sum(r['it_changed'] for r in R)}/{len(R)} |")
        # log-log slope of the median spread, over rho >= 10 with spread above float noise
        x = np.log10(RHOS)
        m = np.array(meds)
        for lo, hi in ((10, 1e3), (1e3, 3e4), (10, 3e4)):
            sel = [(a, b) for a, b in zip(x, m) if lo <= 10 ** a <= hi and b > 0]
            if len(sel) >= 3:
                sl = np.polyfit([a for a, _ in sel], np.log10([b for _, b in sel]), 1)[0]
                out.append(f"\nlog-log slope of median spread vs rho_y over [{lo:g}, {hi:g}]: **{sl:.2f}**")
    return "\n".join(out)


if __name__ == "__main__":
    rows = main()
    (HERE.parent / "results" / f"task2_rho_sweep{SUFFIX}.json").write_text(json.dumps(rows))
    md = report(rows)
    (HERE.parent / "results" / f"task2_rho_sweep{SUFFIX}.md").write_text(md + "\n")
    print(md)
