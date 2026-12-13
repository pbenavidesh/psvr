#!/usr/bin/env python
"""DIAGNOSTIC (PSVR_STATUS.md section 24.8). Not a gate; asserts nothing; touches no shipped file.

Task 2: does `spread_pred` follow how far apart the R and Python SMO trajectories end (|iter_R - iter_py|), with rho_y
only as an amplifier?   log(spread) ~ a + b log(rho) + c log(1+|d|)
Task 3: exponent of rho_y in the calibration data of the envelope (python/results/task2_rho_sweep.json, rho >= 3 -> 324 cells).

Design (fixed in crossimpl/diag_envelope_predictions.md, commit e1385d6, BEFORE any fit):
  * 16 diag JSONs -> distinct (inputs sha, r_out sha) environments; duplicates dropped.
  * sample A = RBF converged on both sides (primary); sample B = all converged MAPE (+ kernel dummies).
  * spread == 0 dropped and counted (sensitivity: floor 1e-16).
  * inference = cluster bootstrap over cases (task 2) / stratified over (rho, seed) problems (task 3); no naive OLS CIs.
Usage: python -I crossimpl/diag_trajectory_fit.py > crossimpl/diag_trajectory_fit.md
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
B = 5000
rng = np.random.default_rng(20261213)


def ols(X, y):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta


def r2(X, y):
    if X.shape[1] == 0:
        return 0.0
    X1 = np.column_stack([np.ones(len(y)), X])
    res = y - X1 @ ols(X1, y)
    return 1.0 - res @ res / ((y - y.mean()) @ (y - y.mean()))


def boot(X, y, clusters, strata=None, B=B):
    """Cluster bootstrap of OLS coefficients (X includes the intercept column). Returns (point, lo, hi, n_ok)."""
    pt = ols(X, y)
    ids = {}
    for i, c in enumerate(clusters):
        ids.setdefault(c, []).append(i)
    keys = list(ids)
    if strata is None:
        groups = [keys]
    else:
        sg = {}
        for k in keys:
            sg.setdefault(strata[k], []).append(k)
        groups = list(sg.values())
    out = []
    for _ in range(B):
        pick = []
        for g in groups:
            pick += [g[j] for j in rng.integers(0, len(g), len(g))]
        idx = np.concatenate([ids[k] for k in pick])
        Xb, yb = X[idx], y[idx]
        if np.linalg.matrix_rank(Xb) < X.shape[1]:
            continue
        out.append(ols(Xb, yb))
    out = np.array(out)
    return pt, np.percentile(out, 2.5, axis=0), np.percentile(out, 97.5, axis=0), len(out)


def fmt(pt, lo, hi, names):
    return "; ".join(f"{n} = {p:+.3f} [{l:+.3f}, {h:+.3f}]" for n, p, l, h in zip(names, pt, lo, hi))


# ---------------------------------------------------------------- Task 2
def load_envs():
    envs = {}
    for f in sorted(glob.glob(str(ROOT / "crossimpl" / "diag_results" / "*.json"))):
        d = json.load(open(f))
        key = (d["inputs_bin_sha256"][:8], d["r_out_bin_sha256"][:8])
        if key not in envs:
            envs[key] = (Path(f).stem, d)
    return envs


def rows_of(envs, kernels):
    R = []
    for key, (name, d) in envs.items():
        for c in d["cases"]:
            if c["model"] == "mape" and c["converged_R"] and c["converged_py"] and c["kernel"] in kernels:
                R.append(dict(env=key, envname=name, id=c["id"], kernel=c["kernel"], rho=c["rho"],
                              d=c["iter_R"] - c["iter_py"], spread=c["spread_pred"], use=c["use"]))
    return R


def design(rows, signed=False, step=False, kdummy=False):
    rho = np.array([np.log(r["rho"]) for r in rows])
    d = np.array([r["d"] for r in rows], float)
    ld = np.sign(d) * np.log1p(np.abs(d)) if signed else np.log1p(np.abs(d))
    cols = [np.ones(len(rows)), rho, ld]
    names = ["a", "b(log rho)", "c(log(1+|d|))" if not signed else "c(signed)"]
    if step:
        cols.append((d != 0).astype(float)); names.append("step(d!=0)")
    if kdummy:
        for k in ("linear", "polynomial"):
            cols.append(np.array([r["kernel"] == k for r in rows], float)); names.append(f"kernel={k}")
    return np.column_stack(cols), names


def task2():
    envs = load_envs()
    print("## Task 2: log(spread_pred) ~ a + b log(rho_y) + c log(1+|iter_R - iter_py|)\n")
    print(f"Environments (distinct inputs sha, r_out sha): {len(envs)}\n")
    for k, (n, _) in envs.items():
        print(f"- `{k[0]}`/`{k[1]}` <- {n}")
    for label, kernels in (("A (primary): RBF, converged on both sides", ("rbf",)),
                           ("B: all converged MAPE (the brief's 47), kernel dummies", ("rbf", "linear", "polynomial"))):
        rows_all = rows_of(envs, kernels)
        nz = [r for r in rows_all if r["spread"] and r["spread"] > 0]
        print(f"\n### Sample {label}\n")
        print(f"rows {len(rows_all)} ({len({r['id'] for r in rows_all})} cases x environments); spread == 0: {len(rows_all)-len(nz)} dropped; "
              f"d == 0: {sum(r['d']==0 for r in rows_all)} rows, d != 0: {sum(r['d']!=0 for r in rows_all)} rows "
              f"({len({r['id'] for r in rows_all if r['d']!=0})} distinct cases have d != 0 in at least one environment)")
        # descriptive two-mode table
        print("\n| rho_y | rows | d=0 | d!=0 | median spread (d=0) | median spread (d!=0) | max spread (d=0) |\n|---|---|---|---|---|---|---|")
        for rho in sorted({r["rho"] for r in rows_all}):
            S = [r for r in rows_all if r["rho"] == rho]
            z = [r["spread"] for r in S if r["d"] == 0]; nzd = [r["spread"] for r in S if r["d"] != 0]
            m = lambda v: f"{np.median(v):.2e}" if v else "-"
            print(f"| {rho:g} | {len(S)} | {len(z)} | {len(nzd)} | {m(z)} | {m(nzd)} | {max(z):.2e} |" if z else
                  f"| {rho:g} | {len(S)} | 0 | {len(nzd)} | - | {m(nzd)} | - |")
        for tag, sel, floor in (("zeros dropped", nz, None), ("zeros floored at 1e-16", rows_all, 1e-16)):
            if floor is None and tag != "zeros dropped":
                continue
            rows = sel
            y = np.log(np.array([max(r["spread"], floor) if floor else r["spread"] for r in rows]))
            cl = [r["id"] for r in rows]
            kd = label.startswith("B")
            print(f"\n**{tag}** (n = {len(rows)} rows, {len(set(cl))} clusters)\n")
            X, nm = design(rows, kdummy=kd)
            pt, lo, hi, ok = boot(X, y, cl)
            print(f"- M1: {fmt(pt, lo, hi, nm)}   (bootstrap ok {ok}/{B})")
            Xr, Xd = X[:, 1:2], X[:, 2:3]
            full, rr, rd = r2(X[:, 1:3], y), r2(Xr, y), r2(Xd, y)
            print(f"- M1 R^2(rho, d) = {full:.3f}; R^2 rho alone {rr:.3f}, d alone {rd:.3f}; LMG share of the explained variance: "
                  f"log(rho) {0.5*(rr+(full-rd))/full:.1%}, log(1+|d|) {0.5*(rd+(full-rr))/full:.1%}")
            X3, nm3 = design(rows, step=True, kdummy=kd)
            pt, lo, hi, ok = boot(X3, y, cl)
            print(f"- M3 (+ step d!=0): {fmt(pt, lo, hi, nm3)}")
            X4, nm4 = design(rows, signed=True, kdummy=kd)
            pt, lo, hi, ok = boot(X4, y, cl)
            print(f"- M4 (signed d): {fmt(pt, lo, hi, nm4)}")
            nzr = [r for r in rows if r["d"] != 0]
            if len(nzr) > 8:
                y2 = np.log(np.array([max(r["spread"], floor) if floor else r["spread"] for r in nzr]))
                cl2 = [r["id"] for r in nzr]
                X2, nm2 = design(nzr, kdummy=kd and len({r["kernel"] for r in nzr}) > 1)
                pt, lo, hi, ok = boot(X2, y2, cl2)
                f2, rr2, rd2 = r2(X2[:, 1:3], y2), r2(X2[:, 1:2], y2), r2(X2[:, 2:3], y2)
                print(f"- M2 (d != 0 only; n = {len(nzr)}, {len(set(cl2))} clusters): {fmt(pt, lo, hi, nm2)}; R^2 {f2:.3f}; "
                      f"LMG log(rho) {0.5*(rr2+(f2-rd2))/f2:.1%}, log(1+|d|) {0.5*(rd2+(f2-rr2))/f2:.1%}")
                # confound: how is rho spread among d != 0 rows
                from collections import Counter
                print(f"- rho among d != 0 rows: {dict(sorted(Counter(r['rho'] for r in nzr).items()))}")
                print(f"- corr(log rho, log(1+|d|)) among d != 0: {np.corrcoef(X2[:,1], X2[:,2])[0,1]:+.2f}")
    # the five single draws of the failing case, as a check of the hypothesis, plus where they sit in the pooled fit
    print("\n### The failing case across environments\n\n| environment | iter_R | iter_py | d | spread_pred | use |\n|---|---|---|---|---|---|")
    for key, (name, dd) in envs.items():
        c = next(x for x in dd["cases"] if x["id"] == "mape-none-rbf-rho4900-s1")
        print(f"| {key[0]}/{key[1]} ({name}) | {c['iter_R']} | {c['iter_py']} | {c['iter_R']-c['iter_py']} | {c['spread_pred']:.3e} | {c['use']:.4g} |")


# ---------------------------------------------------------------- Task 3
def task3():
    sw = json.load(open(ROOT / "python" / "results" / "task2_rho_sweep.json"))
    sw = [x for x in sw if x["rho"] >= 3]
    print("\n## Task 3: exponent of rho_y in the calibration data (rho >= 3: %d cells)\n" % len(sw))
    ratio = lambda x: x["spread_fit"] / (x["tol"] * x["rho"] ** 0.5)
    m = max(sw, key=ratio)
    print(f"max spread/(tol sqrt(rho)) over the {len(sw)} cells = {ratio(m):.4f} (rho {m['rho']:g}, tol {m['tol']:g}, seed {m['seed']}); "
          f"zeros: {sum(x['spread_fit']==0 for x in sw)}; changed trajectory: {sum(x['it_changed'] for x in sw)}/{len(sw)}\n")
    strata = {}
    def run(rows, label):
        rows = [x for x in rows if x["spread_fit"] > 0]
        y = np.log([x["spread_fit"] / x["tol"] for x in rows])
        X = np.column_stack([np.ones(len(rows)), np.log([x["rho"] for x in rows])])
        cl = [(x["rho"], x["seed"]) for x in rows]
        for c in cl:
            strata[c] = c[0]
        pt, lo, hi, ok = boot(X, y, cl, strata)
        inside = lo[1] <= 0.5 <= hi[1]
        print(f"- {label}: n = {len(rows)}; slope of log(spread/tol) on log(rho) = {pt[1]:+.3f} [{lo[1]:+.3f}, {hi[1]:+.3f}] -> 0.5 {'INSIDE' if inside else 'OUTSIDE'}")
        return pt[1]
    run(sw, "unconditional, all cells")
    run([x for x in sw if x["it_changed"]], "trajectory-changed cells only")
    for tol in (1e-2, 1e-3, 1e-4):
        run([x for x in sw if x["tol"] == tol and x["it_changed"]], f"changed only, tol = {tol:g}")
    # free tol exponent
    ch = [x for x in sw if x["it_changed"] and x["spread_fit"] > 0]
    y = np.log([x["spread_fit"] for x in ch])
    X = np.column_stack([np.ones(len(ch)), np.log([x["rho"] for x in ch]), np.log([x["tol"] for x in ch])])
    cl = [(x["rho"], x["seed"]) for x in ch]
    pt, lo, hi, ok = boot(X, y, cl, strata)
    print(f"- changed only, free tol exponent: {fmt(pt, lo, hi, ['a', 'rho', 'tol'])}")
    # per-rho maximum (the envelope bounds a maximum)
    rhos = sorted({x["rho"] for x in sw})
    def maxslope(rows):
        mx = [max(x["spread_fit"] / x["tol"] for x in rows if x["rho"] == r) for r in rhos]
        return np.polyfit(np.log(rhos), np.log(mx), 1)[0], mx
    s0, mx = maxslope(sw)
    bs = []
    byrho = {r: [x for x in sw if x["rho"] == r] for r in rhos}
    for _ in range(B):
        rows = []
        for r in rhos:
            seeds = sorted({x["seed"] for x in byrho[r]})
            pick = rng.choice(seeds, len(seeds))
            for s in pick:
                rows += [x for x in byrho[r] if x["seed"] == s]
        bs.append(maxslope(rows)[0])
    print(f"- slope of per-rho max of spread/tol over {len(rhos)} rho levels: {s0:+.3f} [{np.percentile(bs,2.5):+.3f}, {np.percentile(bs,97.5):+.3f}] (stratified seed bootstrap)")
    print("\n| rho_y | max spread/(tol sqrt rho) | median of that ratio, changed cells | n changed / n |\n|---|---|---|---|")
    for r in rhos:
        S = byrho[r]; C = [x for x in S if x["it_changed"]]
        print(f"| {r:g} | {max(map(ratio, S)):.2f} | {np.median(list(map(ratio, C))) if C else float('nan'):.2f} | {len(C)}/{len(S)} |")
    # where the gate's failing case sits relative to the envelope's form
    print("\nFailing case (rho_y 4900, tol 1e-3): spread/(tol sqrt rho) = spread_pred / 0.07 -> see Task 2 table (spread_pred column); "
          "envelope constant 10.2 => ratio 10.2.")




# ---------------------------------------------------------------- post-hoc (NOT in the pre-registered design; labelled as such in the output)
def posthoc():
    from collections import defaultdict
    envs = load_envs()
    rows = [r for r in rows_of(envs, ("rbf",)) if r["d"] != 0 and r["spread"] > 0]
    print("\n## Post-hoc (not pre-registered): is there a dose-response WITHIN a problem, and how unusual is the failing case?\n")
    # (1) case fixed effects: demean log spread and log(1+|d|) within case; cluster bootstrap over cases
    byc = defaultdict(list)
    for r in rows:
        byc[r["id"]].append(r)
    multi = {k: v for k, v in byc.items() if len(v) >= 2}
    xs, ys, cl = [], [], []
    for k, v in multi.items():
        x = np.log1p(np.abs([r["d"] for r in v])); y = np.log([r["spread"] for r in v])
        xs += list(x - x.mean()); ys += list(y - y.mean()); cl += [k] * len(v)
    xs, ys = np.array(xs), np.array(ys)
    X = np.column_stack([xs])
    ids = defaultdict(list)
    for i, c in enumerate(cl):
        ids[c].append(i)
    keys = list(ids)
    bs = []
    for _ in range(B):
        pick = [keys[j] for j in rng.integers(0, len(keys), len(keys))]
        idx = np.concatenate([ids[k] for k in pick])
        if np.var(xs[idx]) > 0:
            bs.append((xs[idx] @ ys[idx]) / (xs[idx] @ xs[idx]))
    c_fe = (xs @ ys) / (xs @ xs)
    print(f"- case fixed effects, d != 0 rows of cases seen diverged in >= 2 environments ({len(multi)} cases, {len(xs)} rows): "
          f"c_within = {c_fe:+.3f} [{np.percentile(bs,2.5):+.3f}, {np.percentile(bs,97.5):+.3f}] (cluster bootstrap over cases)")
    # (2) the failing case alone: Spearman between |d| and spread over the diverged environments
    from itertools import combinations
    f = sorted([r for r in byc["mape-none-rbf-rho4900-s1"]], key=lambda r: abs(r["d"]))
    a = np.array([abs(r["d"]) for r in f]); s = np.array([r["spread"] for r in f])
    ra, rs = a.argsort().argsort(), s.argsort().argsort()
    conc = sum(np.sign(a[i]-a[j]) == np.sign(s[i]-s[j]) for i, j in combinations(range(len(f)), 2))
    print(f"- failing case, {len(f)} diverged environments: |d| = {a.astype(int).tolist()}; spread = {[float('%.3g' % v) for v in s]}; "
          f"Spearman(|d|, spread) = {np.corrcoef(ra, rs)[0,1]:+.2f}; concordant pairs {conc}/{len(f)*(len(f)-1)//2}")
    # (3) use among diverged rbf rows at each rho, per case
    print("\n| rho_y | diverged rows | cases | median use | max use | rows with use > 1 |\n|---|---|---|---|---|---|")
    allr = [r for r in rows_of(envs, ("rbf",)) if r["d"] != 0 and r["use"] is not None]
    for rho in sorted({r["rho"] for r in allr}):
        S = [r for r in allr if r["rho"] == rho]; u = [r["use"] for r in S]
        print(f"| {rho:g} | {len(S)} | {len({r['id'] for r in S})} | {np.median(u):.3f} | {max(u):.3f} | {sum(x > 1 for x in u)} |")
    print("\nDiverged rho 4900 rows, by case (use per environment):")
    for k in sorted(k for k in byc if "4900" in k):
        print(f"  {k}: " + ", ".join(f"{r['use']:.3g}" for r in sorted(byc[k], key=lambda r: abs(r['d']))))
    # (4) d = 0 mode: exponent of the arithmetic-noise floor in rho
    z = [r for r in rows_of(envs, ("rbf",)) if r["d"] == 0 and r["spread"] > 0]
    X = np.column_stack([np.ones(len(z)), np.log([r["rho"] for r in z])]); y = np.log([r["spread"] for r in z])
    pt, lo, hi, ok = boot(X, y, [r["id"] for r in z])
    print(f"\n- d == 0 mode alone (n = {len(z)}): slope of log(spread) on log(rho) = {pt[1]:+.3f} [{lo[1]:+.3f}, {hi[1]:+.3f}]")
    print("\n### Magnitudes the exponent would have to cover (arithmetic on measured values, not a bound)\n")
    anch = 10.174
    for nm, sp in (("netlib draw", 0.3006), ("runner Haswell", 0.8419), ("runner Nehalem", 3.086)):
        ratio = sp / (1e-3 * 4900 ** 0.5)
        print(f"- {nm}: spread {sp:.3f} -> spread/(tol sqrt rho) = {ratio:.2f} = {ratio/anch:.2f} x the calibration maximum {anch}")
    print(f"- (4900/300)^(0.60-0.50) = {(4900/300)**0.10:.2f}, (4900/300)^(0.68-0.50) = {(4900/300)**0.18:.2f} (rho 300 is where the calibration maximum sits)")


if __name__ == "__main__":
    task2()
    task3()
    posthoc()
