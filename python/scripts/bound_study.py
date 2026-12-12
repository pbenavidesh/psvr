#!/usr/bin/env python
"""Deterministic-bound study: binding vs the R build, over the Phase-1 grid plus
stress cells (small sigma, unstandardised features, coef0 of both signs).

For every entry the observed difference |py - R| is divided by the derived bound
B_ij (tests/bounds.py); the per-cell figure is  max_ij |py - R| / B_ij  ("use").
use <= 1 everywhere  <=>  the bound holds on that cell; slack = 1 / use.
Nothing here depends on N: the bound is per entry, the max over entries only
reports how close the worst one came.

    R_LIBS=<lib with psvr HEAD> python scripts/bound_study.py [--quick] [--cache DIR]

Writes results/bound_study.json and results/bound_study.md. N x N matrices are
generated, compared and dropped (they are kept only under --cache, which the
mutation study reuses).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tests"))
import bounds as B  # noqa: E402
import psvr  # noqa: E402

KERNELS = ["rbf", "linear", "poly2", "poly3", "poly4"]
U = B.U


# ------------------------------------------------------------------ cells --
def grid(quick: bool):
    Ns = [50, 300] if quick else [50, 100, 300, 1000]
    Ps = [1, 7, 28] if quick else [1, 2, 4, 7, 14, 28, 56, 112, 224]
    cells = []
    for dist, (lo, hi) in {"unif(-2,2)": (-2.0, 2.0), "unif(0,2)": (0.0, 2.0)}.items():
        for N in Ns:
            for p in Ps:
                cells.append(dict(tag="grid", dist=dist, lo=lo, hi=hi, N=N, p=p,
                                  sigma=float(np.sqrt(p)), coef0=1.0))
    # stress cells: the settings the Phase-1 constants did not cover
    for p in ([7] if quick else [7, 56]):
        # small sigma: |z| ~ 200 on average, reaching ~1000 (underflow to 0 and subnormals)
        cells.append(dict(tag="small_sigma", dist="unif(-2,2)", lo=-2.0, hi=2.0, N=300, p=p,
                          sigma=float(np.sqrt(p)) / 12.0, coef0=1.0))
        # unstandardised features (x 50) with a sigma that does not follow the scale
        cells.append(dict(tag="unstd_x50", dist="unif(-100,100)", lo=-100.0, hi=100.0, N=300, p=p,
                          sigma=5.0 * float(np.sqrt(p)), coef0=1.0))
        for c in (0.0, -1.0, 10.0):
            cells.append(dict(tag=f"coef0={c:g}", dist="unif(-2,2)", lo=-2.0, hi=2.0, N=300, p=p,
                              sigma=float(np.sqrt(p)), coef0=c))
        cells.append(dict(tag="poly_x30", dist="unif(-30,30)", lo=-30.0, hi=30.0, N=300, p=p,
                          sigma=30.0 * float(np.sqrt(p)), coef0=1.0))
    return cells


def cell_key(c):
    return f"{c['tag']}_{c['dist']}_N{c['N']}_p{c['p']}_s{c['sigma']:.6g}_c{c['coef0']:g}".replace("(", "").replace(")", "").replace(",", "_")


def ensure_ref(cell, nrep, workdir: Path):
    """Write X_r.bin and run the R reference; return list of X (F-ordered)."""
    workdir.mkdir(parents=True, exist_ok=True)
    N, p = cell["N"], cell["p"]
    Xs = []
    for r in range(nrep):
        rng = np.random.default_rng([20261212, N, p, r, zlib.crc32(cell_key(cell).encode())])
        X = np.asfortranarray(rng.uniform(cell["lo"], cell["hi"], (N, p)))
        f = workdir / f"X_{r}.bin"
        if not f.exists():
            f.write_bytes(X.tobytes(order="F"))
        Xs.append(X)
    if not (workdir / f"Kn_{nrep - 1}_poly4.bin").exists():
        subprocess.run(["Rscript", str(HERE / "bound_reference.R"), str(workdir), str(N), str(p),
                        str(nrep), repr(cell["sigma"]), repr(cell["coef0"])], check=True)
    return Xs


def load(workdir: Path, name, r, N, prefix="K"):
    return np.fromfile(workdir / f"{prefix}_{r}_{name}.bin", "<f8").reshape((N, N), order="F")


# -------------------------------------------------------------- evaluation --
def subject(name, X1, X2, cell):
    if name == "rbf":
        return psvr.kernel_rbf(X1, X2, cell["sigma"])
    if name == "linear":
        return psvr.kernel_linear(X1, X2)
    return psvr.kernel_poly(X1, X2, float(cell["coef0"]), int(name[-1]))


def kernel_bounds(name, X, cell, Kref, Knref):
    """(B_K, B_K*) for one kernel on the self blocks."""
    p = X.shape[1]
    if name == "rbf":
        s = B.sqdist(X, X, -1.0)
        sn = B.sqdist(X, X, +1.0)
        return (B.bound_rbf(Kref, s, p, cell["sigma"]), B.bound_rbf(Knref, sn, p, cell["sigma"]),
                dict(z=-s / (2 * cell["sigma"] ** 2), zn=-sn / (2 * cell["sigma"] ** 2)))
    S = B.abs_gram(X, X)   # |(-x)_k| = |x_k|: the same S bounds K and K*
    if name == "linear":
        b = B.bound_linear(S, p)
        return b, b, {}
    b = B.bound_poly(S, p, cell["coef0"], int(name[-1]))
    return b, b, {}


def use(diff, bound):
    """max over entries of diff/bound, and where."""
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(diff == 0, 0.0, diff / bound)
    idx = np.unravel_index(np.argmax(r), r.shape)
    return float(r[idx]), idx


def ulp(a, b):
    def o(x):
        i = np.asarray(x, dtype=np.float64).view(np.int64)
        return np.where(i < 0, np.int64(-(2 ** 63)) - i, i)
    return np.abs(o(a) - o(b))


def evaluate_cell(cell, nrep, workdir):
    Xs = ensure_ref(cell, nrep, workdir)
    N, p = cell["N"], cell["p"]
    rows = []
    for r, X in enumerate(Xs):
        Xneg = np.asfortranarray(-X)
        for name in KERNELS:
            KR, KnR = load(workdir, name, r, N, "K"), load(workdir, name, r, N, "Kn")
            Kp, Knp = subject(name, X, X, cell), subject(name, X, Xneg, cell)
            BK, BKn, extra = kernel_bounds(name, X, cell, KR, KnR)
            u_k, ik = use(np.abs(Kp - KR), BK)
            u_n, inn = use(np.abs(Knp - KnR), BKn)
            base = dict(cell_tag=cell["tag"], dist=cell["dist"], N=N, p=p, sigma=cell["sigma"],
                        coef0=cell["coef0"], rep=r, kernel=name, n_entries=N * N)
            with np.errstate(divide="ignore", invalid="ignore"):
                rel = np.where(KR != 0, np.abs(Kp - KR) / np.abs(KR), np.where(Kp == KR, 0.0, np.inf))
            row = dict(base, which="K", use=u_k, max_rel=float(rel.max()),
                       max_rel_over_sqrtp_u=float(rel.max() / (np.sqrt(p) * U)),
                       max_ulp=int(ulp(Kp, KR).max()),
                       bit_equal=float(np.mean(Kp.view(np.int64) == KR.view(np.int64))))
            if name == "rbf":
                zabs = -extra["z"]
                row.update(z_max=float(zabs.max()), z_at_worst=float(zabs[ik]))
            rows.append(row)
            rows.append(dict(base, which="Kn", use=u_n,
                             max_ulp=int(ulp(Knp, KnR).max())))
            # symmetric assembly, R's operation order: 0.5 * (K + a * K*)
            for a in (1, -1):
                Os_p = 0.5 * (Kp + a * Knp)
                Os_formula_on_R = 0.5 * (KR + a * KnR)
                bs, kappa = B.bound_sym(BK, BKn, KR, KnR)
                if r == 0:
                    Os_R = np.fromfile(workdir / f"Os_0_{name}_{a}.bin", "<f8").reshape((N, N), order="F")
                    formula_bitwise = bool(np.array_equal(Os_R.view(np.int64), Os_formula_on_R.view(np.int64)))
                else:
                    Os_R, formula_bitwise = Os_formula_on_R, None
                d = np.abs(Os_p - Os_R)
                u_s, isx = use(d, bs)
                with np.errstate(divide="ignore", invalid="ignore"):
                    cond = np.where(kappa > 0, np.abs(Os_R) / kappa, 1.0)
                    d_over_kappa = np.where(kappa > 0, d / kappa, 0.0)
                iw = np.unravel_index(np.argmax(d_over_kappa), d.shape)
                ju = ulp(Os_p, Os_R)
                ju_i = np.unravel_index(np.argmax(ju), ju.shape)
                rows.append(dict(base, which=f"Os{a:+d}", use=u_s,
                                 max_ulp=int(ju.max()),
                                 ulp_at_worst_ulp_entry_cond=float(cond[ju_i]),
                                 max_abs_over_kappa=float(d_over_kappa.max()),
                                 cond_at_worst_abs_entry=float(cond[iw]),
                                 min_cond=float(cond.min()),
                                 formula_bitwise_equals_R=formula_bitwise))
    return rows


def run(quick, cache: Path, tmp: Path):
    rows = []
    cells = grid(quick)
    nrep = 2 if quick else 3
    for ci, cell in enumerate(cells):
        wd = (cache if cache else tmp) / cell_key(cell)
        rows += evaluate_cell(cell, nrep, wd)
        if not cache:
            for f in wd.glob("*.bin"):
                f.unlink()
        print(f"[{ci + 1}/{len(cells)}] {cell_key(cell)}  max use so far "
              f"{max(r['use'] for r in rows):.3g}", file=sys.stderr, flush=True)
    return rows


# ------------------------------------------------------------------ report --
def report(rows):
    md = ["# Deterministic bound study (binding vs R build)\n",
          "`use` = max over entries of |py - R| / B_ij (B from `tests/bounds.py`). "
          "use <= 1 means the bound held on every entry of that cell; slack = 1/use. "
          f"Entries examined: {sum(r['n_entries'] for r in rows):,} (matrix entries, "
          f"summed over cells x replicates x blocks counted once per row).\n"]
    viol = [r for r in rows if r["use"] > 1.0]
    md.append(f"**Violations: {len(viol)} of {len(rows)} (cell, replicate, kernel, block) rows.**\n")
    md.append("## Worst `use` per kernel and block (over every cell and replicate)\n")
    md.append("| kernel | block | max use | min slack | where (cell, N, p) |")
    md.append("|---|---|---|---|---|")
    for name in KERNELS:
        for which in ("K", "Kn", "Os+1", "Os-1"):
            rr = [r for r in rows if r["kernel"] == name and r["which"] == which]
            w = max(rr, key=lambda r: r["use"])
            md.append(f"| {name} | {which} | {w['use']:.3g} | {1 / w['use'] if w['use'] else float('inf'):.3g} | "
                      f"{w['cell_tag']} {w['dist']}, N={w['N']}, p={w['p']} |")
    md.append("\n## Grid cells only (the Phase-1 grid): max use by p\n")
    Ps = sorted({r["p"] for r in rows if r["cell_tag"] == "grid"})
    md.append("| kernel | " + " | ".join(f"p={p}" for p in Ps) + " |")
    md.append("|---|" + "---|" * len(Ps))
    for name in KERNELS:
        cells = []
        for p in Ps:
            v = [r["use"] for r in rows if r["cell_tag"] == "grid" and r["kernel"] == name
                 and r["which"] == "K" and r["p"] == p]
            cells.append(f"{max(v):.3g}")
        md.append(f"| {name} | " + " | ".join(cells) + " |")
    md.append("\n## rbf: the Phase-1 constant (max rel / (sqrt(p) u), claimed <= 6.5) per cell\n")
    md.append("| cell | N | p | sigma | max |z| | max rel / (sqrt(p) u) | use |")
    md.append("|---|---|---|---|---|---|---|")
    seen = {}
    for r in rows:
        if r["kernel"] == "rbf" and r["which"] == "K":
            k = (r["cell_tag"], r["dist"], r["N"], r["p"], r["sigma"])
            if k not in seen or r["max_rel_over_sqrtp_u"] > seen[k]["max_rel_over_sqrtp_u"]:
                seen[k] = r
    for k, r in sorted(seen.items(), key=lambda kv: -kv[1]["max_rel_over_sqrtp_u"])[:14]:
        md.append(f"| {r['cell_tag']} {r['dist']} | {r['N']} | {r['p']} | {r['sigma']:.3g} | "
                  f"{r.get('z_max', float('nan')):.3g} | {r['max_rel_over_sqrtp_u']:.3g} | {r['use']:.3g} |")
    md.append("\n## Symmetric path: where the worst entries sit (max over every cell and replicate)\n")
    md.append("`cond` = |Omega_s| / kappa with kappa = (|K| + |K*|)/2: 1 means no cancellation, "
              "-> 0 means K and a K* nearly cancel. `|d|/kappa` is the ABSOLUTE error on the "
              "condition scale of the sum; plain relative error is |d|/|Omega_s| = (|d|/kappa)/cond.\n")
    md.append("| kernel | a | max use | max abs(d)/kappa | cond at that entry | max ulp | cond at the max-ulp entry | smallest cond anywhere |")
    md.append("|---|---|---|---|---|---|---|---|")
    for name in KERNELS:
        for a in (1, -1):
            rr = [r for r in rows if r["kernel"] == name and r["which"] == f"Os{a:+d}"]
            wk = max(rr, key=lambda r: r["max_abs_over_kappa"])
            wu = max(rr, key=lambda r: r["max_ulp"])
            md.append(f"| {name} | {a:+d} | {max(r['use'] for r in rr):.3g} | {wk['max_abs_over_kappa']:.3g} | "
                      f"{wk['cond_at_worst_abs_entry']:.3g} | {wu['max_ulp']:,} | {wu['ulp_at_worst_ulp_entry_cond']:.3g} | "
                      f"{min(r['min_cond'] for r in rr):.3g} |")
    fb = [r["formula_bitwise_equals_R"] for r in rows if r.get("formula_bitwise_equals_R") is not None]
    md.append(f"\nR's `sym_kernel_matrix()` equals `0.5 * (K + a * K*)` evaluated in numpy on R's own K, bit for bit: "
              f"{sum(fb)}/{len(fb)} (cell, kernel, a) cases.\n")
    return "\n".join(md)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--from-json", action="store_true", help="re-render the report from results/bound_study.json (no R)")
    ap.add_argument("--cache", type=Path, default=None, help="keep R references here (mutation study reuses them)")
    ap.add_argument("--tmp", type=Path, default=Path(os.environ.get("TMPDIR", "/tmp")) / "psvr_bound_tmp")
    a = ap.parse_args()
    out = HERE.parent / "results"
    out.mkdir(exist_ok=True)
    tag = "_quick" if a.quick else ""
    rows = json.loads((out / f"bound_study{tag}.json").read_text()) if a.from_json else run(a.quick, a.cache, a.tmp)
    if not a.from_json:
        (out / f"bound_study{tag}.json").write_text(json.dumps(rows, indent=1))
    (out / f"bound_study{tag}.md").write_text(report(rows))
    print(report(rows))
