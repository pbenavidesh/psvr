#!/usr/bin/env python
"""Kernel-drift scaling study: standalone (double accumulator) vs R build
(long double accumulator), over a grid of N and p.

Needs R with the psvr build to compare against (R_LIBS must point at it); the
study is a one-off measurement, not a test, so R is allowed here. Writes
results/scaling_study.json and results/scaling_study.md. N x N matrices are
generated, compared and deleted; they are not kept.

    R_LIBS=/path/to/lib python scripts/scaling_study.py [--quick]

Metrics (per kernel, over all N^2 entries of a replicate, then aggregated):
  rel        |dK| / |K_R|                         (plain; blows up near K = 0)
  norm       |dK| / (sum_k |x_ik x_jk| + |c|)^d   for linear/poly: the error
             relative to the summation's CONDITION SCALE, i.e. with the
             cancellation factored out. This is what an accumulator error
             should look like if the accumulator is the source.
  acc_u      linear only: |d dot| / sum_k |x_ik x_jk| in units of u = 2^-53
             (the backward error of the inner product itself).
Reported as median and p99 over entries (stable under N) AND max (which grows
with N through extreme values alone, and, for rel, through cancellation).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

import psvr

U = 2.0 ** -53
HERE = Path(__file__).resolve().parent
KERNELS = ["rbf", "linear", "poly2", "poly3", "poly4"]
DISTS = {"unif(-2,2)": (-2.0, 2.0), "unif(0,2)": (0.0, 2.0)}


def subject(name, X, sigma):
    if name == "rbf":
        return psvr.kernel_rbf(X, X, sigma)
    if name == "linear":
        return psvr.kernel_linear(X, X)
    return psvr.kernel_poly(X, X, 1.0, int(name[-1]))


def stats(got, ref, X, name):
    d = np.abs(got - ref)
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(ref != 0, d / np.abs(ref), np.where(d == 0, 0.0, np.inf))
    out = {"rel_med": float(np.median(rel)), "rel_mean": float(np.mean(rel[np.isfinite(rel)])),
           "rel_p99": float(np.quantile(rel, 0.99)),
           "rel_max": float(rel.max()),
           "bit_equal": float(np.mean(got.view(np.int64) == ref.view(np.int64)))}
    if name != "rbf":
        deg = 1 if name == "linear" else int(name[-1])
        c = 0.0 if name == "linear" else 1.0
        S = np.abs(X) @ np.abs(X).T
        norm = d / (S + c) ** deg
        out.update(norm_med=float(np.median(norm)), norm_mean=float(norm.mean()), norm_p99=float(np.quantile(norm, 0.99)),
                   norm_max=float(norm.max()))
        if name == "linear":
            acc = d / S / U
            out.update(acc_u_med=float(np.median(acc)), acc_u_mean=float(acc.mean()), acc_u_p99=float(np.quantile(acc, 0.99)),
                       acc_u_max=float(acc.max()))
    return out


def agg(reps):
    """median of per-rep medians/p99; max of per-rep maxima."""
    out = {}
    for k in reps[0]:
        v = [r[k] for r in reps]
        out[k] = float(max(v)) if k.endswith("_max") else float(np.median(v))
    return out


def run(quick: bool):
    Ns = [50, 300] if quick else [50, 100, 300, 1000]
    Ps = [1, 7, 28] if quick else [1, 2, 4, 7, 14, 28, 56, 112, 224]
    nrep = 2 if quick else 3
    res = []
    for dist, (lo, hi) in DISTS.items():
        for N in Ns:
            for p in Ps:
                sigma = float(np.sqrt(p))
                with tempfile.TemporaryDirectory() as td:
                    Xs = []
                    for r in range(nrep):
                        rng = np.random.default_rng([20261212, N, p, r, len(dist)])
                        X = np.asfortranarray(rng.uniform(lo, hi, (N, p)))
                        Path(td, f"X_{r}.bin").write_bytes(X.tobytes(order="F"))
                        Xs.append(X)
                    subprocess.run(["Rscript", str(HERE / "scaling_reference.R"), td,
                                    str(N), str(p), str(nrep), repr(sigma)], check=True)
                    for name in KERNELS:
                        per = []
                        for r in range(nrep):
                            ref = np.fromfile(Path(td) / f"K_{r}_{name}.bin", "<f8").reshape((N, N), order="F")
                            per.append(stats(subject(name, Xs[r], sigma), ref, Xs[r], name))
                        res.append(dict(dist=dist, N=N, p=p, kernel=name, reps=nrep, **agg(per)))
                print(f"done {dist} N={N}", file=sys.stderr, flush=True)
    return res


def slope(x, y):
    x, y = np.log(np.asarray(x, float)), np.log(np.asarray(y, float))
    ok = np.isfinite(y)
    return float(np.polyfit(x[ok], y[ok], 1)[0]) if ok.sum() >= 3 else float("nan")


def tables(res):
    md = []
    for dist in DISTS:
        rows = [r for r in res if r["dist"] == dist]
        Ns = sorted({r["N"] for r in rows}); Ps = sorted({r["p"] for r in rows})
        def cell(kernel, key, N, p):
            for r in rows:
                if (r["kernel"], r["N"], r["p"]) == (kernel, N, p):
                    return r.get(key, float("nan"))
        md.append(f"\n## inputs {dist}\n")
        for kernel, key, label in [
                ("linear", "acc_u_mean", "linear: MEAN |d dot| / sum|x x'|, units of u=2^-53"),
                ("linear", "acc_u_p99", "linear: p99 of the same"),
                ("linear", "acc_u_max", "linear: MAX of the same"),
                ("poly2", "norm_mean", "poly2: mean |dK| / (S+1)^2"),
                ("poly4", "norm_mean", "poly4: mean |dK| / (S+1)^4"),
                ("poly2", "rel_p99", "poly2: p99 relative error"),
                ("poly2", "rel_max", "poly2: MAX relative error (cancellation-dominated)"),
                ("poly3", "rel_max", "poly3: MAX relative error"),
                ("poly4", "rel_max", "poly4: MAX relative error"),
                ("rbf", "rel_mean", "rbf: mean relative error"),
                ("rbf", "rel_max", "rbf: MAX relative error"),
                ("poly2", "bit_equal", "poly2: fraction of entries bit-equal to R"),
                ("poly4", "bit_equal", "poly4: fraction of entries bit-equal to R")]:
            md.append(f"\n**{label}** (rows N, cols p)\n")
            md.append("| N \\ p | " + " | ".join(map(str, Ps)) + " |")
            md.append("|---|" + "---|" * len(Ps))
            for N in Ns:
                md.append(f"| {N} | " + " | ".join(f"{cell(kernel, key, N, p):.3g}" for p in Ps) + " |")
        # slopes
        md.append("\n**log-log slopes**\n")
        md.append("| quantity | slope vs p (p >= 4, at N=300) | slope vs N (at p=7) |")
        md.append("|---|---|---|")
        for kernel, key in [("linear", "acc_u_mean"), ("linear", "acc_u_p99"),
                            ("linear", "acc_u_max"), ("linear", "rel_p99"), ("linear", "rel_max"),
                            ("poly2", "norm_mean"), ("poly3", "norm_mean"), ("poly4", "norm_mean"),
                            ("poly2", "rel_p99"), ("poly2", "rel_max"), ("poly3", "rel_max"),
                            ("poly4", "rel_max"), ("rbf", "rel_mean"), ("rbf", "rel_max")]:
            n_ref = 300 if 300 in Ns else Ns[-1]
            # p = 1, 2 have 0-1 accumulator roundings (nothing to accumulate):
            # exclude them from the p-fit.
            Pfit = [q for q in Ps if q >= 4]
            sp = slope(Pfit, [cell(kernel, key, n_ref, q) for q in Pfit])
            p_ref = 7 if 7 in Ps else Ps[len(Ps) // 2]
            sn = slope(Ns, [cell(kernel, key, N, p_ref) for N in Ns])
            md.append(f"| {kernel} {key} | {sp:.2f} | {sn:.2f} |")
    return "\n".join(md)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--from-json", action="store_true",
                    help="re-render tables from results/scaling_study.json without running R")
    args = ap.parse_args()
    out = HERE.parent / "results"
    res = (json.loads((out / "scaling_study.json").read_text())
           if args.from_json else run(args.quick))
    out.mkdir(exist_ok=True)
    tag = "_quick" if args.quick else ""
    (out / f"scaling_study{tag}.json").write_text(json.dumps(res, indent=1))
    (out / f"scaling_study{tag}.md").write_text(tables(res))
    print(tables(res))
