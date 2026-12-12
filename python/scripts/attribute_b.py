#!/usr/bin/env python
"""Attribute the (<= 4 ulp) difference in b between the R build and the binding.

alpha/alpha_star are bit-equal, so b = mean of tau over free support vectors
(core_smo_solve.cpp, bias recovery) is recomputed here from the converged
duals alone, with the accumulator width of the two builds. tau = y(1 -/+ eps/100)
- Omega beta; the matvec is the column-order loop (reference-BLAS order).
Only the long-double sum (accum_t) differs between the two recomputations.
Cases that end with no free SV use the sandwich path (no sum) and are skipped.

    python scripts/attribute_b.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))
from conftest import Fixtures, ulp_distance  # noqa: E402
from test_fixture_solver import CASES, run_case  # noqa: E402


def matvec_colorder(Om, v):
    y = np.zeros(Om.shape[0])
    for j in range(Om.shape[1]):
        y += v[j] * Om[:, j]          # y[i] += t * col[i], j ascending
    return y


def b_from(Om, y, alpha, astar, C, eps, ld):
    N = y.size
    scale = eps / 100.0
    Ck = 100.0 * C / y
    t = matvec_colorder(Om, alpha - astar)
    ta, ts = y * (1 - scale) - t, y * (1 + scale) - t
    free_a = (alpha > 1e-10) & (alpha < Ck - 1e-10)
    free_s = (astar > 1e-10) & (astar < Ck - 1e-10)
    vals = []                         # core order: per k, alpha then alpha_star
    for k in range(N):
        if free_a[k]: vals.append(ta[k])
        if free_s[k]: vals.append(ts[k])
    if not vals:
        return None
    dt = np.longdouble if ld else np.float64
    s = dt(0)
    for v in vals:
        s = s + dt(v)
    return float(s / dt(len(vals)))


def main():
    fx = Fixtures()
    print(f"{'case':14s} {'R b':>22s} {'py b':>22s}  ulp(py,R) | recompute: dbl==py  ld==R   (free SVs)")
    for cn in CASES:
        Om, y, kw, r = run_case(fx, cn)
        if kw.get("alpha_init") is not None and False:
            continue
        bR = fx.arr(f"solver/{cn}/b")[0]
        bd = b_from(Om, y, r["alpha"], r["alpha_star"], kw["C"], kw["eps"], ld=False)
        bl = b_from(Om, y, r["alpha"], r["alpha_star"], kw["C"], kw["eps"], ld=True)
        if bd is None:
            print(f"{cn:14s} sandwich path (no free SV): no sum to attribute"); continue
        u = int(ulp_distance(np.array([r['b']]), np.array([bR]))[0])
        print(f"{cn:14s} {bR:22.17g} {r['b']:22.17g}  {u:4d}      | {bd == r['b']!s:>9s}  {bl == bR!s:>5s}")


if __name__ == "__main__":
    main()
