#!/usr/bin/env python
"""Mutation check for the deterministic kernel bound (tests/bounds.py).

The bound has two jobs, and a gate is only useful if it does both:

  MUST PASS  (rounding-level variations that a correct implementation may legitimately
              have: they differ from the shipped kernel only in the order or width of
              the additions, which is exactly what the bound is a bound on)
  MUST FAIL  (defects: a narrower accumulator, a missing term, a wrong constant, ...)

Mutants are compiled from a self-contained shim (the core's kernel loops with one
change each), run on the same inputs as the R reference, and scored with the same
use = max_ij |mutant - R| / B_ij as scripts/bound_study.py. Mode 0 of the shim is
checked to equal the shipped binding bit for bit, so the harness is the real kernel
plus one edit, not a look-alike.

Then the DETECTION FLOOR: a relative perturbation theta applied to the accumulated
sum (the smallest defect class the gate can be asked to see), swept over theta; the
smallest theta with use > 1 is reported next to eps_dot(p).

    R_LIBS=<lib with psvr HEAD> python scripts/bound_mutation.py
"""
from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE.parent.parent / "src"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "tests"))
import bound_study as bs  # noqa: E402
import bounds as B  # noqa: E402
import psvr  # noqa: E402

SHIM = r'''
#include <cmath>
#include <vector>
extern "C" {
// mode: 0 shipped | 1 reversed | 2 pairwise | 3 fma | 4 long double | 5 4-way unrolled partial sums
//       10 float accumulator | 11 drop last term | 14 (1+theta) on the sum
static double pairwise(const std::vector<double>& t, long lo, long hi) {
  if (hi - lo <= 2) { double s = 0.0; for (long k = lo; k < hi; ++k) s += t[k]; return s; }
  long mid = lo + (hi - lo) / 2;
  return pairwise(t, lo, mid) + pairwise(t, mid, hi);
}
// term = x1*x2 (sq = 0) or (x1-x2)^2 (sq = 1)
static double accumulate(const double* X1, const double* X2, long N1, long N2, long p, long i, long j,
                         int mode, int sq, double theta) {
  auto term = [&](long k) { double a = X1[k*N1+i], b = X2[k*N2+j]; if (sq) { double d = a - b; return d*d; } return a*b; };
  long pe = (mode == 11) ? (p > 0 ? p - 1 : 0) : p;
  double s = 0.0;
  switch (mode) {
    case 1: for (long k = pe - 1; k >= 0; --k) s += term(k); break;
    case 2: { std::vector<double> t(pe); for (long k = 0; k < pe; ++k) t[k] = term(k); s = pairwise(t, 0, pe); break; }
    case 3: for (long k = 0; k < pe; ++k) {
              double a = X1[k*N1+i], b = X2[k*N2+j];
              if (sq) { double d = a - b; s = std::fma(d, d, s); } else s = std::fma(a, b, s); }
            break;
    case 4: { long double l = 0.0L; for (long k = 0; k < pe; ++k) l += (long double)term(k); s = (double)l; break; }
    case 5: { double q[4] = {0,0,0,0}; for (long k = 0; k < pe; ++k) q[k & 3] += term(k); s = (q[0]+q[1])+(q[2]+q[3]); break; }
    case 10: { float f = 0.0f; for (long k = 0; k < pe; ++k) f += (float)term(k); s = (double)f; break; }
    default: for (long k = 0; k < pe; ++k) s += term(k); break;
  }
  if (mode == 14) s *= (1.0 + theta);
  return s;
}
void m_rbf(const double* X1, const double* X2, long N1, long N2, long p, double sigma, int mode, int bad_sigma,
           double theta, double* out) {
  double sigma2 = bad_sigma ? sigma * sigma : 2.0 * sigma * sigma;
  for (long i = 0; i < N1; ++i) for (long j = 0; j < N2; ++j)
    out[j*N1+i] = std::exp(-accumulate(X1, X2, N1, N2, p, i, j, mode, 1, theta) / sigma2);
}
void m_lin(const double* X1, const double* X2, long N1, long N2, long p, int mode, double theta, double* out) {
  for (long i = 0; i < N1; ++i) for (long j = 0; j < N2; ++j)
    out[j*N1+i] = accumulate(X1, X2, N1, N2, p, i, j, mode, 0, theta);
}
void m_poly(const double* X1, const double* X2, long N1, long N2, long p, double c, int degree, int mode,
            int flip_c, double theta, double* out) {
  if (flip_c) c = -c;
  for (long i = 0; i < N1; ++i) for (long j = 0; j < N2; ++j) {
    double base = accumulate(X1, X2, N1, N2, p, i, j, mode, 0, theta) + c, v;
    if (degree == 1) v = base; else if (degree == 2) v = base * base; else v = std::pow(base, (double)degree);
    out[j*N1+i] = v; }
}
}
'''

PASS_MODES = {1: "reversed summation order", 2: "pairwise summation", 5: "4-way unrolled partial sums",
              4: "long double accumulator (= the R flavour)", 3: "fused multiply-add accumulate (outside assumption A3)"}
FAIL_MODES = {10: "float32 accumulator", 11: "last term of the sum dropped"}


class Shim:
    def __init__(self, td: Path):
        (td / "shim.cpp").write_text(SHIM)
        so = td / "shim.so"
        subprocess.run(["g++", "-O2", "-shared", "-fPIC", "-ffp-contract=off", "-std=c++17",
                        str(td / "shim.cpp"), "-o", str(so)], check=True)
        self.lib = ctypes.CDLL(str(so))
        self.dp = ctypes.POINTER(ctypes.c_double)

    def _p(self, a):
        return a.ctypes.data_as(self.dp)

    def kernel(self, name, X1, X2, cell, mode=0, theta=0.0, bad_sigma=0, flip_c=0):
        N1, N2, p = X1.shape[0], X2.shape[0], X1.shape[1]
        out = np.zeros((N1, N2), order="F")
        if name == "rbf":
            self.lib.m_rbf(self._p(X1), self._p(X2), N1, N2, p, ctypes.c_double(cell["sigma"]), mode, bad_sigma,
                           ctypes.c_double(theta), self._p(out))
        elif name == "linear":
            self.lib.m_lin(self._p(X1), self._p(X2), N1, N2, p, mode, ctypes.c_double(theta), self._p(out))
        else:
            self.lib.m_poly(self._p(X1), self._p(X2), N1, N2, p, ctypes.c_double(cell["coef0"]), int(name[-1]),
                            mode, flip_c, ctypes.c_double(theta), self._p(out))
        return out


def cells():
    out = []
    for dist, (lo, hi) in {"unif(-2,2)": (-2.0, 2.0), "unif(0,2)": (0.0, 2.0)}.items():
        for p in (7, 56, 224):
            out.append(dict(tag="grid", dist=dist, lo=lo, hi=hi, N=100, p=p, sigma=float(np.sqrt(p)), coef0=1.0))
    out.append(dict(tag="small_sigma", dist="unif(-2,2)", lo=-2.0, hi=2.0, N=100, p=7,
                    sigma=float(np.sqrt(7)) / 12.0, coef0=1.0))
    return out


def score(name, K, X, cell, KR, KnR):
    BK, _, _ = bs.kernel_bounds(name, X, cell, KR, KnR)
    diff = np.abs(K - KR)
    u, _ = bs.use(diff, BK)
    viol = float(np.mean(diff > BK))
    return u, viol


def main():
    root = Path(os.environ.get("TMPDIR", "/tmp")) / "psvr_mut"
    res = {"pass": {}, "fail": {}, "floor": {}}
    with tempfile.TemporaryDirectory() as td:
        sh = Shim(Path(td))
        data = []
        for c in cells():
            wd = root / bs.cell_key(c)
            X = bs.ensure_ref(c, 1, wd)[0]
            data.append((c, X, {n: bs.load(wd, n, 0, c["N"], "K") for n in bs.KERNELS},
                         {n: bs.load(wd, n, 0, c["N"], "Kn") for n in bs.KERNELS}))
        # harness check: mode 0 == shipped binding, bit for bit
        for c, X, KR, KnR in data:
            for n in bs.KERNELS:
                assert np.array_equal(sh.kernel(n, X, X, c).view(np.int64),
                                      bs.subject(n, X, X, c).view(np.int64)), (n, c["p"])
        print(f"harness check OK: shim mode 0 == binding bit-for-bit on {len(data)} cells x 5 kernels\n")

        def run(label, fn, kernels, store):
            for n in kernels:
                worst, frac = 0.0, 0.0
                for c, X, KR, KnR in data:
                    K = fn(n, X, c)
                    u, v = score(n, K, X, c, KR[n], KnR[n])
                    worst, frac = max(worst, u), max(frac, v)
                store[f"{label} / {n}"] = dict(max_use=worst, max_violating_fraction=frac, detected=worst > 1.0)

        for mode, label in PASS_MODES.items():
            run(label, lambda n, X, c, m=mode: sh.kernel(n, X, X, c, mode=m), bs.KERNELS, res["pass"])
        for mode, label in FAIL_MODES.items():
            run(label, lambda n, X, c, m=mode: sh.kernel(n, X, X, c, mode=m), bs.KERNELS, res["fail"])
        run("sigma^2 instead of 2 sigma^2 (rbf)", lambda n, X, c: sh.kernel(n, X, X, c, bad_sigma=1), ["rbf"], res["fail"])
        run("sign of coef0 flipped (poly, c = 1)", lambda n, X, c: sh.kernel(n, X, X, c, flip_c=1),
            ["poly2", "poly3", "poly4"], res["fail"])
        # float32 INPUTS (a different class of defect: lossy cast before the kernel)
        run("inputs cast through float32", lambda n, X, c: bs.subject(
            n, np.asfortranarray(X.astype(np.float32).astype(np.float64)), np.asfortranarray(X.astype(np.float32).astype(np.float64)), c),
            bs.KERNELS, res["fail"])

        # detection floor: (1 + theta) on the accumulated sum
        thetas = 10.0 ** np.arange(-17, -8, 0.25)
        for n in ("linear", "rbf", "poly2", "poly4"):
            for c, X, KR, KnR in data:
                found = None
                for th in thetas:
                    K = sh.kernel(n, X, X, c, mode=14, theta=float(th))
                    u, _ = score(n, K, X, c, KR[n], KnR[n])
                    if u > 1.0:
                        found = float(th)
                        break
                res["floor"][f"{n} | {c['tag']} {c['dist']} p={c['p']}"] = dict(
                    theta_detected=found, eps_dot=float(B.eps_dot(c["p"])),
                    ratio=(found / float(B.eps_dot(c["p"])) if found else None))

    out = HERE.parent / "results" / "bound_mutation.json"
    out.write_text(json.dumps(res, indent=1))
    print("MUST PASS (use <= 1 expected):")
    for k, v in res["pass"].items():
        print(f"  {k:62s} max use {v['max_use']:9.3g}   {'REJECTED' if v['detected'] else 'accepted'}")
    print("\nMUST FAIL (use > 1 expected):")
    for k, v in res["fail"].items():
        print(f"  {k:62s} max use {v['max_use']:9.3g}   {'rejected' if v['detected'] else 'NOT DETECTED'}"
              f"   (worst cell: {100 * v['max_violating_fraction']:.1f}% of entries over)")
    print("\nDETECTION FLOOR: smallest theta in (1+theta)*sum with use > 1, vs eps_dot(p)")
    for k, v in res["floor"].items():
        th = v["theta_detected"]
        print(f"  {k:40s} theta* = {th if th is None else format(th, '.2g'):>8}   eps_dot = {v['eps_dot']:.2g}"
              f"   theta*/eps_dot = {'-' if th is None else format(th / v['eps_dot'], '.2f')}")


if __name__ == "__main__":
    main()
