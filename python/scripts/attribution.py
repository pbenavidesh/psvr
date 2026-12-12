#!/usr/bin/env python
"""Attribute the kernel drift: accumulator width vs pow() width.

The standalone kernels differ from the R build in two places (core_smo_types.h):
the inner-product accumulator (long double -> double) and, for degree >= 3,
the pow() argument type (powl -> pow). Compiling the UNMODIFIED
core_kernel_*.cpp without -DPSVR_STANDALONE_BUILD gives the R-build kernels
(accum_t = long double) outside R; a 2x2 poly variant (this file's shim, not
the core) separates the two causes. Compared against the R fixtures.

    python scripts/attribution.py
"""
import ctypes
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE.parent.parent / "src"
sys.path.insert(0, str(HERE.parent / "tests"))
from conftest import Fixtures, ulp_distance  # noqa: E402

import psvr  # noqa: E402

SHIM = r'''
#include <cmath>
#include "core_kernel.h"
using psvr::Index;
extern "C" {
void core_rbf(const double*a,const double*b,long n1,long n2,long p,double s,double*o){psvr::kernel_rbf(a,b,n1,n2,p,s,o);}
void core_lin(const double*a,const double*b,long n1,long n2,long p,double*o){psvr::kernel_linear(a,b,n1,n2,p,o);}
void core_poly(const double*a,const double*b,long n1,long n2,long p,double c,int d,double*o){psvr::kernel_poly(a,b,n1,n2,p,c,d,o);}
// Same loop as core_kernel_poly.cpp with the two widths chosen independently.
void variant_poly(const double*X1,const double*X2,long N1,long N2,long p,double coef0,int degree,
                  int acc_ld,int pow_ld,double*out){
  for (long i=0;i<N1;++i) for (long j=0;j<N2;++j){
    double dot;
    if (acc_ld){ long double s=0.0L; for(long k=0;k<p;++k){const double pp=X1[k*N1+i]*X2[k*N2+j]; s+=(long double)pp;} dot=(double)s; }
    else       { double s=0.0;       for(long k=0;k<p;++k){const double pp=X1[k*N1+i]*X2[k*N2+j]; s+=pp;}               dot=s; }
    const double base=dot+coef0; double v;
    if (degree==2) v=base*base;
    else if (pow_ld) v=(double)std::pow((long double)base,(long double)degree);
    else v=std::pow(base,(double)degree);
    out[j*N1+i]=v; } }
}
'''


def main():
    fx = Fixtures()
    X1 = fx.arr("kern/X1"); N, p = X1.shape
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / "shim.cpp").write_text(SHIM)
        so = td / "shim.so"
        subprocess.run(["g++", "-O2", "-shared", "-fPIC", "-ffp-contract=off", "-std=c++17",
                        f"-I{SRC}", str(td / "shim.cpp"), str(SRC / "core_kernel_rbf.cpp"),
                        str(SRC / "core_kernel_linear.cpp"), str(SRC / "core_kernel_poly.cpp"),
                        "-o", str(so)], check=True)  # NOTE: no -DPSVR_STANDALONE_BUILD
        lib = ctypes.CDLL(str(so))
        dp = ctypes.POINTER(ctypes.c_double)
        def ptr(a): return a.ctypes.data_as(dp)
        def out(): return np.zeros((N, N), order="F")

        def core(kind, deg=None):
            o = out()
            if kind == "rbf":
                lib.core_rbf(ptr(X1), ptr(X1), N, N, p, ctypes.c_double(1.5), ptr(o))
            elif kind == "linear":
                lib.core_lin(ptr(X1), ptr(X1), N, N, p, ptr(o))
            else:
                lib.core_poly(ptr(X1), ptr(X1), N, N, p, ctypes.c_double(1.0), deg, ptr(o))
            return o

        def variant(deg, acc_ld, pow_ld):
            o = out()
            lib.variant_poly(ptr(X1), ptr(X1), N, N, p, ctypes.c_double(1.0), deg, acc_ld, pow_ld, ptr(o))
            return o

        rows = []
        def row(label, got, name):
            ref = fx.arr(f"kern/{name}/self")
            u = ulp_distance(got, ref)
            rows.append((label, name, float(np.mean(u == 0)), int(u.max())))

        # unmodified core without the macro == R-build kernels
        row("core, accum_t=long double (R flavour)", core("rbf"), "rbf")
        row("core, accum_t=long double (R flavour)", core("linear"), "linear")
        for d in (2, 3, 4):
            row("core, accum_t=long double (R flavour)", core("poly", d), f"poly{d}")
        # 2x2 poly factorial
        for d in (2, 3, 4):
            for acc_ld, pow_ld, lab in [(1, 1, "acc=ld  pow=ld "), (1, 0, "acc=ld  pow=dbl"),
                                        (0, 1, "acc=dbl pow=ld "), (0, 0, "acc=dbl pow=dbl")]:
                if d == 2:  # no pow() at degree 2: keep one row per accumulator
                    if pow_ld == 0:
                        continue
                    lab = "acc=ld  (no pow)" if acc_ld else "acc=dbl (no pow)"
                row(f"variant {lab}", variant(d, acc_ld, pow_ld), f"poly{d}")
        # harness check: acc=dbl pow=dbl must equal the shipped binding bit for bit
        for d in (2, 3, 4):
            mine = psvr.kernel_poly(X1, X1, 1.0, d)
            assert np.array_equal(mine.view(np.int64), variant(d, 0, 0).view(np.int64)), d
        print(f"harness check OK: variant(dbl,dbl) == binding bit-for-bit (N={N}, p={p})\n")
        print(f"{'build':44s} {'kernel':7s} {'bit-equal to R':>15s} {'max ulp':>9s}")
        for label, name, be, mu in rows:
            print(f"{label:44s} {name:7s} {be:15.4f} {mu:9d}")


if __name__ == "__main__":
    main()
