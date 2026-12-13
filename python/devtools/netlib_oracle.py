"""DEVELOPMENT ORACLE -- not part of the package, not imported by any test, not in the wheel.

Establishes, by calling the SYSTEM netlib LAPACK through ctypes (the very library R is linked against here:
`R: La_library()` = /usr/lib/x86_64-linux-gnu/lapack/liblapack.so.3.12.1), that the Models 3/4 parity break
against R is the LAPACK IMPLEMENTATION (scipy wheels bundle OpenBLAS), not the driver or the algorithm:

  1. netlib dgesv on R's captured bordered system reproduces R's solution BIT FOR BIT (all fixture cases);
  2. scipy's dgetrf returns the same PIVOT SEQUENCE as netlib's;
  3. the declared forward-error bound (tests/bounds.py::lu_forward_bound) holds over an ENSEMBLE of
     systems of the same structure (not just the 14 fixtures), netlib-vs-scipy, with `use` = observed/bound.

Needs: numpy, scipy, the netlib liblapack. Needs NO R. Fails loudly (non-zero exit) if the library is absent;
it is a measurement, never a skipped test.   Run:  python devtools/netlib_oracle.py [--write]
--write   regenerates tests/fixtures/ls_netlib_pivots.json (committed data the Python suite consumes) and
          results/lapack_oracle.md.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import scipy
from scipy.linalg import lapack

PY = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PY / "tests"))
from bounds import lu_forward_bound  # noqa: E402
from conftest import Fixtures, ulp_distance  # noqa: E402
from psvr._kernels import kernel_matrix, sym_kernel_matrix  # noqa: E402
from psvr._lssvr import assemble_bordered_system, solve_bordered  # noqa: E402

LIB = os.environ.get("PSVR_NETLIB_LAPACK", "/usr/lib/x86_64-linux-gnu/lapack/liblapack.so.3.12.1")
BITS = lambda a: np.ascontiguousarray(a, dtype=np.float64).view(np.int64)


def load():
    if not os.path.exists(LIB):
        sys.exit(f"netlib liblapack not found at {LIB} (set PSVR_NETLIB_LAPACK). This oracle does not skip.")
    return ctypes.CDLL(LIB)


def netlib_solve(lib, A, b):
    """dgetrf + dgetrs from netlib. Returns (x, packed LU, 0-based pivots)."""
    n = A.shape[0]
    LU = np.array(A, order="F", dtype=np.float64)
    x = np.array(b, order="F", dtype=np.float64).reshape(-1, 1)
    ni, one, info = ctypes.c_int(n), ctypes.c_int(1), ctypes.c_int()
    ipiv = (ctypes.c_int * n)()
    p = lambda a: a.ctypes.data_as(ctypes.c_void_p)
    lib.dgetrf_(ctypes.byref(ni), ctypes.byref(ni), p(LU), ctypes.byref(ni), ipiv, ctypes.byref(info))
    assert info.value == 0
    tr = ctypes.c_char(b"N")
    lib.dgetrs_(ctypes.byref(tr), ctypes.byref(ni), ctypes.byref(one), p(LU), ctypes.byref(ni), ipiv, p(x),
                ctypes.byref(ni), ctypes.byref(info))
    assert info.value == 0
    return x[:, 0].copy(), LU, np.array(ipiv) - 1


def lapack_version(lib):
    a, b, c = (ctypes.c_int() for _ in range(3))
    lib.ilaver_(ctypes.byref(a), ctypes.byref(b), ctypes.byref(c))
    return f"{a.value}.{b.value}.{c.value}"


def ensemble(lib, n_sys=240, seed=11):
    """Random bordered systems with the m3/m4 structure; netlib vs scipy dgetrf/dgetrs."""
    g = np.random.default_rng(seed)
    kerns = [{"type": "rbf", "sigma": 1.5}, {"type": "linear"}, {"type": "polynomial", "degree": 2, "coef0": 1.0},
             {"type": "polynomial", "degree": 3, "coef0": 1.0}]
    rows = []
    for t in range(n_sys):
        n = int(g.choice([30, 80, 200, 400]))
        p = int(g.choice([2, 3, 7]))
        X = np.asfortranarray(g.standard_normal((n, p)))
        rho = float(10 ** g.uniform(0, 4))
        z = X @ g.standard_normal(p) + 0.3 * g.standard_normal(n)
        y = rho ** ((z - z.min()) / (z.max() - z.min()) - 0.5)
        gam = float(10 ** g.uniform(-2, 4))
        spec = kerns[int(g.integers(len(kerns)))]
        sym = bool(g.integers(2))
        raw = sym_kernel_matrix(spec, X, int(g.choice([-1, 1]))) if sym else kernel_matrix(spec, X)
        A, rhs = assemble_bordered_system(raw, y, gam, bool(g.integers(2)))
        try:
            x_py = solve_bordered(A, rhs)
        except np.linalg.LinAlgError:
            continue
        x_nl, LU, piv = netlib_solve(lib, A, rhs)
        kappa, eta, bound = lu_forward_bound(A)
        err = float(np.linalg.norm(x_py - x_nl, np.inf) / np.linalg.norm(x_nl, np.inf))
        rows.append(dict(n=n, kernel=spec["type"], sym=sym, rho=rho, gamma=gam, kappa=kappa, eta=eta,
                         bound=bound, err=err, bit_equal=bool(np.array_equal(BITS(x_py), BITS(x_nl))),
                         same_pivots=bool(np.array_equal(lapack.dgetrf(A)[1], piv))))
    return rows


def main(write):
    lib = load()
    ver = lapack_version(lib)
    fx = Fixtures(stem="psvr_fixtures_b")
    cases = sorted(fx.meta["ls_cases"])
    pivots, ok_bits = {}, 0
    for cn in cases:
        A, rhs, sol = (fx.arr(f"ls/{cn}/{k}") for k in ("A", "rhs", "sol"))
        x, _, piv = netlib_solve(lib, A, rhs)
        ok_bits += bool(np.array_equal(BITS(x), BITS(sol)))
        assert np.array_equal(lapack.dgetrf(np.asfortranarray(A))[1], piv), f"{cn}: pivots differ"
        pivots[cn] = [int(v) for v in piv]
    print(f"netlib {ver} ({LIB}): bit-equal to R's solution in {ok_bits}/{len(cases)}; pivots equal scipy's in {len(cases)}/{len(cases)}")
    assert ok_bits == len(cases), "netlib no longer reproduces R's fixtures"
    rows = ensemble(lib)
    use = np.array([r["err"] / r["bound"] for r in rows if np.isfinite(r["bound"])])
    vac = sum(not np.isfinite(r["bound"]) for r in rows)
    k = np.array([r["kappa"] for r in rows])
    print(f"ensemble: {len(rows)} systems, kappa_inf {k.min():.1e}..{k.max():.1e}, vacuous-bound {vac}, "
          f"bit-equal netlib/scipy {sum(r['bit_equal'] for r in rows)}, same pivots {sum(r['same_pivots'] for r in rows)}")
    print(f"   use = err/bound: max {use.max():.2e}  median {np.median(use):.2e}  violations {(use > 1).sum()}")
    if write:
        (PY / "tests" / "fixtures" / "ls_netlib_pivots.json").write_text(json.dumps(dict(
            provenance=dict(generator="devtools/netlib_oracle.py", library=LIB, lapack_version=ver,
                            scipy=scipy.__version__, note="0-based dgetrf pivots of netlib LAPACK on R's captured bordered A"),
            pivots=pivots), indent=1) + "\n")
        md = [f"# netlib LAPACK oracle (development)\n", f"netlib {ver} via ctypes ({LIB}), scipy {scipy.__version__}.\n",
              f"* R's bordered-system solutions reproduced bit for bit by netlib dgesv: **{ok_bits}/{len(cases)}**; scipy (OpenBLAS) pivots equal netlib's: {len(cases)}/{len(cases)}.",
              f"* Ensemble ({len(rows)} bordered systems, n in 30..400, rho_y 1..1e4, gamma 1e-2..1e4, rbf/linear/poly2/poly3, sym and not): "
              f"kappa_inf {k.min():.1e}..{k.max():.1e}; scipy bit-equal to netlib in {sum(r['bit_equal'] for r in rows)}; vacuous bound {vac}.",
              f"* use = observed / declared bound: max **{use.max():.2e}**, median {np.median(use):.2e}, violations **{int((use > 1).sum())}**."]
        (PY / "results" / "lapack_oracle.md").write_text("\n".join(md) + "\n")
        (PY / "results" / "lapack_oracle.json").write_text(json.dumps(rows))
    return int((use > 1).sum())


if __name__ == "__main__":
    sys.exit(1 if main("--write" in sys.argv) else 0)
