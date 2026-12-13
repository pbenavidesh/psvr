#!/usr/bin/env python
"""DIAGNOSTIC (PSVR_STATUS.md section 24). Two jobs, no shipped file touched.

  python crossimpl/diag_compare.py ast
      Structural check, in the manner of test_cross_inputs_blas_free.py: name every BLAS/LAPACK-dispatching construct
      in the Python modules that produce f_py (kernel construction, the SMO driver call, the fitted/prediction
      products, the LS solve), and scan the C++ the Python extension is built from for BLAS references. Prints; exits 0.

  python crossimpl/diag_compare.py compare DIR [DIR ...]
      DIR = a diag_envelope work dir (or a downloaded artifact dir) holding diag.json and py_out.npz. Groups the runs by
      inputs.bin hash, and inside a group compares every run to the first: r_out.bin hash (does R move?), `use` of the
      focus case, iteration counts, and per Python output component (omega, alpha, alpha*, b, fitted, pred) how many of
      the 180 cases differ bit-wise and the max relative difference.
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import numpy as np

FOCUS = "mape-none-rbf-rho4900-s1"
ROOT = Path(__file__).resolve().parent.parent
BLAS_NAMES = {"dot", "vdot", "matmul", "inner", "tensordot", "einsum", "linalg", "kron", "trace", "lstsq", "solve",
              "inv", "cholesky", "svd", "eig", "eigh", "norm", "lapack", "cdist", "pdist", "dgetrf", "dgetrs", "dgecon"}
FILES = [ROOT / "python/src/psvr/_kernels.py", ROOT / "python/src/psvr/_lssvr.py", ROOT / "python/src/psvr/_rnum.py",
         ROOT / "python/src/psvr/_spectral.py", ROOT / "python/src/psvr/_warm_start.py",
         ROOT / "python/src/psvr/_estimators.py", ROOT / "python/tests/agreement.py"]


def scan(path: Path):
    src = path.read_text()
    tree = ast.parse(src)
    hits = []
    for fn in [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]:
        for n in ast.walk(fn):
            what = None
            if isinstance(n, ast.BinOp) and isinstance(n.op, ast.MatMult):
                what = "@"
            elif isinstance(n, ast.Attribute) and n.attr in BLAS_NAMES:
                what = "." + n.attr
            if what:
                hits.append((n.lineno, fn.name, what))
    # de-duplicate (nested defs are walked twice)
    return sorted(set(hits))


def do_ast():
    for f in FILES:
        hits = scan(f)
        print(f"{f.relative_to(ROOT)}: " + ("no BLAS-dispatching construct" if not hits else ""))
        for ln, fn, w in hits:
            print(f"    line {ln:<4} in {fn}(): {w}")
    print("\nC++ the Python extension is built from (core_*.cpp via python/CMakeLists.txt, binding/_core.cpp):")
    import re
    for f in sorted((ROOT / "src").glob("core_*.cpp")) + sorted((ROOT / "src").glob("core_*.h")) + [ROOT / "python/binding/_core.cpp"]:
        t = f.read_text()
        refs = [(i + 1, l.strip()) for i, l in enumerate(t.splitlines()) if re.search(r"blas|dgemv|dgemm|F77_CALL|cblas", l, re.I)]
        print(f"  {f.relative_to(ROOT)}: " + ("no BLAS reference" if not refs else f"{len(refs)} reference(s)"))
        for i, l in refs[:6]:
            print(f"      {i}: {l[:110]}")


def load(d: Path):
    return json.loads((d / "diag.json").read_text()), np.load(d / "py_out.npz")


def do_compare(dirs):
    runs = [(Path(d),) + load(Path(d)) for d in dirs]
    groups = {}
    for d, j, z in runs:
        groups.setdefault(j["inputs_bin_sha256"], []).append((d, j, z))
    for sha, g in groups.items():
        print(f"\n=== inputs.bin {sha[:12]}  ({len(g)} runs) ===")
        d0, j0, z0 = g[0]
        ct = lambda j: j["platform"]["OPENBLAS_CORETYPE"]
        for d, j, z in g:
            s = j["summary"]
            tp = j["platform"]["threadpoolctl"]
            arch = ",".join(sorted({str(i.get("architecture")) for i in tp if i.get("internal_api") == "openblas"})) if isinstance(tp, list) else "?"
            print(f"  {j['label'] or d.name:<22} coretype={ct(j):<9} numpy-openblas-arch={arch:<10} cpu={j['platform']['cpu_model']}\n"
                  f"      r_out.bin {j['r_out_bin_sha256'][:12]}  R-BLAS-core: {(j['platform']['r_blas_core_under_this_env'] or '')[:40]}\n"
                  f"      focus use {s['focus_use']:.6g}   rbf rho4900 max use {s['group_rbf_rho4900_max_use']:.6g}   "
                  f"MAPE use>1: {s['n_use_gt_1']}   max LS use {s['max_ls_use']:.3e}")
        print(f"  --- every run vs {j0['label'] or d0.name} (same inputs):")
        for d, j, z in g[1:]:
            c0, c1 = {c["id"]: c for c in j0["cases"]}, {c["id"]: c for c in j["cases"]}
            nr = sum(c0[i]["r_sha"] != c1[i]["r_sha"] for i in c0)
            ni_r = sum(c0[i]["iter_R"] != c1[i]["iter_R"] for i in c0)
            ni_p = sum(c0[i]["iter_py"] != c1[i]["iter_py"] for i in c0)
            print(f"  {j['label'] or d.name}: r_out.bin {'DIFFERS' if j['r_out_bin_sha256'] != j0['r_out_bin_sha256'] else 'identical'} "
                  f"({nr}/180 cases' R output differ; iter_R differs {ni_r}; iter_py differs {ni_p})")
            for comp in ("omega", "alpha", "alpha_star", "b", "fitted", "pred"):
                nd = 0
                for i in c0:
                    if comp == "omega":
                        nd += c0[i]["py_sha_parts"].get("omega") != c1[i]["py_sha_parts"].get("omega")
                if comp == "omega":
                    print(f"      py omega/A      differs in {nd}/180 cases (hash only)")
                    continue
                for mdl in ("mape", "rmspe"):
                    nd, mx, tot = 0, 0.0, 0
                    for i in c0:
                        if not i.startswith(mdl):
                            continue
                        ka = f"{i}|{comp}"
                        if ka in z0.files and ka in z.files:
                            tot += 1
                            a_, b_ = z0[ka], z[ka]
                            if a_.tobytes() != b_.tobytes():
                                nd += 1
                                mx = max(mx, float(np.max(np.abs(a_ - b_) / np.maximum(np.abs(a_), np.finfo(float).tiny))))
                    if tot:
                        print(f"      py {comp:<11} [{mdl:<5}] differs in {nd}/{tot} cases, max relative {mx:.2e}")
            fa, fb = c0[FOCUS], c1[FOCUS]
            print(f"      focus case {FOCUS}: use {fa['use']!r} -> {fb['use']!r};  iter_R {fa['iter_R']}->{fb['iter_R']}  iter_py {fa['iter_py']}->{fb['iter_py']}")


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "ast":
        do_ast()
    elif len(sys.argv) >= 3 and sys.argv[1] == "compare":
        do_compare(sys.argv[2:])
    else:
        sys.exit(__doc__)
