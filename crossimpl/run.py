#!/usr/bin/env python
"""R-vs-Python end-to-end agreement gate. A RELEASE GATE (PSVR_STATUS.md): neither package releases unless this
passes. It never skips: a missing R, a missing psvr (R) or a missing psvr (Python) is a FAILURE.

    python crossimpl/run.py [--work DIR] [--write-fixture]

1. writes the inputs (cases.py) as raw binary64;  2. Rscript fit_r.R fits every case in R;
3. fits the same cases in Python (python/tests/agreement.py composes the package's functions);
4. judges every case against the declared guarantee (CROSS_IMPL.md) and exits non-zero on any violation;
5. --write-fixture: commits inputs + R output as python/tests/fixtures/psvr_fixtures_cross.{json,bin}, which the
   Python suite then consumes with no R (tests/test_cross_fixture.py).
Each case is a hard assertion except the SMO envelope, which is an empirical calibration: its `use_fit` is reported
and asserted (<= 1) too, because a number that is reported and not asserted is how a drift goes unseen.
SCOPE (PSVR_STATUS.md 22.2): the envelope covers the fitted values on the TRAINING samples (`use_fit`, ASSERTED).
The held-out term `spread_pred` is REPORTED here as an R-versus-Python AGREEMENT number and is not judged against
the envelope (no held-out envelope was ever declared for Models 1-2: that is a guarantee question, and it is unbounded).
What WATCHES the Python side of it is a different question, a REGRESSION one: python/tests/test_py_baseline.py asserts,
bit for bit, that the port still reproduces its own committed outputs (alpha, alpha*, b, convergence flag, iteration
count, fitted and held-out predictions) for all 180 cases, without reference to R (22.2.2, option W1; regenerate only by
hand with crossimpl/write_py_baseline.py). Agreement with R is not what that asserts, and R's side is not a fixed reference.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python" / "tests"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import agreement as ag  # noqa: E402
import cases as cs  # noqa: E402
import platform_report  # noqa: E402


def load_r(d: Path):
    meta = json.loads((d / "r_out.json").read_text())
    buf = np.fromfile(d / "r_out.bin", dtype="<f8")
    get = lambda e: buf[e["offset"] // 8: e["offset"] // 8 + e["n"]].copy()
    return meta["provenance"], {c["id"]: {k: (get(v) if isinstance(v, dict) and "offset" in v else v) for k, v in c.items()}
                                for c in meta["cases"]}


def judge(cases, R, hyper, path="functional"):
    rows, fails = [], []
    for c in cases:
        row, f = ag.judge_case(c, R[c["id"]], hyper, path=path)
        rows.append(row); fails += [(f"[{path}] {x[0]}", *x[1:]) for x in f]
    return rows, fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=None)
    ap.add_argument("--write-fixture", action="store_true")
    ap.add_argument("--skip-r", action="store_true", help="reuse r_out.* already in --work (local iteration only; CI never passes it)")
    a = ap.parse_args()
    platform_report.report_python()   # the platform of THIS process, printed before any comparison (PSVR_STATUS.md 22.2.2)
    work = Path(a.work) if a.work else Path(tempfile.mkdtemp(prefix="crossimpl_"))
    if not a.skip_r:
        if shutil.which("Rscript") is None:
            sys.exit("FAIL: Rscript not found. This gate does not skip.")
        cases = cs.all_cases()
        cs.write_inputs(cases, work)
        p = subprocess.run(["Rscript", str(Path(__file__).parent / "fit_r.R"), str(work)], capture_output=True, text=True)
        sys.stdout.write(p.stdout); sys.stderr.write(p.stderr)
        if p.returncode:
            sys.exit("FAIL: the R side did not run (is psvr HEAD installed, with jsonlite?)")
    inp = json.loads((work / "inputs.json").read_text())
    cases = cs.all_cases()
    prov, R = load_r(work)
    rows, fails = judge(cases, R, inp["hyper"])
    (work / "report.json").write_text(json.dumps(rows))
    # THE USER PATH: the same 180 cases through MapeSVR / RmspeLSSVR.fit().predict(). judge_case asserts (hard) that
    # the estimator is bit-identical to the functional layer, then applies the same judge, so the bounds are the same.
    rows_e, fails_e = judge(cases, R, inp["hyper"], path="estimator")
    (work / "report_estimator.json").write_text(json.dumps(rows_e))
    fails += fails_e
    print(f"estimator path: {len(rows_e)} cases judged, {len(fails_e)} violation(s); max LS use "
          f"{max(r['use'] for r in rows_e if r['model'] == 'rmspe'):.3e}")
    ls = [r for r in rows if r["model"] == "rmspe"]
    sm = [r for r in rows if r["model"] == "mape"]
    smc = [r for r in sm if not str(r["tier"]).endswith("guarantee]")]
    print(f"\nR: {prov['r_version']}, psvr {prov['psvr_version']} ({prov['psvr_git_sha']}), LAPACK {prov['lapack']}")
    print(f"LS-SVR cases {len(ls)}: max use of derived bound = {max(r['use'] for r in ls):.3e}; "
          f"max kappa_inf {max(r['kappa'] for r in ls):.2e}; max |f_py-f_R|/y (test) {max(r['spread_pred'] for r in ls):.2e}")
    fin = lambda v: [x for x in v if np.isfinite(x)]
    print(f"MAPE-SVR cases {len(sm)}: converged on both sides {len(smc)}; "
          f"ASSERTED  max use_fit (training fit / envelope) = {max(fin(r['use_fit'] for r in smc), default=float('nan')):.3e}; "
          f"REPORTED  max spread_pred (held-out, not judged) = {max((r['spread_pred'] for r in smc), default=float('nan')):.2e}; "
          f"max |dMAPE_test| = {max(abs(r['mape_test_py'] - r['mape_test_R']) for r in smc):.3g} pp")
    for rho in cs.RHOS:
        for kern in cs.KERNELS:
            g = [r for r in smc if r["rho"] == rho and r["kernel"] == kern]
            if g:
                u = fin(r["use_fit"] for r in g)
                print(f"   {kern:<10} rho_y={rho:<7g} n={len(g):<3} REPORTED spread_pred max {max(r['spread_pred'] for r in g):.2e}   "
                      f"envelope {g[0]['envelope']:.2e}   ASSERTED max use_fit {max(u):.2e}" if u else
                      f"   {kern:<10} rho_y={rho:<7g} n={len(g):<3} REPORTED spread_pred max {max(r['spread_pred'] for r in g):.2e}   (G1 only, no envelope declared)")
    if a.write_fixture:
        d = ROOT / "python" / "tests" / "fixtures"
        shutil.copy(work / "inputs.bin", d / "psvr_fixtures_cross.in.bin")
        shutil.copy(work / "r_out.bin", d / "psvr_fixtures_cross.r.bin")
        (d / "psvr_fixtures_cross.json").write_text(json.dumps(dict(
            provenance=dict(generator="crossimpl/run.py (inputs: crossimpl/cases.py; R side: crossimpl/fit_r.R)", **prov),
            inputs=inp, r_out=json.loads((work / "r_out.json").read_text())["cases"]), indent=0))
        print("fixture written")
    if fails:
        for f in fails[:30]:
            print("VIOLATION", *f)
        sys.exit(f"FAIL: {len(fails)} violation(s)")
    print("PASS")


if __name__ == "__main__":
    main()
