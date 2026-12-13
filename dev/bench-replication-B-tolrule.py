"""Replication campaign, INSTRUMENT B (per-pair tolerance rule), reusing PSVR_STATUS.md 18.2's sweep harness.

Runs python/scripts/task2_rho_sweep.py's own problem family (make / solve / fitted), N = 80, p = 3, RBF sigma = 1.5,
C = 10, eps = 5, 10 values of rho_y, over S seeds (the first 12 are the committed ones), for each rule in
{max (shipped), uniform, min} and a tolerance LADDER, so iterations can be reported at matched accuracy as well as at
matched tolerance.

Needs the SCRATCH build of the core (copy of src/ with PSVR_TOLRULE / PSVR_FREEZERULE switches; the shipped src/ is
untouched) on the import path:  --site <dir containing the scratch psvr package>.  The script REFUSES to run unless
`psvr._core` is imported from that directory, because an editable install of the shipped package would otherwise win
silently.

Validity gate (mandatory, run by --gate): the shipped setting must reproduce python/results/task2_rho_sweep.json
exactly (it1 and it2, every cell).  Measurements are only meaningful if the gate passed, and it is recorded in the
output file.

dist = max_k |f - f*| / y_k, f* from a tol = 1e-10 solve of the same Omega under the SHIPPED rule (env unset), shared
by all rules.  Both perturbed Omegas (Om, Om2) are solved as in the harness; iterations are recorded per solve and
dist is the maximum of the two.

Usage:
  python dev/bench-replication-B-tolrule.py --site <scratch site> --S 30 --out x.json
  python dev/bench-replication-B-tolrule.py --site <scratch site> --gate
"""
import argparse
import json
import os
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--site", required=True)
ap.add_argument("--S", type=int, default=30)
ap.add_argument("--out", default="bench_replication_B_tolrule.json")
ap.add_argument("--gate", action="store_true")
ap.add_argument("--tols", default="3e-2,1e-2,3e-3,1e-3,3e-4,1e-4")
ap.add_argument("--rhos", default="1.5,3,10,30,100,300,1000,3000,10000,30000")
ap.add_argument("--repo", default=str(Path(__file__).resolve().parents[1]))
args = ap.parse_args()

SITE = str(Path(args.site).resolve())
sys.path.insert(0, SITE)
sys.meta_path = [f for f in sys.meta_path if "editable" not in repr(f).lower() and "scikit" not in repr(f).lower()]
import psvr  # noqa: E402
from psvr import _core  # noqa: E402
assert psvr.__file__.startswith(SITE) and _core.__file__.startswith(SITE), (psvr.__file__, _core.__file__)

for k in ("PSVR_TOLRULE", "PSVR_FREEZERULE"):
    os.environ.pop(k, None)
os.environ["RHOS"] = args.rhos
sys.path.insert(0, str(Path(args.repo) / "python" / "scripts"))
import numpy as np  # noqa: E402
import task2_rho_sweep as T  # noqa: E402  (the 18.2 harness itself; reads RHOS at import)
from task2_dual_objective import fitted  # noqa: E402

RHOS = T.RHOS
RULES = ["max", "uniform", "min"]


def gate():
    """Shipped setting vs the committed JSON, cell by cell."""
    committed = json.load(open(Path(args.repo) / "python" / "results" / "task2_rho_sweep.json"))
    R = {(r["rho"], r["seed"], r["tol"]): r for r in committed}
    out = {}
    for label, env in (("unset", {}), ("explicit", {"PSVR_TOLRULE": "max", "PSVR_FREEZERULE": "asym"})):
        for k in ("PSVR_TOLRULE", "PSVR_FREEZERULE"):
            os.environ.pop(k, None)
        os.environ.update(env)
        same = n = 0
        for rho in [float(v) for v in "1.5,3,10,30,100,300,1000,3000,10000,30000".split(",")]:
            for seed in range(12):
                X, y, Om, Om2 = T.make(rho, seed)
                for tol in (1e-2, 1e-3, 1e-4):
                    r1, r2 = T.solve(Om, y, tol), T.solve(Om2, y, tol)
                    c = R[(rho, seed, tol)]
                    n += 1
                    same += int(r1["iterations"]) == c["it1"] and int(r2["iterations"]) == c["it2"]
        out[label] = [same, n]
        print(f"gate [{label}]: {same}/{n} cells identical (it1 and it2)", flush=True)
    for k in ("PSVR_TOLRULE", "PSVR_FREEZERULE"):
        os.environ.pop(k, None)
    return out


def sweep(tols, S):
    rows = []
    for rho in RHOS:
        for seed in range(S):
            X, y, Om, Om2 = T.make(rho, seed)
            for k in ("PSVR_TOLRULE", "PSVR_FREEZERULE"):
                os.environ.pop(k, None)
            t1, t2 = T.solve(Om, y, 1e-10), T.solve(Om2, y, 1e-10)       # f* under the SHIPPED rule
            f1s = fitted(Om, y, t1["alpha"], t1["alpha_star"], t1["b"])
            f2s = fitted(Om2, y, t2["alpha"], t2["alpha_star"], t2["b"])
            for rule in RULES:
                os.environ["PSVR_TOLRULE"] = rule
                for tol in tols:
                    r1, r2 = T.solve(Om, y, tol), T.solve(Om2, y, tol)
                    f1 = fitted(Om, y, r1["alpha"], r1["alpha_star"], r1["b"])
                    f2 = fitted(Om2, y, r2["alpha"], r2["alpha_star"], r2["b"])
                    rows.append(dict(rho=rho, seed=seed, rule=rule, tol=tol,
                                     it1=int(r1["iterations"]), it2=int(r2["iterations"]),
                                     conv=bool(r1["converged"] and r2["converged"]),
                                     dist=float(max((np.abs(f1 - f1s) / y).max(), (np.abs(f2 - f2s) / y).max())),
                                     ref_conv=bool(t1["converged"] and t2["converged"])))
            os.environ.pop("PSVR_TOLRULE", None)
        print(f"rho={rho:g} done", file=sys.stderr, flush=True)
    return rows


if __name__ == "__main__":
    print("psvr from", psvr.__file__, "core", _core.__file__, flush=True)
    g = gate()
    if args.gate:
        sys.exit(0)
    if not all(v[0] == v[1] for v in g.values()):
        sys.exit("VALIDITY GATE FAILED: scratch core at its shipped setting does not reproduce the committed reference")
    tols = [float(v) for v in args.tols.split(",")]
    rows = sweep(tols, args.S)
    json.dump(dict(gate=g, S=args.S, tols=tols, rhos=RHOS, rows=rows,
                   psvr_core=_core.__file__, numpy=np.__version__), open(args.out, "w"))
    print("wrote", args.out, len(rows), "rows")
