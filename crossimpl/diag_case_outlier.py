#!/usr/bin/env python
"""DIAGNOSTIC (PSVR_STATUS.md section 24, round 4, Task 1). DESCRIPTIVE: per-case covariates of the 29 RBF cases that converge on both
sides, the distribution of each, and where mape-none-rbf-rho4900-s1 sits. No model is fitted and no p-value is reported.
Writes nothing but stdout (redirect it). Touches no shipped file; asserts nothing.

    python crossimpl/diag_case_outlier.py --inputs-dir DIR_with_inputs.{json,bin} --env NAME=DIAG_DIR_or_files ...
An env is a work dir holding diag.json, py_out.npz and r_out.bin (r_out.json optional: the layout is deterministic and is re-derived
from the case list, and checked against r_out.json whenever that file exists, so runner artifacts that carry only r_out.bin work).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python" / "tests"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import agreement as ag  # noqa: E402
import cases as cs  # noqa: E402
import psvr  # noqa: E402
from psvr._kernels import kernel_matrix, prepare_omega_m1, prepare_omega_m2, sym_kernel_matrix  # noqa: E402

FOCUS = "mape-none-rbf-rho4900-s1"
TOLB = 1e-10


def load_inputs(d: Path):
    inp = json.loads((d / "inputs.json").read_text())
    buf = np.fromfile(d / "inputs.bin", dtype="<f8")
    out = {}
    for e in inp["cases"]:
        c = {k: e[k] for k in ("id", "model", "a", "kernel", "rho", "seed")}
        for k in ("X", "y", "Xnew", "ynew"):
            o, shp = e[k]["offset"] // 8, e[k]["shape"]
            a = buf[o:o + int(np.prod(shp))].copy()
            c[k] = np.asfortranarray(a.reshape(shp, order="F")) if len(shp) > 1 else a
        out[c["id"]] = c
    return inp, out


def load_r_bin(binpath: Path, order, hyper):
    """r_out.bin layout written by fit_r.R: per case in input order: fitted(N), pred(NT), b(1), alpha(N), [alpha_star(N) if mape]."""
    buf = np.fromfile(binpath, dtype="<f8")
    N, NT = hyper["N"], hyper["ntest"]
    off, out = 0, {}
    for c in order:
        r = {}
        for name, n in (("fitted", N), ("pred", NT), ("b", 1), ("alpha", N)) + ((("alpha_star", N),) if c["model"] == "mape" else ()):
            r[name] = buf[off:off + n].copy(); off += n
        out[c["id"]] = r
    assert off == buf.size, (off, buf.size)
    return out


def check_layout(d: Path, R, order):
    j = d / "r_out.json"
    if not j.exists():
        return "no r_out.json (layout derived, unchecked)"
    meta = json.loads(j.read_text()); buf = np.fromfile(d / "r_out.bin", dtype="<f8")
    for c in meta["cases"]:
        for k, v in c.items():
            if isinstance(v, dict) and "offset" in v:
                assert np.array_equal(buf[v["offset"] // 8: v["offset"] // 8 + v["n"]], R[c["id"]][k]), (c["id"], k)
    return "layout verified against r_out.json"


def regen_z(c, N, P, NT):
    """z (training) and zn (test) exactly as cases.make_case draws them, so the clipping depth lo - zn is recoverable."""
    g = np.random.default_rng([c["seed"], int(c["rho"] * 10), 7])
    X = g.standard_normal((N, P)); Xn = g.standard_normal((NT, P))
    w = np.array([1.0, -0.7, 0.4])
    z = cs._lin(X, w) + 0.3 * g.standard_normal(N)
    zn = cs._lin(Xn, w) + 0.3 * g.standard_normal(NT)
    assert np.array_equal(X, np.asarray(c["X"])) and np.array_equal(Xn, np.asarray(c["Xnew"]))
    return z, zn


def klass(v, ck):
    return "0" if v <= TOLB else ("bound" if v >= ck - TOLB else "free")


def q(a, ps=(0, 25, 50, 75, 100)):
    return "/".join(f"{np.percentile(a, p):.4g}" for p in ps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs-dir", required=True)
    ap.add_argument("--env", action="append", required=True, help="NAME=DIR (diag.json, py_out.npz, r_out.bin)")
    a = ap.parse_args()
    inp, C = load_inputs(Path(a.inputs_dir))
    H = inp["hyper"]; N, P, NT = H["N"], H["p"], H["ntest"]
    order = [{"id": e["id"], "model": e["model"]} for e in inp["cases"]]
    spec = ag.spec_of("rbf", sigma=H["sigma"])

    envs = {}
    for s in a.env:
        name, d = s.split("=", 1); d = Path(d)
        dj = json.loads((d / "diag.json").read_text())
        R = load_r_bin(d / "r_out.bin", order, H)
        envs[name] = dict(R=R, PY=np.load(d / "py_out.npz"), row={r["id"]: r for r in dj["cases"]}, note=check_layout(d, R, order),
                          cap=dj.get("max_iter"))
        print(f"env {name}: {envs[name]['note']}; inputs_bin_sha {dj['inputs_bin_sha256'][:8]}; r_out sha {dj['r_out_bin_sha256'][:8]}")

    # the 29: RBF MAPE converged on both sides in EVERY env given
    ids = [i for i, c in C.items() if c["model"] == "mape" and c["kernel"] == "rbf"]
    conv = [i for i in ids if all(e["row"][i]["converged_R"] and e["row"][i]["converged_py"] for e in envs.values())]
    print(f"\nRBF MAPE cases: {len(ids)};  converged on both sides in every env: {len(conv)}  (dropped: {sorted(set(ids) - set(conv))})")

    # ---------------- static covariates ----------------
    S = {}
    for i in conv:
        c = C[i]; X, y, Xn, yn = c["X"], c["y"], c["Xnew"], c["ynew"]
        a_ = c["a"]
        raw = kernel_matrix(spec, X) if a_ is None else sym_kernel_matrix(spec, X, a_)
        Om = prepare_omega_m1(raw) if a_ is None else prepare_omega_m2(raw)[0]
        Om = np.asarray(Om)
        ev = np.linalg.eigvalsh(Om)
        d_ = np.sqrt(np.diag(Om)); corr = Om / np.outer(d_, d_); np.fill_diagonal(corr, -np.inf)
        D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)); np.fill_diagonal(D, np.inf)
        z, zn = regen_z(c, N, P, NT)
        ys, yns = np.sort(y), np.sort(yn)
        floor = ys[0] * (1 + 1e-12)
        kn = int(np.argmin(yn))
        dmin_test = np.sqrt(((Xn[:, None, :] - X[None, :, :]) ** 2).sum(-1)).min(1)       # test point -> nearest training X
        Ck = 100.0 * H["C"] / y
        r = psvr.smo_fit(np.asfortranarray(Om), y, C=H["C"], eps=H["eps"], tol=H["tol"], max_iter=1_000_000, n_check=-1, n_freeze=5,
                         block_k4_enabled=True, alpha_couple=0.5, trace=False)
        S[i] = dict(rho=c["rho"], y_min=ys[0], y_ratio12=ys[0] / ys[1], yn_min=yns[0], yn_ratio12=yns[0] / yns[1],
                    yn_over_floor=yns[0] / ys[0], n_test_floor=int((yn <= floor).sum()), n_test_clipped=int((zn < z.min()).sum()),
                    depth_argmin_yn=float(z.min() - zn[kn]), dist_argmin_yn=float(dmin_test[kn] / H["sigma"]),
                    dist_median_test=float(np.median(dmin_test) / H["sigma"]), k_argmin_yn=kn,
                    ev_min=float(ev[0]), kappa=float(ev[-1] / ev[0]), max_offdiag_corr=float(corr.max()),
                    min_pair_dist_sigma=float(D.min() / H["sigma"]),
                    iter_py=int(r["iterations"]), k2_fallbacks=int(r["k2_fallbacks"]), joint_updates=int(r["joint_updates"]),
                    n_bound=int((r["alpha"] >= Ck - TOLB).sum() + (r["alpha_star"] >= Ck - TOLB).sum()),
                    n_free=int(((r["alpha"] > TOLB) & (r["alpha"] < Ck - TOLB)).sum() + ((r["alpha_star"] > TOLB) & (r["alpha_star"] < Ck - TOLB)).sum()),
                    n_sv=int(((r["alpha"] > TOLB) | (r["alpha_star"] > TOLB)).sum()))
        S[i]["fallback_rate"] = S[i]["k2_fallbacks"] / max(1, S[i]["k2_fallbacks"] + S[i]["joint_updates"])
        ref_iter = envs[next(iter(envs))]["row"][i]["iter_py"]
        S[i]["_py_iter_match"] = (S[i]["iter_py"] == ref_iter)

    print(f"\nPython SMO rerun reproduces iter_py in all {sum(v['_py_iter_match'] for v in S.values())}/{len(S)} cases")
    cov = ["y_min", "y_ratio12", "yn_min", "yn_over_floor", "yn_ratio12", "n_test_floor", "n_test_clipped", "depth_argmin_yn", "dist_argmin_yn",
           "dist_median_test", "ev_min", "kappa", "max_offdiag_corr", "min_pair_dist_sigma", "iter_py", "n_bound", "n_free", "n_sv",
           "k2_fallbacks", "fallback_rate"]
    f47 = S[FOCUS]
    grp = [i for i in conv if C[i]["rho"] == 4900.0]
    print(f"\n=== static covariates: min/25/50/75/max over the {len(conv)} converged RBF cases; the focus case's value and rank (1 = smallest) "
          f"among all {len(conv)} and among the {len(grp)} rho 4900 cases ===")
    print(f"{'covariate':22s} {'all 29: min/q25/med/q75/max':44s} {'focus':>11s} {'rank/29':>8s} {'rho4900 values (focus marked *)'}")
    for k in cov:
        v = np.array([S[i][k] for i in conv]); fv = f47[k]
        rank = int((v < fv).sum()) + 1
        g = "  ".join(("*" if i == FOCUS else "") + f"{S[i][k]:.4g}" for i in sorted(grp))
        print(f"{k:22s} {q(v):44s} {fv:11.4g} {rank:8d}   {g}")
    print("  rho4900 order:", sorted(grp))

    # ---------------- per (case, env) argmax ----------------
    print("\n=== per (case, env): rows with iter_R != iter_py (diverged). d == 0 rows are excluded from the argmax analysis ===")
    rows = []
    for en, e in envs.items():
        for i in conv:
            c = C[i]; rr = e["row"][i]
            if rr["iter_R"] == rr["iter_py"]:
                continue
            R = e["R"][i]; k_pred = None
            py = {k: e["PY"][f"{i}|{k}"] for k in ("alpha", "alpha_star", "fitted", "pred", "b")}
            y, yn = c["y"], c["ynew"]
            rp = np.abs(py["pred"] - R["pred"]) / yn; rf = np.abs(py["fitted"] - R["fitted"]) / y
            kp, kf = int(np.argmax(rp)), int(np.argmax(rf))
            Ck = 100.0 * H["C"] / y
            rows.append(dict(env=en, id=i, rho=c["rho"], d=rr["iter_R"] - rr["iter_py"], use=rr["use"], spread_pred=float(rp.max()),
                             spread_fit=float(rf.max()), use_by=("pred" if rp.max() >= rf.max() else "fit"),
                             kp=kp, yn_at_kp=float(yn[kp]), yn_rank=int((yn < yn[kp]).sum()) + 1, kp_is_min=bool(yn[kp] <= yn.min() * (1 + 1e-12)),
                             absdf_at_kp=float(abs(py["pred"][kp] - R["pred"][kp])), maxabsdf=float(np.abs(py["pred"] - R["pred"]).max()),
                             kf=kf, y_at_kf=float(y[kf]), kf_is_min=bool(y[kf] <= y.min() * (1 + 1e-12)),
                             kf_py=(klass(py["alpha"][kf], Ck[kf]), klass(py["alpha_star"][kf], Ck[kf])),
                             kf_R=(klass(R["alpha"][kf], Ck[kf]), klass(R["alpha_star"][kf], Ck[kf])),
                             kp_dist=float(np.sqrt(((c["Xnew"][kp] - c["X"]) ** 2).sum(1)).min() / H["sigma"]),
                             kp_floor=bool(yn[kp] <= c["y"].min() * (1 + 1e-12))))
    print(f"{'env':26s} {'case':26s} {'d':>7s} {'use':>7s} {'by':>4s} {'kp':>3s} {'yn@kp':>8s} {'rk':>3s} {'min?':>5s} {'|df|@kp':>9s} {'dist':>5s} {'kf':>3s} {'min?':>5s} {'kf py a/a*':>11s} {'kf R a/a*':>11s}")
    for r in rows:
        if r["rho"] < 100:
            continue
        print(f"{r['env']:26s} {r['id']:26s} {r['d']:7d} {r['use'] if r['use'] is not None else float('nan'):7.3g} {r['use_by']:>4s} {r['kp']:3d} {r['yn_at_kp']:8.4f} {r['yn_rank']:3d} "
              f"{str(r['kp_is_min']):>5s} {r['absdf_at_kp']:9.3g} {r['kp_dist']:5.2f} {r['kf']:3d} {str(r['kf_is_min']):>5s} {'/'.join(r['kf_py']):>11s} {'/'.join(r['kf_R']):>11s}")

    big = [r for r in rows if r["rho"] >= 100]
    print(f"\ndiverged rows with rho >= 100: {len(big)};  use set by spread_pred: {sum(r['use_by']=='pred' for r in big)};  "
          f"argmax test point is argmin(ynew) (incl. ties at the floor): {sum(r['kp_is_min'] for r in big)};  "
          f"argmax test point sits at the y floor: {sum(r['kp_floor'] for r in big)};  argmax train sample is argmin(y): {sum(r['kf_is_min'] for r in big)}")
    r49 = [r for r in rows if r["rho"] == 4900.0]
    print(f"rho 4900 diverged rows: {len(r49)};  argmax test = argmin(ynew): {sum(r['kp_is_min'] for r in r49)};  argmax train = argmin(y): {sum(r['kf_is_min'] for r in r49)}")
    for i in sorted({r["id"] for r in r49}):
        sub = [r for r in r49 if r["id"] == i]
        print(f"  {i:26s} rows {len(sub):2d}  kp set {sorted({r['kp'] for r in sub})}  kf set {sorted({r['kf'] for r in sub})}  "
              f"use median {np.median([r['use'] for r in sub]):.3g}  yn@kp median {np.median([r['yn_at_kp'] for r in sub]):.4f}  "
              f"|df|@kp median {np.median([r['absdf_at_kp'] for r in sub]):.3g}  maxabs|df| median {np.median([r['maxabsdf'] for r in sub]):.3g}")
    # decomposition of the ratio focus / others
    fo = [r for r in r49 if r["id"] == FOCUS]; ot = [r for r in r49 if r["id"] != FOCUS]
    if fo and ot:
        mf = lambda rs, k: float(np.median([r[k] for r in rs]))
        print("\ndecomposition at rho 4900 (medians over diverged rows in these envs): spread_pred = |df|@kp / yn@kp")
        for lab, rs in (("focus", fo), ("others", ot)):
            print(f"  {lab:7s} n={len(rs):2d}  spread_pred {mf(rs,'spread_pred'):.4g}  |df|@kp {mf(rs,'absdf_at_kp'):.4g}  yn@kp {mf(rs,'yn_at_kp'):.4g}  max|df| {mf(rs,'maxabsdf'):.4g}")
        rt = mf(fo, "spread_pred") / mf(ot, "spread_pred"); rd = mf(fo, "absdf_at_kp") / mf(ot, "absdf_at_kp"); ry = mf(ot, "yn_at_kp") / mf(fo, "yn_at_kp")
        print(f"  ratio of medians: spread {rt:.3g} = |df| factor {rd:.3g} x 1/yn factor {ry:.3g}  (product of the two medians' ratios {rd*ry:.3g}; medians do not multiply exactly)")
        print(f"  log shares: |df| {np.log(rd)/np.log(rt):.2f}, 1/yn {np.log(ry)/np.log(rt):.2f}")
    # the grouping that matters: the DATA (seed), not the model. none/even/odd of one seed share X, y, Xnew, ynew exactly.
    print("\ndiverged rows by DATA (rho 4900), medians; n_test_floor = test points clipped to the y floor 1/sqrt(rho):")
    for sd in (0, 1):
        rs = [r for r in r49 if C[r["id"]]["seed"] == sd]
        if rs:
            print(f"  seed {sd}: n_test_floor {S[rs[0]['id']]['n_test_floor']}  rows {len(rs)}  cases {sorted({r['id'] for r in rs})}\n"
                  f"          use median {np.median([r['use'] for r in rs]):.3g} (min {min(r['use'] for r in rs):.3g}, max {max(r['use'] for r in rs):.3g});  "
                  f"yn@kp median {np.median([r['yn_at_kp'] for r in rs]):.4f};  |df|@kp median {np.median([r['absdf_at_kp'] for r in rs]):.3g};  "
                  f"argmax test at the floor: {sum(r['kp_floor'] for r in rs)}/{len(rs)}")
    print("\ncases with n_test_floor > 0 (of the 29), and their diverged rows' use (any rho):")
    for i in conv:
        if S[i]["n_test_floor"] > 0:
            us = [r["use"] for r in rows if r["id"] == i and r["use"] is not None]
            print(f"  {i:26s} rho {S[i]['rho']:<7g} n_test_floor {S[i]['n_test_floor']}  diverged rows {len(us)}  use {sorted(round(u,3) for u in us)}")
    hi = [r for r in rows if r["rho"] >= 100 and r["use"] is not None]
    a1 = [r["use"] for r in hi if S[r["id"]]["n_test_floor"] > 0]; a0 = [r["use"] for r in hi if S[r["id"]]["n_test_floor"] == 0]
    print(f"diverged rows rho >= 100: with floor-clipped test points n={len(a1)} median use {np.median(a1):.3g} max {max(a1):.3g};  without n={len(a0)} median {np.median(a0):.3g} max {max(a0):.3g}")
    # the focus case's per-env same-k check
    print("\nfocus case, per env: kp, kf, d")
    for r in rows:
        if r["id"] == FOCUS:
            print(f"  {r['env']:26s} d {r['d']:7d} use {r['use']:.4g} by {r['use_by']}  kp {r['kp']} (yn {r['yn_at_kp']:.5f}, rank {r['yn_rank']})  kf {r['kf']} (y {r['y_at_kf']:.5f}) kf py {r['kf_py']} R {r['kf_R']}")
    print(f"focus: argmin(ynew) index {f47['k_argmin_yn']}")
    # per-env spread of d==0 rows for the focus case, for reference
    print("\nfocus case, all envs incl. d == 0 (for reference; argmax of a d == 0 row is arithmetic noise):")
    for en, e in envs.items():
        rr = e["row"][FOCUS]; print(f"  {en:26s} iter R/py {rr['iter_R']}/{rr['iter_py']}  spread_pred {rr['spread_pred']:.3g}  use {rr['use']:.4g}")


if __name__ == "__main__":
    main()
