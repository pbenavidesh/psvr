#!/usr/bin/env python
"""DIAGNOSTIC (PSVR_STATUS.md section 24). Not a gate; touches no shipped file; asserts nothing and exits 0 on judged
violations (they are DATA here).

Question: which factor moves `use` for mape-none-rbf-rho4900-s1 on the OpenBLAS runner: (a) the section 21.2
regeneration of cases.py (y moved <= 4.4e-15 relative), or (b) the BLAS (and inside (b): R's dgemv, or Python's)?

    python crossimpl/diag_envelope.py --work DIR --inputs current
    python crossimpl/diag_envelope.py --work DIR --inputs-bin PATH --inputs-json PATH

It does what run.py does (same imports, same `fit_r.R`, the SAME `agreement.judge_case`, functional path), but
  * takes the inputs from `inputs.bin` in every mode (current: cases.py writes it; else the given files are copied in),
    so R and Python fit the same bytes and the pre-regeneration inputs need no cases.py;
  * records, per case, what the gate does not print: iteration counts on both sides, convergence on both sides,
    and a SHA-256 of the Python solution and of the R solution;
  * records a platform block and the SHA-256 of inputs.bin and r_out.bin.
The two hashes are the instrument that separates the sides (OPENBLAS_CORETYPE moves R's BLAS and numpy's together, so
`use` alone cannot): r_out.bin moving at fixed inputs = R moves; r_out.bin held while py_sha / use move = Python moves.

--inputs-json accepts either a bare inputs.json or a committed fixture json (psvr_fixtures_cross.json: its "inputs"
block is what is written as inputs.json).
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import platform as _platform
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
import run as gate  # noqa: E402  (load_r: parses r_out.* exactly as the gate does)

FOCUS_ID = "mape-none-rbf-rho4900-s1"
FOCUS_RHO, FOCUS_KERNEL = 4900.0, "rbf"


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _sh(cmd: str):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=60).stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def _clean(v):
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if isinstance(v, (np.floating,)):
        return _clean(float(v))
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def load_cases(work: Path):
    """Cases from work/inputs.{json,bin} (the bytes R reads). Same dict shape as cases.make_case."""
    inp = json.loads((work / "inputs.json").read_text())
    buf = np.fromfile(work / "inputs.bin", dtype="<f8")
    out = []
    for e in inp["cases"]:
        c = {k: e[k] for k in ("id", "model", "a", "kernel", "rho", "seed")}
        for k in ("X", "y", "Xnew", "ynew"):
            o, shp = e[k]["offset"] // 8, e[k]["shape"]
            n = int(np.prod(shp))
            a = buf[o:o + n].copy()
            c[k] = np.asfortranarray(a.reshape(shp, order="F")) if len(shp) > 1 else a
        out.append(c)
    return inp, out


def platform_block(work: Path, prov: dict) -> dict:
    cpu = _sh("lscpu | sed -n 's/^Model name: *//p'")
    flags = _sh("lscpu | sed -n 's/^Flags: *//p'") or ""
    # Which BLAS/LAPACK libs THIS python process actually loaded (numpy, scipy, psvr's extension), and what OpenBLAS
    # dispatched to (threadpoolctl `architecture` is the kernel in use: it shows whether OPENBLAS_CORETYPE took effect).
    maps = set()
    try:
        for ln in Path("/proc/self/maps").read_text().splitlines():
            p = ln.split()[-1]
            if any(t in p.lower() for t in ("blas", "lapack")):
                maps.add(os.path.realpath(p))
    except OSError:
        pass
    pool = None
    try:
        from threadpoolctl import threadpool_info
        pool = [dict(internal_api=i.get("internal_api"), version=i.get("version"), architecture=i.get("architecture"),
                     threading_layer=i.get("threading_layer"), num_threads=i.get("num_threads"),
                     filepath=i.get("filepath")) for i in threadpool_info()]
    except Exception as ex:  # noqa: BLE001
        pool = f"unavailable: {ex!r}"
    # R's BLAS: the library R was linked to, and (if OpenBLAS) the core it would dispatch to under THIS environment.
    r_blas = prov.get("blas")
    r_core = None
    if r_blas:
        try:
            lib = ctypes.CDLL(os.path.realpath(r_blas))
            lib.openblas_get_corename.restype = ctypes.c_char_p
            r_core = lib.openblas_get_corename().decode()
            lib.openblas_get_config.restype = ctypes.c_char_p
            r_core += " | " + lib.openblas_get_config().decode()
        except Exception:  # noqa: BLE001
            r_core = "not OpenBLAS (no openblas_get_corename)"
    import psvr as py_psvr
    try:
        py_psvr_ver = py_psvr.__version__
    except AttributeError:
        py_psvr_ver = None
    return dict(
        cpu_model=cpu, avx512="avx512f" in flags.split(), avx2="avx2" in flags.split(), fma="fma" in flags.split(),
        nproc=os.cpu_count(), kernel=_platform.release(), machine=_platform.machine(),
        glibc=_sh("ldd --version | head -1"), glibc_py=" ".join(_platform.libc_ver()),
        OPENBLAS_CORETYPE=os.environ.get("OPENBLAS_CORETYPE", "<unset>"),
        OPENBLAS_NUM_THREADS=os.environ.get("OPENBLAS_NUM_THREADS", "<unset>"),
        OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS", "<unset>"),
        r_version=prov.get("r_version"), r_blas_path=r_blas, r_blas_realpath=os.path.realpath(r_blas) if r_blas else None,
        r_lapack_path=prov.get("lapack"), r_blas_core_under_this_env=r_core,
        r_blas_deb=_sh("dpkg-query -W -f='${Package} ${Version}' libopenblas0-pthread 2>/dev/null || "
                       "dpkg-query -W -f='${Package} ${Version}' libopenblas0 2>/dev/null"),
        python=sys.version.split()[0], numpy_version=np.__version__,
        numpy_blas=_numpy_blas(), python_blas_libs_loaded=sorted(maps), threadpoolctl=pool,
        psvr_r_version=prov.get("psvr_version"), psvr_r_git_sha=prov.get("psvr_git_sha"),
        psvr_py_version=py_psvr_ver, psvr_py_file=getattr(py_psvr, "__file__", None),
        git_sha=_sh(f"git -C '{ROOT}' rev-parse --short HEAD"), git_dirty=bool(_sh(f"git -C '{ROOT}' status --porcelain crossimpl python/src R src")),
    )


def _numpy_blas():
    try:
        d = np.show_config(mode="dicts")
        b = d["Build Dependencies"]["blas"]
        return dict(name=b.get("name"), version=b.get("version"), openblas_config=b.get("openblas configuration"))
    except Exception as ex:  # noqa: BLE001
        return f"unavailable: {ex!r}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--inputs", choices=["current"], help="generate inputs from the current cases.py")
    g.add_argument("--inputs-bin", help="copy these inputs.bin bytes into the work dir (needs --inputs-json)")
    ap.add_argument("--inputs-json", help="the metadata that goes with --inputs-bin (bare inputs.json or fixture json)")
    ap.add_argument("--label", default=None, help="free text recorded in diag.json (e.g. the matrix cell)")
    ap.add_argument("--max-iter", type=int, default=None,
                    help="override hyper.max_iter (default: whatever the inputs say, 1e6 for cases.py). Rewritten in the WORK "
                         "dir's inputs.json after it is written/copied, which is where both fit_r.R and judge_case read it; "
                         "inputs.bin and cases.py are untouched (round 4, PSVR_STATUS.md section 24)")
    a = ap.parse_args()
    if a.inputs_bin and not a.inputs_json:
        ap.error("--inputs-bin needs --inputs-json")
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    if a.inputs == "current":
        cs.write_inputs(cs.all_cases(), work)
        source = "current cases.py"
    else:
        shutil.copyfile(a.inputs_bin, work / "inputs.bin")
        meta = json.loads(Path(a.inputs_json).read_text())
        (work / "inputs.json").write_text(json.dumps(meta["inputs"] if "inputs" in meta else meta))
        source = f"copied: {a.inputs_bin} + {a.inputs_json}"
    if a.max_iter is not None:
        if a.max_iter < 1:
            ap.error("--max-iter must be >= 1")
        _inp = json.loads((work / "inputs.json").read_text())
        _inp["hyper"]["max_iter"] = int(a.max_iter)
        (work / "inputs.json").write_text(json.dumps(_inp))
        source += f"; hyper.max_iter overridden to {a.max_iter}"
    if shutil.which("Rscript") is None:
        sys.exit("FAIL: Rscript not found.")
    p = subprocess.run(["Rscript", str(Path(__file__).parent / "fit_r.R"), str(work)], capture_output=True, text=True)
    sys.stdout.write(p.stdout); sys.stderr.write(p.stderr)
    if p.returncode:
        sys.exit("FAIL: the R side did not run (is psvr HEAD installed, with jsonlite?)")

    inp, cases = load_cases(work)
    prov, R = gate.load_r(work)

    # Record the Python fit's iteration count and a hash of its solution WITHOUT changing the judging: wrap the
    # function judge_case already calls (looked up as a module global at call time) and return its result untouched.
    seen = {}
    orig = ag.fit_predict

    dump = {}                                  # per-case Python outputs, saved as py_out.npz for diag_compare.py

    def recording(model, spec, X, y, Xnew, a_=None, **kw):
        r = orig(model, spec, X, y, Xnew, a_, **kw)
        comp = {k: np.ascontiguousarray(r[k], dtype="<f8") for k in ("alpha", "alpha_star", "fitted", "pred") if k in r}
        comp["b"] = np.array([r["b"]], dtype="<f8")
        comp["omega"] = np.ascontiguousarray(r["Omega"] if "Omega" in r else r["A"], dtype="<f8")   # M1/M2: prepared Omega; M3/M4: bordered A
        h = hashlib.sha256()
        for k in ("alpha", "alpha_star", "pred", "b"):
            if k in comp:
                h.update(comp[k].tobytes())
        seen["last"] = dict(iterations=int(r["iterations"]), py_sha=h.hexdigest(),
                            py_sha_parts={k: hashlib.sha256(v.tobytes()).hexdigest()[:16] for k, v in comp.items()})
        dump["last"] = comp
        return r

    ag.fit_predict = recording
    rows, fails = [], []
    for c in cases:
        row, f = ag.judge_case(c, R[c["id"]], inp["hyper"], path="functional")
        ref = R[c["id"]]
        hr = hashlib.sha256()
        for k in ("fitted", "pred", "b", "alpha", "alpha_star"):
            if k in ref:
                hr.update(np.ascontiguousarray(ref[k], dtype="<f8").tobytes())
        rows.append(dict(
            id=c["id"], model=c["model"], a=c["a"], rho=c["rho"], kernel=c["kernel"], seed=c["seed"],
            use=_clean(row["use"]), envelope=_clean(row.get("envelope")), spread_pred=_clean(row["spread_pred"]),
            spread_fit=_clean(row["spread_fit"]), tier=row["tier"],
            iter_R=int(ref["iterations"]), iter_py=seen["last"]["iterations"],
            converged_R=bool(row["conv_R"]), converged_py=bool(row["conv_py"]),
            py_sha=seen["last"]["py_sha"], py_sha_parts=seen["last"]["py_sha_parts"], r_sha=hr.hexdigest()))
        for k, v in dump["last"].items():
            if k != "omega":                      # omega is N x N per case (~7 MB total x 180): hash only
                dump[f"{c['id']}|{k}"] = v
        fails += [(c["id"], *x[1:]) for x in f]
    ag.fit_predict = orig
    dump.pop("last", None)
    np.savez(work / "py_out.npz", **dump)

    # The group the question is about: MAPE, rbf, rho_y = 4900 (3 sym variants x 2 seeds), converged on both sides.
    def grp(rho, kern):
        return [r for r in rows if r["model"] == "mape" and r["rho"] == rho and r["kernel"] == kern]
    g4900 = grp(FOCUS_RHO, FOCUS_KERNEL)
    uses = [r["use"] for r in g4900 if r["use"] is not None]
    focus = next((r for r in rows if r["id"] == FOCUS_ID), None)
    summary = dict(
        focus_id=FOCUS_ID, focus_use=focus["use"] if focus else None,
        group_rbf_rho4900_n=len(g4900), group_rbf_rho4900_n_with_use=len(uses),
        group_rbf_rho4900_max_use=max(uses) if uses else None,
        group_rbf_rho4900_max_use_id=max((r for r in g4900 if r["use"] is not None), key=lambda r: r["use"])["id"] if uses else None,
        n_cases=len(rows), n_violations=len(fails),
        n_use_gt_1=sum(1 for r in rows if r["use"] is not None and r["model"] == "mape" and r["use"] > 1),
        max_ls_use=max((r["use"] for r in rows if r["model"] == "rmspe"), default=None),
        max_mape_use=max((r["use"] for r in rows if r["model"] == "mape" and r["use"] is not None), default=None))

    out = dict(
        label=a.label, inputs_source=source, max_iter=int(inp["hyper"]["max_iter"]),
        inputs_bin_sha256=sha256(work / "inputs.bin"), r_out_bin_sha256=sha256(work / "r_out.bin"),
        platform=platform_block(work, prov), summary=summary,
        violations=[[str(x) for x in f] for f in fails], cases=rows)
    (work / "diag.json").write_text(json.dumps(out, indent=1, allow_nan=False))
    print(f"inputs.bin sha256 {out['inputs_bin_sha256']}\nr_out.bin  sha256 {out['r_out_bin_sha256']}")
    print(f"{FOCUS_ID}: use={summary['focus_use']}   rbf rho4900 group max use={summary['group_rbf_rho4900_max_use']} "
          f"({summary['group_rbf_rho4900_max_use_id']});  MAPE use>1: {summary['n_use_gt_1']};  violations: {len(fails)}")
    print(f"wrote {work / 'diag.json'}")


if __name__ == "__main__":
    main()
