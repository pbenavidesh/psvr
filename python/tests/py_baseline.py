"""The committed PYTHON baseline of the 180 cross-implementation cases (PSVR_STATUS.md 22.2.2, option W1).

WHAT THIS ASSERTS, AND WHAT IT DOES NOT. It asserts that the Python port still produces the bits it produced when the
baseline was written: a REGRESSION question ("did the port change?"). It says nothing about whether Python is right
or agrees with R: that is the GUARANTEE question, answered by tests/test_cross_fixture.py and crossimpl/run.py
(G1 certificates, the G2 training-fit envelope), and for held-out predictions under Models 1-2 it is not bounded at
all. `spread_pred` (R versus Python, held-out) stays REPORTED there; it is not what is asserted here.

Per case it holds Python's own outputs: alpha, alpha* (Models 1-2), b, the convergence flag, the iteration count, and
the fitted (training) and held-out predictions, produced by `agreement.fit_predict` (the functional layer; the
estimators are asserted bit-identical to it in test_estimator_parity.py, so they need no baseline of their own).

TIER (the strict/loose convention of PSVR_STATUS.md 2.11, adapted: an opt-in strict tier, nothing invented below it).
  * STRICT, bit-identity, on x86-64 Linux with AVX2+FMA, with the computation run in a child interpreter pinned to
    OPENBLAS_CORETYPE=Haswell and OPENBLAS_NUM_THREADS=1. The pin is not decoration. Measured (PSVR_STATUS.md 22.2.2):
      - the SMO channel (Models 1-2: alpha, alpha*, b, iterations, converged) is bit-identical in every environment
        tried, forced Haswell / Zen / Nehalem and the floor env's DEFAULT core (Prescott), floor and current numpy;
      - the BLAS channel (Models 1-2 `fitted`/`pred`, all of Models 3-4) goes through numpy `@` and LAPACK and is NOT:
        70-90 of 90 cases differ between Haswell and either Nehalem or the floor env's default (Prescott: OpenBLAS
        0.3.21/0.3.23 does not recognise a Raptor Lake CPU). Pinned to Haswell it is bit-identical between numpy
        1.26.4/scipy 1.11.4 and numpy 2.5.5/scipy 1.18.1, and Zen resolves to the same bits as Haswell.
    Unpinned, "bit-reproducible on x86-64 Linux" would be true of the solver and false of half of what is stored.
  * OFF THAT TIER (arm64, Windows/MSVC, macOS, an x86-64 host without AVX2/FMA): the comparison SKIPS, loudly, with its
    reason. It does not fall back to a tolerance, because none has been measured there and an SMO trajectory is not a
    bounded function of the kernel matrix (conftest.py policy; PHASE1_DRIFT.md section 5): a number chosen to make
    the first foreign run pass is the failure mode PSVR_STATUS.md 5 forbids. The G1/G2 gates in test_cross_fixture.py
    still run there. The first run on such a platform is the measurement that would justify a loose tier.

REGENERATION is explicit, by hand, never automatic: `python crossimpl/write_py_baseline.py` (see its docstring).
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FX = HERE / "fixtures"
STEM = "psvr_py_baseline"

PIN_ENV = {"OPENBLAS_CORETYPE": "Haswell", "OPENBLAS_NUM_THREADS": "1"}
# Components held per model, and which channel each belongs to (see the module docstring).
FLOAT_COMPONENTS = {"mape": ("alpha", "alpha_star", "fitted", "pred"), "rmspe": ("alpha", "fitted", "pred")}
SCALAR_COMPONENTS = ("b",)                       # one binary64
EXACT_COMPONENTS = ("converged", "iterations")   # JSON bool / int
SMO_CHANNEL = ("alpha", "alpha_star", "b", "converged", "iterations")   # Models 1-2 only; no BLAS in the path


# ------------------------------------------------------------------------------------------ the committed inputs --
def load_cross_inputs():
    """The 180 cases from the COMMITTED cross fixture inputs (the bytes crossimpl/check_fixture.py pins to
    crossimpl/cases.py), so this module needs neither R nor crossimpl."""
    meta = json.loads((FX / "psvr_fixtures_cross.json").read_text())
    buf = np.fromfile(FX / "psvr_fixtures_cross.in.bin", "<f8")

    def arr(e):
        n = int(np.prod(e["shape"]))
        m = buf[e["offset"] // 8: e["offset"] // 8 + n]
        return np.asfortranarray(m.reshape(e["shape"], order="F")) if len(e["shape"]) > 1 else m.copy()

    cases = [dict(id=c["id"], model=c["model"], a=c["a"], kernel=c["kernel"], rho=c["rho"], seed=c["seed"],
                  **{k: arr(c[k]) for k in ("X", "y", "Xnew", "ynew")}) for c in meta["inputs"]["cases"]]
    return cases, meta["inputs"]["hyper"], meta["provenance"]


def compute_all():
    """Fit the 180 cases through the functional layer, in THIS interpreter. Returns {id: {component: value}}."""
    import agreement as ag
    cases, h, _ = load_cross_inputs()
    out = {}
    for c in cases:
        spec = ag.spec_of(c["kernel"], h["sigma"], h["degree"], h["coef0"])
        r = ag.fit_predict(c["model"], spec, c["X"], c["y"], c["Xnew"], c["a"], C=h["C"], eps=h["eps"], tol=h["tol"],
                           max_iter=h["max_iter"], gamma=h["gamma"])
        e = {k: np.ascontiguousarray(r[k], dtype=np.float64) for k in FLOAT_COMPONENTS[c["model"]]}
        e["b"] = float(r["b"]); e["converged"] = bool(r["converged"]); e["iterations"] = int(r["iterations"])
        out[c["id"]] = e
    return out


def blas_info():
    """The BLAS libraries actually loaded by this interpreter (threadpoolctl), as (api, core, version)."""
    from threadpoolctl import threadpool_info
    return sorted((d["internal_api"], d.get("architecture"), d.get("version")) for d in threadpool_info()
                  if d["internal_api"] == "openblas")


def save_outputs(outputs, path: Path):
    """Serialise compute_all() output: <path>.bin (raw <f8, back to back) + <path>.json (manifest)."""
    buf, off, man = bytearray(), 0, {}
    for cid, e in outputs.items():
        ent = {"converged": e["converged"], "iterations": e["iterations"]}
        for k in FLOAT_COMPONENTS["mape" if "alpha_star" in e else "rmspe"] + SCALAR_COMPONENTS:
            v = np.atleast_1d(np.asarray(e[k], dtype="<f8"))
            ent[k] = {"offset": off, "n": int(v.size)}
            buf += v.tobytes(); off += v.nbytes
        man[cid] = ent
    Path(str(path) + ".bin").write_bytes(bytes(buf))
    Path(str(path) + ".json").write_text(json.dumps(dict(cases=man, blas=blas_info()), indent=0))


def load_outputs(path: Path):
    """Inverse of save_outputs. Returns ({id: {component: value}}, manifest dict)."""
    meta = json.loads(Path(str(path) + ".json").read_text())
    buf = np.fromfile(str(path) + ".bin", "<f8")
    out = {}
    for cid, ent in meta["cases"].items():
        e = {"converged": ent["converged"], "iterations": ent["iterations"]}
        for k, v in ent.items():
            if isinstance(v, dict):
                x = buf[v["offset"] // 8: v["offset"] // 8 + v["n"]].copy()
                e[k] = float(x[0]) if k == "b" else x
        out[cid] = e
    return out, meta


# --------------------------------------------------------------------------------------------- the comparison --
def _bits(v):
    return np.atleast_1d(np.ascontiguousarray(v, dtype=np.float64)).view(np.int64)


def differing(got: dict, want: dict) -> dict:
    """{component: n_entries_differing_in_bits} for every component of one case that is not bit-identical.
    Empty dict = bit-identical in all of them. A component missing on either side counts as differing."""
    bad = {}
    for k in set(got) | set(want):
        if k not in got or k not in want:
            bad[k] = -1
        elif k in EXACT_COMPONENTS:
            if got[k] != want[k]:
                bad[k] = 1
        else:
            a, b = _bits(got[k]), _bits(want[k])
            n = int(np.sum(a != b)) if a.shape == b.shape else -1
            if n:
                bad[k] = n
    return bad


# ---------------------------------------------------------------------------------------------------- the tier --
def tier():
    """('strict', None) where the baseline can be asserted bit for bit, else ('off', reason)."""
    if platform.system() != "Linux" or platform.machine().lower() not in ("x86_64", "amd64"):
        return "off", (f"{platform.system()} {platform.machine()}: the baseline is bit-identity on x86-64 Linux with a "
                       f"Haswell-pinned BLAS; no loose tier is defined for other platforms because none has been measured "
                       f"there (PSVR_STATUS.md 22.2.2). G1/G2 still run in test_cross_fixture.py")
    flags = set()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("flags"):
                flags = set(line.split(":", 1)[1].split()); break
    except OSError:
        pass
    if not {"avx2", "fma"} <= flags:
        return "off", "this x86-64 CPU lacks AVX2/FMA, so the Haswell BLAS kernel the baseline pins cannot be forced"
    return "strict", None


def run_pinned(workdir: Path) -> tuple[dict, dict]:
    """Compute the 180 cases in a CHILD interpreter pinned to PIN_ENV and return (outputs, manifest-with-blas).
    The child is this file run as a script, so it shares no BLAS state with the caller."""
    env = {**os.environ, **PIN_ENV}
    p = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--compute", str(workdir / "out")],
                       env=env, capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(f"pinned child failed (exit {p.returncode}):\n{p.stderr[-2000:]}")
    return load_outputs(workdir / "out")


if __name__ == "__main__":      # the pinned child: python py_baseline.py --compute <path-without-extension>
    if len(sys.argv) == 3 and sys.argv[1] == "--compute":
        sys.path.insert(0, str(HERE))
        save_outputs(compute_all(), Path(sys.argv[2]))
    else:
        sys.exit("usage: py_baseline.py --compute <path>   (internal; regenerate with crossimpl/write_py_baseline.py)")
