"""The committed PYTHON baseline of the 180 cross-implementation cases (PSVR_STATUS.md 22.2.2, option W1).

WHAT THIS ASSERTS, AND WHAT IT DOES NOT. It asserts that the Python port still produces the bits it produced when the
baseline was written: a REGRESSION question ("did the port change?"). It says nothing about whether Python is right
or agrees with R: that is the GUARANTEE question, answered by tests/test_cross_fixture.py and crossimpl/run.py
(G1 certificates, the G2 training-fit envelope), and for held-out predictions under Models 1-2 it is not bounded at
all. `spread_pred` (R versus Python, held-out) stays REPORTED there; it is not what is asserted here.

Per case it holds Python's own outputs: alpha, alpha* (Models 1-2), b, the convergence flag, the iteration count, and
the fitted (training) and held-out predictions, produced by `agreement.fit_predict` (the functional layer; the
estimators are asserted bit-identical to it in test_estimator_parity.py, so they need no baseline of their own).

TWO CHANNELS, TWO ASSERTIONS (PSVR_STATUS.md 22.2.2). What is stored splits by what its bits depend on:
  * SMO CHANNEL (Models 1-2: alpha, alpha*, b, `converged`, `iterations`): no BLAS in the path (the kernel matrix is C++
    compiled with -ffp-contract=off, the solver is C++, the Omega preparation is element-wise numpy). Measured
    bit-identical in every OpenBLAS core and numpy tried. Asserted UNPINNED, in the ordinary interpreter (`test_smo_channel_unpinned`), and in a child forced to a
    non-Haswell core (`test_smo_channel_alien_core`), so that a
    BLAS or LAPACK call introduced into the solver path (a numpy `@`, a scipy.linalg call) is exposed instead of
    absorbed by a pin. The unpinned gate alone exposes a new dependency only where the interpreter's own default core
    differs from the baseline's (Haswell): with a deliberately injected BLAS multiply it differed in 78 of the 90 cases at
    the floor env (Prescott) and in none at the current env (Haswell). The alien-core gate removes that dependence on
    the host. SCOPE, NOT TO BE OVER-READ: (1) it demonstrates detection through NEHALEM specifically, not through alien
    cores in general (requested Prescott loads Katmai and differs; requested Zen loads Haswell and does not); (2) 10 of the
    90 cases (mape-even-linear-*, Omega_s exactly diagonal) cannot exhibit a cross-kernel difference by construction, and
    19 of 90 show no fitted/pred difference between Nehalem and Haswell, so the gate is not shown live on those; (3) 78 is
    a count from one corruption, not a detector sensitivity. See python/DESIGN.md and PSVR_STATUS.md 22.2.2.
  * BLAS CHANNEL (Models 1-2 `fitted`/`pred`; ALL of Models 3-4): numpy `@` and LAPACK, NOT reproducible across cores:
    70-90 of 90 cases differ between Haswell and either Nehalem or the floor env's default (Prescott: OpenBLAS
    0.3.21/0.3.23 does not recognise a Raptor Lake CPU). Asserted in a CHILD interpreter pinned to
    OPENBLAS_CORETYPE=Haswell and OPENBLAS_NUM_THREADS=1: `test_blas_channel_pinned`. Pinned to Haswell it is
    bit-identical between numpy 1.26.4/scipy 1.11.4 and numpy 2.5.5/scipy 1.18.1, and Zen resolves to the same bits.
    WHY HASWELL: on the laptop that produced the baseline the floor env defaults to Prescott and the current env to
    Haswell; Haswell is the one choice that makes those two environments, which are both run, agree.

TIER (the strict/loose convention of PSVR_STATUS.md 2.11, adapted: an opt-in strict tier, nothing invented below it).
  * UNPINNED SMO gate: x86-64 Linux (`tier_smo`). No AVX2 requirement: nothing is being forced.
  * PINNED BLAS gate: x86-64 Linux with AVX2+FMA (`tier`), because the Haswell kernel must be forcible.
  * OFF THAT TIER (arm64, Windows/MSVC, macOS, an x86-64 host without AVX2/FMA): the comparison SKIPS, loudly, with its
    reason. It does not fall back to a tolerance, because none has been measured there and an SMO trajectory is not a
    bounded function of the kernel matrix (conftest.py policy; PHASE1_DRIFT.md section 5): a number chosen to make
    the first foreign run pass is the failure mode PSVR_STATUS.md 5 forbids. The G1/G2 gates in test_cross_fixture.py
    still run there. The first off-tier run is the measurement that would justify a loose tier.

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
# A core that differs from Haswell on every x86-64 host (SSE-only kernels), for the SMO channel's alien-core gate.
ALIEN_ENV = {"OPENBLAS_CORETYPE": "Nehalem", "OPENBLAS_NUM_THREADS": "1"}
# Components held per model, and which channel each belongs to (see the module docstring).
FLOAT_COMPONENTS = {"mape": ("alpha", "alpha_star", "fitted", "pred"), "rmspe": ("alpha", "fitted", "pred")}
SCALAR_COMPONENTS = ("b",)                       # one binary64
EXACT_COMPONENTS = ("converged", "iterations")   # JSON bool / int
SMO_CHANNEL = ("alpha", "alpha_star", "b", "converged", "iterations")   # Models 1-2 only; no BLAS in the path


def components(model: str, channel: str) -> set:
    """Stored components of `model` that belong to `channel` ("smo": asserted unpinned; "blas": asserted pinned).
    The two channels partition the stored components of every model; Models 3-4 have no SMO channel."""
    every = set(FLOAT_COMPONENTS[model]) | set(SCALAR_COMPONENTS) | set(EXACT_COMPONENTS)
    smo = set(SMO_CHANNEL) if model == "mape" else set()
    if channel not in ("smo", "blas"):
        raise ValueError(channel)
    return smo if channel == "smo" else every - smo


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


def compute_all(models=None):
    """Fit the cross cases (all 180, or only those of `models`, e.g. ("mape",)) through the functional layer, in THIS
    interpreter. Returns {id: {component: value}}."""
    import agreement as ag
    cases, h, _ = load_cross_inputs()
    out = {}
    for c in cases:
        if models is not None and c["model"] not in models:
            continue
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


def differing(got: dict, want: dict, only=None) -> dict:
    """{component: n_entries_differing_in_bits} for every component of one case that is not bit-identical.
    Empty dict = bit-identical in all of them. A component missing on either side counts as differing. `only`
    restricts the comparison to those component names (a channel); components outside it are not looked at."""
    bad = {}
    for k in (set(got) | set(want)) if only is None else set(only):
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
def _x86_linux_reason():
    if platform.system() != "Linux" or platform.machine().lower() not in ("x86_64", "amd64"):
        return (f"{platform.system()} {platform.machine()}: the baseline is bit-identity on x86-64 Linux; no loose tier is "
                f"defined for other platforms because none has been measured there (PSVR_STATUS.md 22.2.2). "
                f"G1/G2 still run in test_cross_fixture.py")
    return None


def tier_smo():
    """('strict', None) where the UNPINNED SMO-channel gate can be asserted bit for bit, else ('off', reason)."""
    why = _x86_linux_reason()
    return ("off", why) if why else ("strict", None)


def tier():
    """('strict', None) where the PINNED BLAS-channel gate can be asserted bit for bit, else ('off', reason)."""
    why = _x86_linux_reason()
    if why:
        return "off", why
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


def run_pinned(workdir: Path, env_pin=None, models=None) -> tuple[dict, dict]:
    """Compute the cases (all, or only those of `models`) in a CHILD interpreter pinned to `env_pin` (default PIN_ENV)
    and return (outputs, manifest-with-blas). The child is this file run as a script, so it shares no BLAS state with
    the caller."""
    env = {**os.environ, **(PIN_ENV if env_pin is None else env_pin)}
    cmd = [sys.executable, str(Path(__file__).resolve()), "--compute", str(workdir / "out")]
    if models:
        cmd += ["--models", ",".join(models)]
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(f"pinned child failed (exit {p.returncode}):\n{p.stderr[-2000:]}")
    return load_outputs(workdir / "out")


if __name__ == "__main__":      # the pinned child: python py_baseline.py --compute <path-without-extension> [--models mape]
    a = sys.argv[1:]
    if len(a) in (2, 4) and a[0] == "--compute" and (len(a) == 2 or a[2] == "--models"):
        sys.path.insert(0, str(HERE))
        save_outputs(compute_all(tuple(a[3].split(",")) if len(a) == 4 else None), Path(a[1]))
    else:
        sys.exit("usage: py_baseline.py --compute <path> [--models mape]   (internal; regenerate with crossimpl/write_py_baseline.py)")
