#!/usr/bin/env python
"""Print the platform the cross-impl comparison runs on. Every value is printed; a value that cannot be read prints the
error text instead of being omitted (nothing here is swallowed). Informational: it never fails the job by itself.

WHY (PSVR_STATUS.md 22.2.2): the fault cross-impl exists to catch was an OpenBLAS fault (R's trajectory depends on the
BLAS kernel). A green result on an unrecorded core does not establish that the job exercised the failing condition.
A number without its platform is not a number.

Two parts:
  * the PYTHON side is read back inside the interpreter that runs the comparison (crossimpl/run.py calls report_python()
    itself, after its imports, so the same process prints it): threadpoolctl's readback of the BLAS libraries actually
    loaded and the core each chose, not an echo of OPENBLAS_CORETYPE;
  * the R side is a fresh dlopen of the BLAS file R reports (La_library()/extSoftVersion()) from a separate process, under
    the same environment and CPU, asking openblas_get_corename(). That is the core that library selects here; it is NOT
    read from inside R's own process (R has no such readback), and is labelled so.
"""
from __future__ import annotations

import ctypes
import os
import platform
import shutil
import subprocess
import sys


def _try(label, fn):
    try:
        v = fn()
        print(f"- {label}: {v}", flush=True)
        return v
    except BaseException as e:      # noqa: BLE001 - print the error text, never omit the line
        print(f"- {label}: ERROR reading this value: {type(e).__name__}: {e}", flush=True)
        return None


def _run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    out = (p.stdout or p.stderr).strip()
    if p.returncode:
        raise RuntimeError(f"exit {p.returncode}: {out[:300]}")
    return out


def _cpu():
    with open("/proc/cpuinfo") as fh:
        for line in fh:
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    raise RuntimeError("no 'model name' line in /proc/cpuinfo")


def report_python():
    """Environment, CPU, toolchain and the BLAS cores loaded by THIS interpreter (after numpy/scipy/psvr are imported)."""
    print("### Platform (cross-impl), Python side", flush=True)
    _try("CPU model (/proc/cpuinfo, first 'model name')", _cpu)
    _try("OPENBLAS_CORETYPE (environment)", lambda: os.environ.get("OPENBLAS_CORETYPE", "<unset>"))
    _try("OPENBLAS_NUM_THREADS (environment)", lambda: os.environ.get("OPENBLAS_NUM_THREADS", "<unset>"))
    _try("kernel", lambda: f"{platform.system()} {platform.release()} {platform.machine()}")
    _try("glibc (platform.libc_ver)", lambda: " ".join(platform.libc_ver()))
    _try("glibc (ldd --version)", lambda: _run(["ldd", "--version"]).splitlines()[0])
    _try("gcc", lambda: _run(["gcc", "--version"]).splitlines()[0])
    _try("python", lambda: f"{platform.python_version()} ({sys.executable})")

    def libs():
        import numpy, scipy  # noqa: F401  (the libraries the comparison process loads)
        import psvr  # noqa: F401
        from threadpoolctl import threadpool_info
        print(f"- numpy {numpy.__version__}, scipy {scipy.__version__}", flush=True)
        info = threadpool_info()
        if not info:
            return "no BLAS/OpenMP library reported by threadpoolctl"
        for d in info:
            print(f"- BLAS/threadpool READ BACK from this process: api={d.get('internal_api')} version={d.get('version')} "
                  f"core={d.get('architecture')} threads={d.get('num_threads')} file={d.get('filepath')}", flush=True)
        return f"{len(info)} librar{'y' if len(info) == 1 else 'ies'}"
    _try("threadpoolctl readback", libs)


R_PROBE = 'cat(R.version.string, "\\n", La_library(), "\\n", extSoftVersion()[["BLAS"]], "\\n", sep="")'


def report_r():
    print("### Platform (cross-impl), R side", flush=True)
    try:
        lines = _run(["Rscript", "-e", R_PROBE]).splitlines()
    except BaseException as e:      # noqa: BLE001
        print(f"- R: ERROR reading R's version and BLAS paths: {type(e).__name__}: {e}", flush=True)
        return
    _try("R version", lambda: lines[0])
    for label, path in (("La_library()", lines[1] if len(lines) > 1 else ""), ("extSoftVersion BLAS", lines[2] if len(lines) > 2 else "")):
        def core(path=path):
            real = os.path.realpath(path)
            lib = ctypes.CDLL(real)
            res = []
            for sym in ("openblas_get_corename", "openblas_get_config"):
                f = getattr(lib, sym)      # AttributeError (printed) if this is not OpenBLAS
                f.restype = ctypes.c_char_p
                res.append(f().decode())
            return f"{path} -> {real}: core={res[0]} config={res[1]}  [fresh dlopen from a separate process, same env/CPU; not R's own process]"
        _try(f"R {label} OpenBLAS core", core)


if __name__ == "__main__":
    report_python()
    report_r()
