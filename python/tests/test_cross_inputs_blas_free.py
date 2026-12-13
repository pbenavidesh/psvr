"""The cross-implementation inputs (crossimpl/cases.py) must be a function of the seed and grid ONLY, never of the
CPU. They were not: `X @ w` went through numpy's OpenBLAS, whose kernel (FMA on Haswell and later, plain multiply-add
on Nehalem/Sandybridge) changed inputs.bin, so the fixture check failed on a CI runner whose CPU selected a different
kernel (PSVR_STATUS.md section 21).

Two guards, deliberately different in kind:
  * BEHAVIOURAL: generate inputs.bin in fresh interpreters under several forced OPENBLAS_CORETYPE values; the bytes
    must be identical to each other and to the committed fixture. Catches any BLAS dependence, however introduced.
  * STRUCTURAL: cases.py must not name any numpy entry point that dispatches to BLAS/LAPACK, so that the next
    `@` or `np.dot` fails here at once instead of waiting for a runner with an unlucky CPU.
No R is needed. Skips (loudly) only where OPENBLAS_CORETYPE cannot be exercised: non-x86-64 hosts."""
import ast
import hashlib
import os
import platform
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CASES = ROOT / "crossimpl" / "cases.py"
COMMITTED = ROOT / "python" / "tests" / "fixtures" / "psvr_fixtures_cross.in.bin"

# Nehalem and Sandybridge are the two that changed the bytes when X @ w was in cases.py; Haswell and Zen did not
# (they share the FMA kernel). Core2 is the oldest kernel in OpenBLAS's x86-64 DYNAMIC_ARCH table.
CORETYPES = ["Core2", "Nehalem", "Sandybridge", "Haswell", "Zen"]

GEN = ("import sys, tempfile, hashlib; from pathlib import Path; sys.path.insert(0, sys.argv[1]); import cases; "
       "d = Path(tempfile.mkdtemp()); cases.write_inputs(cases.all_cases(), d); "
       "print(hashlib.sha256((d / 'inputs.bin').read_bytes()).hexdigest())")

BLAS_NAMES = {"dot", "vdot", "matmul", "inner", "outer", "tensordot", "einsum", "linalg", "kron", "trace",
              "cov", "corrcoef", "polyfit", "lstsq", "solve", "inv", "cholesky", "svd", "eig", "eigh", "norm"}


def _sha(coretype):
    env = {k: v for k, v in os.environ.items() if k != "OPENBLAS_CORETYPE"}
    if coretype:
        env["OPENBLAS_CORETYPE"] = coretype
    r = subprocess.run([sys.executable, "-I", "-c", GEN, str(CASES.parent)], env=env, capture_output=True, text=True)
    return r.returncode, r.stdout.strip(), r.stderr.strip()


@pytest.mark.skipif(platform.machine().lower() not in ("x86_64", "amd64"),
                    reason="OPENBLAS_CORETYPE names x86-64 kernels; this host cannot exercise them")
def test_inputs_bin_identical_under_forced_openblas_coretypes():
    shas = {"(default)": _sha(None)}
    for c in CORETYPES:
        shas[c] = _sha(c)
    # A coretype this CPU cannot run dies with SIGILL (rc != 0): unusable here, not a failure of the property. The
    # claim needs at least three that ran, and at least one of the two historically offending kernels among them.
    ran = {k: v[1] for k, v in shas.items() if v[0] == 0}
    assert len(ran) - ("(default)" in ran) >= 3, f"fewer than 3 coretypes ran: {shas}"
    assert {"Nehalem", "Sandybridge"} & set(ran), f"neither historically offending kernel ran: {shas}"
    assert len(set(ran.values())) == 1, "inputs.bin depends on the BLAS kernel: " + repr(
        {k: v[:12] for k, v in ran.items()})
    assert next(iter(ran.values())) == hashlib.sha256(COMMITTED.read_bytes()).hexdigest(), \
        "inputs are CPU-independent but differ from the committed fixture: regenerate it (crossimpl/run.py --write-fixture)"


def test_cases_py_names_no_blas_entry_point():
    tree = ast.parse(CASES.read_text())
    bad = []
    for n in ast.walk(tree):
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.MatMult):
            bad.append((n.lineno, "@"))
        elif isinstance(n, ast.AugAssign) and isinstance(n.op, ast.MatMult):
            bad.append((n.lineno, "@="))
        elif isinstance(n, ast.Attribute) and n.attr in BLAS_NAMES:
            bad.append((n.lineno, "." + n.attr))
        elif isinstance(n, ast.Name) and n.id in BLAS_NAMES:
            bad.append((n.lineno, n.id))
    assert not bad, f"crossimpl/cases.py uses a BLAS-dispatching construct (line, name): {bad}"
