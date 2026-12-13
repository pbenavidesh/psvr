#!/usr/bin/env python
"""CI step: the COMMITTED R output (python/tests/fixtures/psvr_fixtures_cross.*, consumed by the Python suite with
no R) must not be stale. Two deterministic checks (a bit comparison of R output across
platforms would fail for reasons that are not staleness: R's BLAS/LAPACK differs between machines):
  1. the committed INPUTS equal what crossimpl/cases.py generates now, byte for byte. This is platform-independent
     only because cases.py uses no BLAS and no CPU-dispatched numpy function; it was NOT before (X @ w), and
     python/tests/test_cross_inputs_blas_free.py now enforces it under forced OPENBLAS_CORETYPE values;
  2. nothing under R/, src/, DESCRIPTION, NAMESPACE changed since the psvr git sha recorded in the fixture.
Either failing means: regenerate with `python crossimpl/run.py --write-fixture` and review. Usage: check_fixture.py"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cases  # noqa: E402

root = Path(__file__).resolve().parent.parent
fx = root / "python" / "tests" / "fixtures"
with tempfile.TemporaryDirectory() as d:
    cases.write_inputs(cases.all_cases(), Path(d))
    now = (Path(d) / "inputs.bin").read_bytes()
if now != (fx / "psvr_fixtures_cross.in.bin").read_bytes():
    sys.exit("FAIL: committed cross-fixture inputs differ from cases.py (numpy RNG change or edited grid)")
sha = json.loads((fx / "psvr_fixtures_cross.json").read_text())["provenance"]["psvr_git_sha"]
changed = subprocess.run(["git", "-C", str(root), "diff", "--name-only", f"{sha}..HEAD", "--", "R", "src", "DESCRIPTION", "NAMESPACE"],
                         capture_output=True, text=True, check=True).stdout.split()
if changed:
    sys.exit(f"FAIL: R sources changed since the fixture's R output ({sha}): {changed[:6]}")
print(f"cross fixture current: inputs identical, no R/src change since {sha}")
