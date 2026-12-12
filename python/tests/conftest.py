"""Shared test machinery: fixture loaders, drift metrics, drift reporting.

Policy (Phase 1b). Three kinds of check, kept apart on purpose:

  * IDENTITIES are asserted bit for bit: byte-exact preparation recipes, the
    R-faithful ports of Algorithm 1 and 2 (same operations in the same order as
    R, hence the same bits), binding-vs-driver equality.
  * KERNEL parity is asserted against a DETERMINISTIC per-entry bound derived
    from Higham Thm 3.1 (tests/bounds.py; derivation in its docstring and in
    PHASE1_DRIFT.md section 2). It replaced the Phase-1 report-only policy and
    the probabilistic sqrt(p) envelopes: a bound does not depend on how many
    entries are examined. The bound is what the gate checks; the measured
    maxima are reported next to it, as `use` = max |diff| / bound (<= 1 passes).
  * SOLVER / LAPACK output from a drifted input is REPORTED, not asserted
    against an invented tolerance: an SMO trajectory is not a bounded function
    of Omega (PHASE1_DRIFT.md section 5), and a LU solution is only bounded
    through cond(A), which the LS tests compute and use.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

FIXTURE_DIR = Path(__file__).parent / "fixtures"
_ROWS: dict[str, list[dict]] = {}


# ---------------------------------------------------------------- fixtures --
class Fixtures:
    def __init__(self, directory: Path = FIXTURE_DIR, stem: str = "psvr_fixtures"):
        self.meta = json.loads((directory / f"{stem}.json").read_text())
        self._buf = np.fromfile(directory / f"{stem}.bin", dtype=np.uint8)
        total = self.meta["provenance"]["bin_bytes"]
        assert self._buf.size == total, "fixture .bin does not match its manifest"
        self.provenance = self.meta["provenance"]
        self.solver_cases = self.meta.get("solver_cases", {})

    def has(self, name: str) -> bool:
        return name in self.meta["arrays"]

    def arr(self, name: str) -> np.ndarray:
        """Array exactly as R wrote it; matrices come back F-contiguous."""
        m = self.meta["arrays"][name]
        seg = self._buf[m["offset"]: m["offset"] + m["nbytes"]]
        flat = seg.view(np.dtype(m["dtype"]))
        shape = tuple(m["shape"])
        out = flat.reshape(shape, order="F") if len(shape) > 1 else flat
        # Own the bytes: aligned, and independent of the file buffer.
        return np.array(out, order="F")


def fixture_keys(stem: str, section: str) -> list:
    """Case names of a fixture section, readable at collection time (for parametrize)."""
    return sorted(json.loads((FIXTURE_DIR / f"{stem}.json").read_text())[section])


@pytest.fixture(scope="session")
def fx() -> Fixtures:
    return Fixtures()


@pytest.fixture(scope="session")
def fxb() -> Fixtures:
    """Part-B fixtures (projection, spectral shift, LS-SVR systems): psvr_fixtures_b.*"""
    return Fixtures(stem="psvr_fixtures_b")


# ----------------------------------------------------------------- metrics --
def _ordered(a: np.ndarray) -> np.ndarray:
    """Map float64 bits to integers that are monotone in the float order."""
    i = np.asarray(a, dtype=np.float64).view(np.int64)
    return np.where(i < 0, np.int64(-(2**63)) - i, i)


def ulp_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.abs(_ordered(a) - _ordered(b))


def deviation(got: np.ndarray, ref: np.ndarray) -> dict:
    got = np.asarray(got, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    assert got.shape == ref.shape, (got.shape, ref.shape)
    d = np.abs(got - ref)
    nz = ref != 0
    rel = np.where(nz, d / np.where(nz, np.abs(ref), 1.0), np.where(d == 0, 0.0, np.inf))
    ulp = ulp_distance(got, ref)
    return {
        "n": int(d.size),
        "bit_equal_frac": float(np.mean(got.view(np.int64) == ref.view(np.int64))),
        "max_abs": float(d.max()),
        "max_abs_over_max_ref": float(d.max() / np.abs(ref).max()) if np.abs(ref).max() else 0.0,
        "max_rel": float(rel.max()),
        "median_rel": float(np.median(rel)),
        "p99_rel": float(np.quantile(rel, 0.99)),
        "max_ulp": int(ulp.max()),
        "median_ulp": float(np.median(ulp)),
    }


# --------------------------------------------------------------- reporting --
@pytest.fixture
def report(request):
    """report(section, **row): record one row for the end-of-run tables."""
    def _add(section: str, **row):
        row.setdefault("test", request.node.name)
        _ROWS.setdefault(section, []).append(row)
    return _add


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.3g}"
    return str(v)


def pytest_terminal_summary(terminalreporter):
    if not _ROWS:
        return
    tr = terminalreporter
    tr.section("psvr drift report (rows are measurements; asserted gates are in the test bodies)")
    for section, rows in _ROWS.items():
        keys = [k for k in rows[0] if k != "test"]
        for r in rows:
            for k in r:
                if k not in keys and k != "test":
                    keys.append(k)
        w = {k: max(len(k), *(len(_fmt(r.get(k, ""))) for r in rows)) for k in keys}
        tr.write_line(f"\n[{section}]")
        tr.write_line("  ".join(k.ljust(w[k]) for k in keys))
        for r in rows:
            tr.write_line("  ".join(_fmt(r.get(k, "")).ljust(w[k]) for k in keys))
    out = os.environ.get("PSVR_DRIFT_JSON")
    if out:
        Path(out).write_text(json.dumps(_ROWS, indent=1))
        tr.write_line(f"\n(drift rows written to {out})")
