# psvr (Python) — Phase 1: build system and binding

No estimator yet. This phase wraps the portable C++ core in `../src/core_*.cpp`
(built with `-DPSVR_STANDALONE_BUILD`) and measures whether the numbers cross
the language boundary. See `DESIGN.md` for the constraints on Phase 2 and
`PHASE1_DRIFT.md` for the measured drift.

    python -m venv .venv && . .venv/bin/activate
    pip install -e ".[test]"        # build log shows every compile line
    pytest -s

The binding is strict about layout: every matrix must be Fortran-ordered
float64 (`np.asfortranarray`). Anything else raises `ValueError`.
