# psvr (Python) — Phase 1: build system, binding, and the functional layer

No estimator yet (`DESIGN.md`, Part C, proposes the API; nothing of it is built). Beyond the binding
there is now a private functional layer (`psvr/_kernels.py`, `_spectral.py`, `_warm_start.py`,
`_lssvr.py`, `_rnum.py`: Omega assembly and jitter, Algorithms 1 and 2, Models 3/4), which needs scipy.
None of it is exported from `psvr`. Fixtures need R only to *regenerate* (`tests/fixtures/generate_fixtures*.R`,
with `R_LIBS` pointing at a build of the checked-out source); the tests read the committed files.

 This phase wraps the portable C++ core in `../src/core_*.cpp`
(built with `-DPSVR_STANDALONE_BUILD`) and measures whether the numbers cross
the language boundary. See `DESIGN.md` for the constraints on Phase 2 and
`PHASE1_DRIFT.md` for the measured drift.

    python -m venv .venv && . .venv/bin/activate
    pip install -e ".[test]"        # build log shows every compile line
    pytest -s

The binding is strict about layout: every matrix must be Fortran-ordered
float64 (`np.asfortranarray`). Anything else raises `ValueError`.
