# crossimpl: the R-vs-Python end-to-end gate

Lives outside both packages on purpose. The R package must not require Python (CRAN would run it) and the Python
package must not require R. **There is no `skip_if_not_installed` anywhere here: a missing R, a missing psvr (R)
or a missing psvr (Python) is a failure.**

* excluded from the R tarball: `.Rbuildignore` (`^crossimpl$`); absent from the wheel: `wheel.packages =
  ["src/psvr"]` (the CI job fails if either archive lists `crossimpl`); there is no sdist yet.
* CI: `.github/workflows/cross-impl.yaml` installs both packages and runs `python crossimpl/run.py`.
* `cases.py` generates the inputs (180 cases: 6 model variants x rbf/linear/polynomial x rho_y {1.5, 10, 100,
  1e3, 4.9e3} x 2 seeds) as raw binary64; `fit_r.R` fits them with the installed R package's public entry points;
  `python/tests/agreement.py` fits them in Python and judges them (`CROSS_IMPL.md` is the guarantee it encodes).
  Each case is fitted twice in Python, through the functional layer and through the estimators (`MapeSVR`, `RmspeLSSVR`; bit-identity
  between the two is asserted first), and both are judged by the same bounds.
* `python crossimpl/run.py --write-fixture` commits inputs + R output as `python/tests/fixtures/psvr_fixtures_cross.*`
  with provenance; the Python suite then judges the SAME comparison against that data with no R
  (`test_cross_fixture.py`), and `check_fixture.py` (CI) fails if the fixture is stale.
* `python crossimpl/write_py_baseline.py` regenerates `python/tests/fixtures/psvr_py_baseline.{json,bin}`: **Python's own**
  outputs for the 180 cases (alpha, alpha*, b, convergence flag, iteration count, fitted and held-out predictions), which
  `python/tests/test_py_baseline.py` asserts bit for bit. That is a REGRESSION gate (did the port change?), not the
  agreement gate above (does it agree with R?); the held-out `spread_pred` stays a reported R-vs-Python number. By hand,
  never automatic: run it only when the numerics changed on purpose, read the per-component change table it prints, and
  commit the two files alone. Strict tier = x86-64 Linux with the BLAS pinned to `OPENBLAS_CORETYPE=Haswell` (the solver
  channel is bit-reproducible without the pin; `fitted`/`pred` and Models 3-4 are not: they go through numpy `@`/LAPACK);
  elsewhere the test skips with its reason. Nothing under `crossimpl/` or the tests needs R for this.
* local run: `R CMD INSTALL --library=$LIB <copy of the repo>`, then `R_LIBS=$LIB python crossimpl/run.py`.

**Release gate (`PSVR_STATUS.md` §17.5):** this job passes on the release commit before either package
releases; a release that skips it is not released.
