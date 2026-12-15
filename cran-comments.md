<!--
DRAFT for the maintainer to review and sign. Delete this comment before submitting.
Every figure below was measured on 2026-12-15 on tree 0b0eec9 (release/0.1.1) or read from the
CI run named. Nothing here was run on win-builder or R-hub for 0.1.1.
-->

## Update: psvr 0.1.0 -> 0.1.1

psvr 0.1.0 is on CRAN. This is a bug-fix update. Two entries in NEWS.md describe it.

### What this release fixes

Non-finite input is now refused, with an error, on every fitting path:
Models 1-2 (`psvr_mape()`, both engines `"rcpp"` and `"r"`, both solvers
`"smo"` and `"osqp"`) and Models 3-4 (`psvr_rmspe()`, plain and symmetric).

* A non-finite target (`Inf`, `NaN`, `NA`) stops all four fitters.
* A non-finite entry in `X`, or a kernel matrix that overflows, stops all four
  fitters before the solver runs.
* Before this release, a `NaN` or `Inf` in `X` could make the built-in SMO
  solver index outside its working arrays. Depending on the build this
  returned a silently wrong fit or aborted the R session. That behaviour was
  undefined, so the absence of a crash was not evidence that the fit was
  sound. `psvr_mape()` with an `Inf` target returned `converged = TRUE` with
  all-zero dual variables, and `psvr_rmspe()` returned `NaN` duals and bias,
  with `predict()` returning `NaN` everywhere.
* A finite target with `max(y) / min(y)` above about 1e18 made the SMO core
  convert an out-of-range floating-point value to an integer (undefined
  behaviour). The value is now saturated, so results for such a target may
  differ from 0.1.0. This is the one stated exception to the next section.

### Fits on finite, strictly positive data are unchanged

What was compared: the package's cross-implementation fixture set, 180
inputs (4 models x `rbf`, `linear`, `polynomial` kernels; target ratio
`max(y) / min(y)` from 1.5 to 4.9e3; N = 80), each fitted with
`solver = "smo"` and the default engine under four builds: (a) the real CRAN
0.1.0 source tarball (Repository: CRAN, published 2026-09-24, downloaded from
CRAN), (b) a build of git tag v0.1.0, (c) a locally built 0.1.0, and (d) 0.1.1.
The serialised outputs of all four builds have the same SHA-256, and the
per-case records (ids, offsets, `iterations`, `converged`) of 0.1.1 are
identical to those of the CRAN tarball and of the tag in 180 of 180 cases.

What the comparison covers, by model:

* Models 1-2 (`psvr_mape()`, 90 cases): `alpha`, `alpha*`, `b`, fitted values,
  predictions, `iterations` and `converged` are all compared and identical.
  43 of these 90 fits reach `max_iter` without converging (the documented SMO
  limitation); they are identical to 0.1.0 as well, including the iteration
  count.
* Models 3-4 (`psvr_rmspe()`, 90 cases): only `alpha`, `b`, fitted values and
  predictions are compared. The comparison harness records `converged` and
  `iterations` as constants for these models, so equality on those two fields
  is vacuous here and is not claimed.

Scope limits of the claim:

* One machine: Ubuntu 26.04.1, R 4.5.2, x86_64, reference BLAS/LAPACK 3.12.1.
  Not re-measured on Windows or macOS.
* Only `solver = "smo"` with the default engine on the fixture grid above.
  `engine = "r"`, `solver = "osqp"`, `psvr_cv()` and the parsnip interface
  were not compared.
* Non-finite input is outside the claim by construction: it is now an error.

### Test environments

GitHub Actions, `R CMD check --as-cran --no-manual`, run 49617290410 on the
commit `b583ea1` (main). All five jobs: `Status: OK`.

* ubuntu-latest (oldrel-1): R 4.5.3 (2026-03-11), x86_64-pc-linux-gnu
* ubuntu-latest (release): R 4.6.2 (2026-10-29), x86_64-pc-linux-gnu
* ubuntu-latest (devel): R Under development (2026-12-14 r91092), x86_64-pc-linux-gnu
* macos-latest (release): R 4.6.2 (2026-10-29), aarch64-apple-darwin23
* windows-latest (release): R 4.6.2 (2026-10-29 ucrt), x86_64-w64-mingw32

The 0.1.1 tree differs from `b583ea1` only in `DESCRIPTION` (version), `NEWS.md`
(heading), `CITATION.cff` (version, date; not in the tarball) and a provenance
stamp in a Python test fixture (not in the tarball). The five jobs were not
re-run on the 0.1.1 tree itself.

Local: Ubuntu 26.04.1 LTS, R 4.5.2 (2025-10-31), x86_64-pc-linux-gnu, gcc
15.2.0, `NOT_CRAN=false`, `R CMD check --as-cran` (full, PDF manual included)
on the tarball `psvr_0.1.1.tar.gz`.

win-builder and R-hub were not run for 0.1.1.

### R CMD check results

Local: 0 errors | 1 warning | 2 notes. All three items come from this
machine's tooling and are not expected on CRAN's check machines:

* WARNING: `'qpdf' is needed for checks on size reduction of PDFs`. qpdf is not
  installed locally.
* NOTE: `Compilation used the following non-portable flag(s):
  '-mno-omit-leaf-frame-pointer'`. The flag comes from this distribution's R
  build configuration, not from the package: `src/Makevars` and `Makevars.win`
  set only `PKG_LIBS = $(BLAS_LIBS) $(FLIBS)`.
* NOTE: `Skipping checking HTML validation: no command 'tidy' found`. HTML Tidy
  is not installed locally.

Tests inside the check: `[ FAIL 0 | WARN 2 | SKIP 71 | PASS 949 ]` (CRAN mode,
`NOT_CRAN=false`). The same figure appears on all four non-Windows-strict CI
jobs. Of the 71 skips, 63 are `skip_on_cran()` (bit-identity and engine
parity tests that run only with `NOT_CRAN=true`) and 8 are the documented
configurations where both engines exhaust `max_iter`, so a value comparison
is not meaningful.

The two `WARN` are testthat warnings, not check warnings, and do not affect the
check status. Both come from `tests/testthat/test-parsnip.R`: the smoke tests
`psvr_mape_poly smoke` and `psvr_mape_poly sym_type='even' smoke` (degree-2
polynomial kernel, N = 20) trigger the built-in SMO solver's documented
non-convergence warning ("SMO solver did not converge within max_iter =
100000"). The tests assert that fit and predict run and return finite values,
which they do. They are identical in 0.1.0 and 0.1.1.

The "Version contains large components" NOTE that the development version
0.1.0.9000 produced is gone at 0.1.1. CRAN incoming feasibility: OK.
A fifth item seen on one earlier local run of 0.1.0.9000 ("unable to verify
current time") did not occur in this run; it depends on a network probe and is
environmental.

### Downstream dependencies

None. The CRAN package index (queried 2026-12-15 with
`tools::package_dependencies("psvr", reverse = TRUE, which = "all")` on
`available.packages()`) lists no package that depends on, imports, links to,
or suggests psvr. This covers CRAN only, not Bioconductor or GitHub.
