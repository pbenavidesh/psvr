<!--
DRAFT for the maintainer to review and sign. Delete this comment before submitting.
Every figure below was measured on 2026-12-15 on tree 0b0eec9 (release/0.1.1) or read from the
CI run named, except the R-hub and win-builder paragraphs, which record what was observed
on 2026-12-15 (R-hub runs 49676931852 on tree ee905e2 and 49695856555 on tree e2435f5), and the
CRAN check-page sentence, re-fetched on 2026-12-16 04:20 UTC.
-->

## Update: psvr 0.1.0 -> 0.1.1

psvr 0.1.0 is on CRAN. This is a bug-fix update. Three entries in NEWS.md describe it: two for
the non-finite-input fix and one portability fix to a vignette plot title.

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

The 0.1.1 tree differs from `b583ea1` in `DESCRIPTION` (version), `NEWS.md`
(heading and entries), `CITATION.cff` (version, date; not in the tarball), a
provenance stamp in a Python test fixture (not in the tarball) and one line of
`vignettes/getting-started.Rmd` (the plotmath title, see R-hub below). The same
five R-CMD-check jobs, plus `pkgdown`, `cross-impl` and the two `python` jobs,
also ran on the 0.1.1 tree via PR #6 (run 49694399127 for R-CMD-check, commit
`e2435f5`): all passed.

Local: Ubuntu 26.04.1 LTS, R 4.5.2 (2025-10-31), x86_64-pc-linux-gnu, gcc
15.2.0, `NOT_CRAN=false`, `R CMD check --as-cran` (full, PDF manual included)
on the tarball `psvr_0.1.1.tar.gz`.

R-hub, 19 platforms chosen by the maintainer. First run 49676931852 (tree
ee905e2), then a re-run of the five vignette platforms, run 49695856555 (tree
e2435f5, with the plotmath fix).

`Status: OK` or a passing job on 14 of 19:

* First run, 9: linux, windows, macos-arm64 and m1-san (R-devel), ubuntu-gcc12,
  ubuntu-next, ubuntu-release, ubuntu-clang, valgrind (0 errors from 0 contexts
  in tests and examples).
* Re-run, 5: donttest, nold, atlas, gcc14 and gcc-asan all return `Status: OK`
  after the plotmath fix, with `checking running R code from vignettes ... OK`.

On the platforms whose artifacts were read, tests were
`FAIL 0 | WARN 2 | SKIP 71 | PASS 949`, including all five re-run platforms.

The vignette failure was not a regression. Those five platforms had failed with
`checking running R code from vignettes ... ERROR`, `conversion failure on
'Model 1: ε-SVR with MAPE' in 'mbcsToSbcs'`, from the plot title in
`getting-started.Rmd`. `vignettes/` had not changed since v0.1.0 before the fix
(the only change is the one-line title fix), and CRAN's check page shows 0.1.0
`OK` on all 13 flavors (re-fetched 2026-12-16 04:20 UTC; the page's own stamp is
"Last updated on 2026-12-16 04:55:49 CET"; all 13 rows read `Status OK`, version 0.1.0). The cause was a difference in how `pdf()` handles the
encoding in the R-hub containers, not a change in psvr. The title is now drawn
with plotmath (`expression(epsilon)`), so it no longer depends on the device
encoding. The fix is defensive.

Not passing, 5 of 19:

* macos (R-devel) (1): failed at setup. `qpdf` could not be installed via brew,
  so psvr was never installed or checked on that platform. This is neither a
  pass nor a package failure: there is no result for psvr there.
* clang19, clang20, gcc15 (3): `library(ggplot2)` fails in the container with
  `vctrs .onLoad ... symbol bindings not supported yet`. psvr is not in that
  stack; these are container-level failures, not psvr's.
* clang-asan (1): `R CMD check` itself is `Status: OK`; the job fails on the
  UBSAN grep. All four `runtime error:` lines are `call to function ...
  through pointer to incorrect function type` in `osqp/src/osqp_sources/`
  (osqp's own C code, compiled during osqp's installation); none is in psvr.
  This was observed and traced to osqp; psvr does not compile or modify that
  code. osqp is in `Suggests`, not `Imports` (psvr calls it only for
  `solver = "osqp"`).

win-builder, first pair of runs, both `Status: OK` with 0 WARNINGs and 0 NOTEs:

* R-release: R 4.6.2 (2026-10-29 ucrt), x86_64-w64-mingw32, Windows Server 2022
  x64 (build 20348), g++ 14.3.0. CRAN incoming feasibility OK, tests OK (147s),
  vignette re-build OK, PDF and HTML manuals OK.
* R-devel: R Under development (unstable) (2026-12-14 r91093 ucrt), same
  platform and compiler. CRAN incoming feasibility OK, tests OK (153s),
  vignette re-build OK, PDF and HTML manuals OK.

These two runs were built from `git archive ee905e2`, which is NOT the tree being
submitted. Between ee905e2 and the submitted tree 4043ec7, two files that are in the
tarball changed: `vignettes/getting-started.Rmd` (the one-line plotmath title) and
`NEWS.md` (the third bullet). Nothing under `R/`, `src/`, `tests/`, `man/` or
`DESCRIPTION` changed (`CLAUDE.md` and this file also changed; neither is in the
tarball). So those results cover all code and tests of the submitted tree, but not the
vignette line that was edited afterwards; on Windows that line is covered by the
`windows-latest` R-CMD-check job on PR #6 (commit e2435f5, includes the fix), which
passed.

A second pair of win-builder runs on the submitted tree was launched on 2026-12-15:
`psvr_0.1.1.tar.gz` (sha256
`9dfa1620ba26808025d529e46af160422e7f87b5b10ff232f6df20d523a5cbc7`) built from
`git archive 4043ec7` and uploaded to R-devel and to R-release (FTP transfers complete,
code 226 both). Their results have not been read. This file's later commits change only
this file, which is not in the tarball.

### R CMD check results

Local: 0 errors | 1 warning | 2 notes. All three items come from this
machine's tooling and are not expected on CRAN's check machines. The evidence differs
by item:

* qpdf WARNING and tidy NOTE: the two win-builder runs above (Windows, R-release and
  R-devel, 0 WARNINGs and 0 NOTEs) do not report them.
* Compile-flag NOTE: win-builder is NOT evidence for this one. The flag is a Linux
  compile flag and win-builder checks on Windows. The evidence that bears on it is
  Linux runs: the Ubuntu jobs of the PR #6 CI at 243c153 (`ubuntu-latest` devel,
  release and oldrel-1) and the R-hub Ubuntu platforms (`linux`, `ubuntu-gcc12`,
  `ubuntu-next`, `ubuntu-clang`, `ubuntu-release`, first run). Their logs were read
  on 2026-12-16: none contains `non-portable` or `omit-leaf`, every one has
  `checking compilation flags used ... OK`, and every one ends `Status: OK`. The NOTE
  itself names only the flag, not its source. The source is read from two other places
  on the maintainer's machine: the compile command in the install log
  (`00install.out`) carries `-mno-omit-leaf-frame-pointer`, and the same string is in
  the `CFLAGS`/`CXXFLAGS` of the installed R's `/usr/lib/R/etc/Makeconf` (Ubuntu R
  4.5.2 package build flags); no `~/.R/Makevars` exists. The flag therefore comes from
  the maintainer's R installation, not from the package, whose `src/Makevars` is
  identical across every run. No CI or R-hub platform reports it.

The three local items:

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
