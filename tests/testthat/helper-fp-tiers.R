## Two-tier floating-point assertion policy (added 2026-08-09).
##
## Background. Until the first multi-platform CI run the package was only
## ever checked on one Windows x86_64 toolchain, where every R-vs-C++ parity
## assertion held bit-exactly. It does not hold off that machine:
##
##   * macOS aarch64 has a 64-bit `long double` (identical to `double`), so
##     the long-double accumulator discipline the R and C++ paths rely on to
##     agree exactly collapses there.
##   * The polynomial kernel (degree >= 3) differs by up to 1 ULP off Windows:
##     the legacy R path computes `^` through libm `pow(double, double)`
##     (degree 2 is special-cased to `x * x`, hence exact), `kernel_poly_cpp`
##     calls `powl` and rounds to double. (Corrected 2026-12-12: this comment
##     used to say R's `^` is repeated multiplication. It is not -- measured:
##     `x^3` equals `x*x*x` for only ~74% of random x on R 4.5.2/glibc.)
##
## Policy. The strict gates keep their original purpose — detecting
## intra-platform regressions across refactors — and are therefore run
## under `skip_on_cran()`. Locally they run under NOT_CRAN=true; in CI exactly
## one job runs them, `windows-latest` (matrix `strict: true`, since 2026-12-12),
## and the other four run the tolerance tier only. An earlier configuration
## pinned `NOT_CRAN: true` on `ubuntu-latest (release)` on the premise that
## x86_64 was the relevant axis. It is not: the divergence tracks the libm and
## R version, not the architecture, and that job failed the polynomial gates on
## x86_64 Linux while the same assertions hold on x86_64 Windows R 4.5.3. The
## Windows job is also the first to run the Windows branch of
## expect_poly_parity() anywhere (now a bounded rule, no Windows branch). Alongside each strict gate
## sits a tolerance assertion that runs unconditionally, so correctness is
## still verified on all five CI platforms.
##
## Cross-platform FP-noise tolerance.
## Chosen from the observed deviations in run 31291248498, not from a round
## number. The largest deviation among configurations where BOTH engines
## converged was 5.151e-14 (macOS aarch64, Model 2 MAPE-sym / RBF /
## bk4=TRUE, `alpha_star`); predictions on the same configs topped out at
## 3.730e-14, and the polynomial-kernel ULP differences sit near 2e-16
## relative. 1e-12 gives ~19x headroom over the worst observed value while
## remaining ~10 orders of magnitude tighter than the smallest genuine
## algorithmic divergence seen (6.1e-03). Values under test are O(1), so
## testthat's relative comparison is effectively absolute here.
PSVR_FP_TOL <- 1e-12

## Polynomial-kernel parity: one bounded rule on every platform
## (added 2026-12-12; the Windows bit-equality branch was REMOVED the same day).
##
## The legacy R path evaluates `(x'y + c)^d` through libm `pow(double, double)`
## (degree 1 is the base itself, degree 2 is special-cased to `x * x`, in both
## paths); `kernel_poly_cpp` calls `powl` and rounds the result to double.
## Whether the two are bit-equal is a property of ONE TOOLCHAIN (libm + R +
## compiler), not of an operating system: it held on a local Windows R 4.5.3 /
## Rtools45 build, failed on x86_64 Linux (R 4.5.2, glibc, gcc 15.2), and the
## inference "mingw pow also runs in extended precision" did not carry to the
## windows-latest R 4.6.2 runner (8 failures at degrees 3 and 4, no magnitude
## reported). Bit-equality is therefore not asserted anywhere.
##
## Measured on the Linux machine over every polynomial parity case in
## test-rcpp-kernels.R (deg 1-4, N = 10/100/200, asymmetric, dispatch):
## worst ELEMENT-WISE relative error 2.212e-16 = 1.00 ULP; zero elements
## wrong by more than 1 ULP, and no growth from deg 3 (0.98) to deg 4 (1.00).
## Both sides are single libm power evaluations whose own error is ~<= 1 ULP,
## so the difference does not scale with d, with N, or with cancellation in
## the (identical) base.
##
## PSVR_POLY_TOL = 1e-15. Derivation: two independent power evaluations each
## within ~1 ULP of the exact value can differ by at most ~2 ULP; one ULP is
## at most 2^-52 = 2.2e-16 relative, so the ceiling is ~4.4e-16. 1e-15 is
## ~2.3x that ceiling and ~4.5x the observed worst, and ~3 orders of magnitude
## below PSVR_FP_TOL, so it still discriminates: a wrong exponent or a lost
## term is O(1), and even a float-for-double demotion (~1e-8) fails it by 7
## orders.
##
## It is measured ELEMENT-WISE (max |a - b| / |b|), not through
## expect_equal(): testthat's comparison scales the MEAN absolute difference
## by the mean magnitude, which on these matrices reports ~1e-19 for a
## 1-ULP deviation and would accept a deviation 10^7 times too large.
##
## macOS aarch64 (64-bit long double) and mingw were not measured when this
## bound was set. Every run now reports its maximum observed deviation and the
## bound (one line, teardown-poly-report.R); on a failure the message also
## carries the deviation, in ULPs, next to the bound.
PSVR_POLY_TOL <- 1e-15

## Every call is also RECORDED here, so a passing run still reports how close
## to PSVR_POLY_TOL it sat (a passing assertion otherwise says nothing, and the
## headroom on mingw / macOS aarch64 was unknown for exactly that reason).
## `teardown-poly-report.R` emits ONE line per run from this environment.
## Recording adds no expectation, so the PASS / SKIP counts are unchanged.
.psvr_poly_obs <- new.env(parent = emptyenv())
.psvr_poly_obs$calls <- 0L
.psvr_poly_obs$elements <- 0
.psvr_poly_obs$max_rel <- 0
.psvr_poly_obs$worst <- NA_character_

## Two expectations on EVERY platform (dim, then value), so the PASS count of
## a file that calls this is platform-independent.
expect_poly_parity <- function(actual, expected, label = NULL) {
  testthat::expect_identical(dim(actual), dim(expected), label = label)
  rel_el <- abs(actual - expected) / pmax(abs(expected), .Machine$double.xmin)
  rel <- max(rel_el)
  ok <- isTRUE(rel <= PSVR_POLY_TOL)
  .psvr_poly_obs$calls    <- .psvr_poly_obs$calls + 1L
  .psvr_poly_obs$elements <- .psvr_poly_obs$elements + length(rel_el)
  if (isTRUE(rel >= .psvr_poly_obs$max_rel) || is.na(rel)) {
    .psvr_poly_obs$max_rel <- if (is.na(rel)) NaN else rel
    .psvr_poly_obs$worst   <- if (is.null(label)) "(unlabelled)" else label
  }
  msg <- sprintf(
    "%spoly parity: max element-wise relative deviation %.3e (%.2f ULP at 2^-52) %s bound %.1e; %d of %d elements not bit-equal.",
    if (is.null(label)) "" else paste0(label, ": "),
    rel, rel / 2^-52, if (ok) "<=" else ">", PSVR_POLY_TOL,
    sum(rel_el != 0), length(rel_el))
  testthat::expect(ok, msg)
}

## Marginally-conditioned configuration tolerance.
## `Model 1 MAPE / poly_d3 / bk4=FALSE` converges on both engines but to
## different points: 6431 iterations on x86_64 (both engines, bit-equal)
## versus 6435 (R) / 7795 (Rcpp) on aarch64, with a 6.104e-03 maximum
## prediction difference. It sits on a working-set-selection near-tie that
## small FP differences flip.
##
## This cannot use PSVR_FP_TOL, and folding it into PSVR_FP_TOL would stop
## that constant asserting anything useful about the configs that do agree.
## It gets its own bound tied to the solver tolerance instead. The solver
## runs at `tol = 1e-3` and tests convergence per-pair against
## `tol_pair = tol * max(y[p], y[j])` (R/smo_solve.R:257); on this fixture
## y has mean 1.1360 and max 2.3300, so tol_pair <= 2.33e-03. The observed
## 6.104e-03 is 2.62x that bound and 5.4e-03 relative to mean(y) — the
## expected signature of two runs landing at different points inside the
## same tolerance ball, not of a defect.
##
## 1e-02 relative is ~4.3x the largest tol_pair and ~1.9x the observed
## deviation, yet ~20x below the smallest divergence produced by a config
## that genuinely failed to converge (2.146e-01). That gap is what makes it
## an assertion rather than a rubber stamp.
PSVR_MARGINAL_TOL <- 1e-2

## Pinned convergence map for the 16-config engine-equivalence matrix.
##
## Configurations that exhaust `max_iter` are the documented linear /
## polynomial MAPE-SVR pathology (CLAUDE.md "Known issues", paper TODO #5).
## Comparing two solvers that both failed to converge tests nothing, so the
## tolerance tier skips the value comparison for them.
##
## That skip is guarded. The set below is asserted to be EXACTLY the set of
## configs that hit the cap: a config outside it reaching `max_iter` fails
## (a regression that would otherwise hide behind a skip), and a config
## inside it converging also fails (an improvement that should force this
## list to be updated rather than silently widening the skip).
##
## Baseline measured on x86_64 (local Windows, devtools::load_all, all 16
## configs bit-equal across engines) and cross-checked against the macOS
## aarch64 diagnostics from run 31291248498. Note that `Model 2 MAPE-sym /
## linear` CONVERGES (43 / 23 iterations) — the pathology is not simply
## "every non-RBF kernel".
PSVR_MAXITER_CONFIGS <- c(
  "Model 1 MAPE / linear / bk4=FALSE",
  "Model 1 MAPE / linear / bk4=TRUE",
  "Model 1 MAPE / poly_d2 / bk4=FALSE",
  "Model 1 MAPE / poly_d2 / bk4=TRUE",
  "Model 2 MAPE-sym / poly_d2 / bk4=FALSE",
  "Model 2 MAPE-sym / poly_d2 / bk4=TRUE",
  "Model 2 MAPE-sym / poly_d3 / bk4=FALSE",
  "Model 2 MAPE-sym / poly_d3 / bk4=TRUE"
)

## Configs that converge on both engines but may land at different points.
PSVR_MARGINAL_CONFIGS <- c(
  "Model 1 MAPE / poly_d3 / bk4=FALSE"
)

## Memo cache so the strict and tolerance tiers can assert over the same
## computed values without paying to build them twice.
.psvr_memo_env <- new.env(parent = emptyenv())

psvr_memo <- function(key, expr) {
  hit <- .psvr_memo_env[[key]]
  if (!is.null(hit)) return(hit)
  val <- expr
  .psvr_memo_env[[key]] <- val
  val
}
