# Tests for psvr_cv() — cross-validation helper with automatic warm-start.

skip_if_no_rsample <- function() {
  testthat::skip_if_not_installed("rsample")
  testthat::skip_if_not_installed("tibble")
}

# Shared fixture: heterogeneous targets so warm-start can show a benefit.
make_fixture <- function() {
  set.seed(2026)
  N <- 80L
  data.frame(
    y  = stats::rlnorm(N, sdlog = 0.8),
    x1 = stats::rnorm(N),
    x2 = stats::rnorm(N),
    x3 = stats::rnorm(N)
  )
}

# ---- 1. Cold-start path returns the expected tibble structure --------------

test_that("psvr_cv() cold-start returns a tibble with seven expected columns", {
  skip_if_no_rsample()
  d     <- make_fixture()
  folds <- rsample::vfold_cv(d, v = 5L)

  res <- psvr_cv(folds, X_var = c("x1", "x2", "x3"), y_var = "y",
                 kernel = make_kernel("rbf", sigma = 1),
                 C = 10, eps = 5,
                 warm_start = FALSE)

  expect_s3_class(res, "tbl_df")
  expect_named(res, c("split_id", "fit", "predictions", "metrics",
                      "iter_count", "elapsed_sec", "warm_started"))
  expect_equal(nrow(res), 5L)
  expect_true(all(vapply(res$fit,         inherits,    logical(1L), "psvr_mape")))
  expect_true(all(vapply(res$predictions, is.numeric,  logical(1L))))
  expect_true(all(vapply(res$metrics,     is.numeric,  logical(1L))))
  expect_true(all(!res$warm_started))  # cold-start across all folds
  expect_true(all(is.finite(res$iter_count)))
  expect_true(all(res$iter_count >= 1L))
})

# ---- 2. Warm-start reduces iterations on fold >= 2 ------------------------

# Diagnostics printed with a failing assertion (testthat `info =`). A summed
# iteration count collapses five folds into one number and cannot say whether
# one fold explodes or all of them drift, so the per-fold counts, the
# projection residual of the carried-over start, the BLAS and the CPU come
# with the failure. (CI evidence: on the ubuntu/OpenBLAS jobs the warm sum is
# ~1.17x cold, locally ~0.92x; the cold sum agrees to 0.3%.)
.cv_cpu_model <- function() {
  out <- tryCatch({
    if (file.exists("/proc/cpuinfo")) {
      l <- grep("^model name", readLines("/proc/cpuinfo", n = 200L), value = TRUE)
      if (length(l)) sub("^model name[ \t]*:[ \t]*", "", l[[1L]]) else "unknown"
    } else if (identical(.Platform$OS.type, "windows")) {
      Sys.getenv("PROCESSOR_IDENTIFIER", "unknown")
    } else {
      trimws(system("sysctl -n machdep.cpu.brand_string", intern = TRUE)[1L])
    }
  }, error = function(e) "unknown", warning = function(w) "unknown")
  if (is.na(out) || !nzchar(out)) "unknown" else out
}

.cv_diag <- function(iter_warm, iter_cold, resid, boxviol, eq_tol) {
  si <- utils::sessionInfo()
  paste0(
    "per-fold SMO iterations (fold 1 is cold in both runs):\n",
    "  warm: ", paste(iter_warm, collapse = " "), "\n",
    "  cold: ", paste(iter_cold, collapse = " "), "\n",
    "  warm/cold per fold: ",
    paste(sprintf("%.2f", iter_warm / iter_cold), collapse = " "), "\n",
    "projection of the carried start, folds 2..K:\n",
    "  equality residual |sum(alpha - alpha*)|: ",
    paste(sprintf("%.2e", resid), collapse = " "), "  (tolerance ", sprintf("%.2e", eq_tol), ")\n",
    "  max box violation: ", paste(sprintf("%.2e", boxviol), collapse = " "), "\n",
    "BLAS:   ", paste(si[["BLAS"]], collapse = ""), "\n",
    "LAPACK: ", paste(si[["LAPACK"]], collapse = ""), "\n",
    "CPU:    ", .cv_cpu_model(), "\n",
    "R:      ", R.version.string, " on ", R.version[["platform"]])
}

test_that("psvr_cv() warm-start is correct, feasible, and does not cost iterations", {
  skip_if_no_rsample()
  d     <- make_fixture()
  folds <- rsample::vfold_cv(d, v = 5L)
  kern  <- make_kernel("rbf", sigma = 1)
  C <- 10; eps <- 5
  xv <- c("x1", "x2", "x3")

  res_warm <- psvr_cv(folds, X_var = xv, y_var = "y", kernel = kern,
                      C = C, eps = eps, warm_start = TRUE)
  res_cold <- psvr_cv(folds, X_var = xv, y_var = "y", kernel = kern,
                      C = C, eps = eps, warm_start = FALSE)

  K <- nrow(res_warm)
  iter_warm <- res_warm[["iter_count"]]
  iter_cold <- res_cold[["iter_count"]]

  # Re-derive the projected start that fold i received (carried-over duals of
  # fold i-1 on the common rows, through Algorithm 1) and measure it.
  resid <- boxviol <- numeric(K - 1L)
  eq_tol <- 0
  for (i in 2:K) {
    ids  <- folds$splits[[i]]$in_id
    prev <- folds$splits[[i - 1L]]$in_id
    y_i  <- rsample::analysis(folds$splits[[i]])[["y"]]
    common <- intersect(prev, ids)
    a0 <- s0 <- numeric(length(ids))
    a0[match(common, ids)] <- res_warm$fit[[i - 1L]][["alpha"]][match(common, prev)]
    s0[match(common, ids)] <- res_warm$fit[[i - 1L]][["alpha_star"]][match(common, prev)]
    C_k <- 100 * C / y_i
    ws  <- .warm_start_init(a0, s0, length(y_i), C_k)
    resid[i - 1L]   <- abs(sum(ws[["alpha"]] - ws[["alpha_star"]]))
    boxviol[i - 1L] <- max(0, ws[["alpha"]] - C_k, -ws[["alpha"]],
                           ws[["alpha_star"]] - C_k, -ws[["alpha_star"]])
    eq_tol <- max(eq_tol, 1e-9 * max(C_k))
  }
  diag_txt <- .cv_diag(iter_warm, iter_cold, resid, boxviol, eq_tol)

  # (a) Both runs converged on every fold.
  conv <- function(res) vapply(res$fit, function(f) isTRUE(f[["converged"]]), logical(1L))
  expect_true(all(conv(res_warm)), info = diag_txt)
  expect_true(all(conv(res_cold)), info = diag_txt)

  # (b) The projected start is feasible: equality to 1e-9 * max(C_k) (the
  # tolerance .warm_start_init itself enforces; measured ~1e-13 here) and the
  # per-sample box exactly.
  expect_lte(max(resid), eq_tol, label = "warm-start equality residual")
  expect_lte(max(boxviol), 0, label = "warm-start box violation")

  # (c) Warm and cold land at the same solution to within the solver's
  # tolerance ball. Dual objective f = 1/2 b'Ob - y'b + (eps/100) y'(a + a*),
  # b = a - a* (its gradient reproduces tau_alpha / tau_alphastar in
  # smo_solve.R). Measured locally: max relative objective gap 6e-6, max
  # prediction gap 6.4e-3 * mean(y). Bounds are ~16x and ~4x those, and sit
  # well below the 2e-1 divergence of a fit that did not converge
  # (helper-fp-tiers.R, PSVR_MARGINAL_TOL).
  obj_gap <- pred_gap <- numeric(K)
  for (i in seq_len(K)) {
    sp <- folds$splits[[i]]
    X_i <- as.matrix(rsample::analysis(sp)[, xv, drop = FALSE])
    y_i <- rsample::analysis(sp)[["y"]]
    X_t <- as.matrix(rsample::assessment(sp)[, xv, drop = FALSE])
    O   <- kernel_matrix(kern, X_i)
    dual <- function(f) {
      b <- f[["alpha"]] - f[["alpha_star"]]
      0.5 * sum(b * (O %*% b)) - sum(y_i * b) +
        (eps / 100) * sum(y_i * (f[["alpha"]] + f[["alpha_star"]]))
    }
    fw <- res_warm$fit[[i]]; fc <- res_cold$fit[[i]]
    obj_gap[i]  <- abs(dual(fw) - dual(fc)) / abs(dual(fc))
    pred_gap[i] <- max(abs(predict(fw, X_t) - predict(fc, X_t))) / mean(y_i)
  }
  expect_lte(max(obj_gap),  1e-4,
             label = sprintf("max relative dual-objective gap warm vs cold (%.2e)", max(obj_gap)))
  expect_lte(max(pred_gap), 2.5e-2,
             label = sprintf("max prediction gap / mean(y), warm vs cold (%.2e)", max(pred_gap)))

  # (d) Warm starting must not make later folds materially more expensive.
  # This is the ONLY assertion that can detect "warm starting is not
  # helping". Band kept at 1.10: F7 (block-k=4, default on) compresses the
  # F5 headroom, locally warm/cold = 0.92, and no derivation of a wider
  # number exists -- widening it would hide exactly the CI signal (1.17).
  # Thresholds here predate the corrected projection; see PSVR_STATUS.md 11.5.
  #
  # The deterministic flag checks come BEFORE the skip so they still run on
  # CRAN; skip_on_cran() ends the block, and only (d) lies beyond it.
  expect_false(res_warm$warm_started[1L])
  expect_true(all(res_warm$warm_started[-1L]))

  # Skipped on CRAN, kept locally and in CI: the warm/cold iteration ratio
  # disperses across machines (the SMO core's matvec goes through BLAS dgemv;
  # BLAS as the cause is inferred, the dispersion itself is measured).
  # Measured values of this very ratio: 0.919 locally, 1.146 and 1.173 on two
  # OpenBLAS ubuntu CI runs
  # (PSVR_STATUS.md 21.1) -- the cold iteration counts were identical across
  # those runs, the warm ones were not (fold 3: 12387 vs 12895). The 1.10 band
  # was fitted to one machine, not derived, so a CRAN machine has no reason to
  # land inside it.
  skip_on_cran()
  sum_warm <- sum(iter_warm[-1L])
  sum_cold <- sum(iter_cold[-1L])
  expect(sum_warm <= sum_cold * 1.10,
         sprintf(paste0("F5+F7 interaction: warm-start gain compressed when block-k=4 active ",
                        "(Theorem 5 and Theorem 7 do not compose multiplicatively in CV; T7 dominates ",
                        "and small warm-start perturbation cost remains). See paper TODO #10.\n",
                        "warm sum over folds 2..K = %d, cold = %d, ratio %.3f > 1.10.\n%s"),
                 as.integer(sum_warm), as.integer(sum_cold), sum_warm / sum_cold, diag_txt))
})

# ---- 3. rsample::vfold_cv integration works -------------------------------

test_that("psvr_cv() accepts an rsample::rset (vfold_cv)", {
  skip_if_no_rsample()
  d     <- make_fixture()
  folds <- rsample::vfold_cv(d, v = 4L)
  res   <- psvr_cv(folds, X_var = c("x1", "x2", "x3"), y_var = "y",
                   kernel = make_kernel("rbf", sigma = 1),
                   C = 10, eps = 5)
  expect_equal(nrow(res), 4L)
  expect_true(all(vapply(res$fit, inherits, logical(1L), "psvr_mape")))
})

# ---- 4. List-of-tuples integration works ---------------------------------

test_that("psvr_cv() accepts a plain list of (analysis, assessment) tuples", {
  testthat::skip_if_not_installed("tibble")
  d  <- make_fixture()
  i1 <- 1:40; i2 <- 41:80
  splits <- list(
    list(analysis = d[i1, ], assessment = d[i2, ], row_ids = i1),
    list(analysis = d[i2, ], assessment = d[i1, ], row_ids = i2)
  )
  res <- psvr_cv(splits, X_var = c("x1", "x2", "x3"), y_var = "y",
                 kernel = make_kernel("rbf", sigma = 1),
                 C = 10, eps = 5,
                 warm_start = FALSE)
  expect_equal(nrow(res), 2L)
  expect_true(all(vapply(res$fit, inherits, logical(1L), "psvr_mape")))
})

# ---- 5. Strict error: `loss` is not an argument ---------------------------
# This block used to pin the message "only supports `loss = \"mape\"`". It is
# REPOINTED, not deleted: the limitation it guards is unchanged, only the
# vocabulary moved. psvr_cv() forwards to psvr_mape(), which has no `loss`
# formal, so `loss` is rejected outright rather than compared against "rmspe".
#
# The message must read NOT YET, not NEVER. psvr_cv() is MAPE-only because
# only .fit_mape() was ever wired to it, not because LS-SVR resists
# cross-validation -- it cross-validates fine, it just has no SMO state to
# carry between folds. Both halves of that are asserted below so neither can
# drift into the other.

test_that("psvr_cv() rejects `loss` and says the limitation is not permanent", {
  skip_if_no_rsample()
  d     <- make_fixture()
  folds <- rsample::vfold_cv(d, v = 2L)

  err <- expect_error(
    psvr_cv(folds, X_var = c("x1", "x2", "x3"), y_var = "y",
            loss = "rmspe", kernel = make_kernel("rbf", sigma = 1),
            gamma = 100)
  )
  expect_match(conditionMessage(err), "currently supports MAPE only")
  expect_match(conditionMessage(err), "not implemented")

  # Rejected whatever the value -- including the one that used to be correct.
  expect_error(
    psvr_cv(folds, X_var = c("x1", "x2", "x3"), y_var = "y",
            loss = "mape", kernel = make_kernel("rbf", sigma = 1),
            C = 10, eps = 5),
    "`loss` is not an"
  )
})

# ---- 6. Cold and warm produce identical fold-1 fits -----------------------

test_that("psvr_cv() fold-1 fit is identical whether warm_start is TRUE or FALSE", {
  skip_if_no_rsample()
  d     <- make_fixture()
  folds <- rsample::vfold_cv(d, v = 3L)

  res_warm <- psvr_cv(folds, X_var = c("x1", "x2", "x3"), y_var = "y",
                      kernel = make_kernel("rbf", sigma = 1),
                      C = 10, eps = 5,
                      warm_start = TRUE)
  res_cold <- psvr_cv(folds, X_var = c("x1", "x2", "x3"), y_var = "y",
                      kernel = make_kernel("rbf", sigma = 1),
                      C = 10, eps = 5,
                      warm_start = FALSE)

  expect_equal(res_warm$predictions[[1L]], res_cold$predictions[[1L]],
               tolerance = 1e-12)
  expect_equal(res_warm$iter_count[1L],    res_cold$iter_count[1L])
  expect_false(res_warm$warm_started[1L])
})

# ---- 7. New-samples-only projection: fold-2+ benefits from warm-start -----

test_that("psvr_cv() warm-start reduces fold-2+ iters below fold-1 cold-start", {
  skip_if_no_rsample()
  d     <- make_fixture()
  folds <- rsample::vfold_cv(d, v = 5L)

  res <- psvr_cv(folds, X_var = c("x1", "x2", "x3"), y_var = "y",
                 kernel = make_kernel("rbf", sigma = 1),
                 C = 10, eps = 5,
                 warm_start = TRUE)

  # Fold 1 is cold-start; folds 2..K are warm.  Round-2 new-samples-only
  # projection should keep folds 2..K well under fold-1's iter count.
  fold1 <- res$iter_count[1L]
  others <- res$iter_count[-1L]
  expect_true(median(others) < fold1,
              info = sprintf("fold1=%d, median(folds 2..K)=%g",
                             fold1, median(others)))
})

# ---- 8. Missing X_var / y_var gives an informative error ------------------

test_that("psvr_cv() errors when X_var or y_var is missing", {
  testthat::skip_if_not_installed("tibble")
  d <- make_fixture()
  splits <- list(list(analysis = d[1:40, ], assessment = d[41:80, ]))
  expect_error(
    psvr_cv(splits, kernel = make_kernel("rbf", sigma = 1),
            C = 10, eps = 5),
    "requires `X_var`"
  )
})
