# Non-finite input must be refused with an error, never fitted.
#
# Before this check, y = Inf returned a "fit" with converged = TRUE (a [0, 0]
# dual box pins every alpha to zero), and a NaN / Inf in X reached an
# out-of-bounds index in the shared SMO core (PSVR_STATUS.md 17.1). A separate
# file, not a case in an existing one: it must not sit against a protected
# snapshot baseline.

set.seed(2026)
N <- 30L
X <- matrix(rnorm(N * 2L), N, 2L)
y <- rlnorm(N)
K <- make_kernel("rbf", sigma = 1)

test_that("a non-finite target is rejected by both public fitters", {
  for (bad in c(Inf, NaN, NA_real_)) {
    yb <- y
    yb[5L] <- bad
    expect_error(psvr_mape(X, yb, kernel = K, C = 10, eps = 5),
                 "not finite")
    expect_error(psvr_rmspe(X, yb, kernel = K, gamma = 1),
                 "not finite")
  }
})

test_that("engine = \"r\" refuses non-finite X with the same error as engine = \"rcpp\"", {
  # The check used to sit after the engine dispatch in .smo_solve(), so the R
  # reference engine skipped it and failed later with an index error
  # ("argument is of length zero" for Inf, "NAs are not allowed in subscripted
  # assignments" for NaN). Both engines, both SMO-backed models, all three bad
  # values, and the message must be IDENTICAL, not merely matching a regex.
  msg <- function(...) tryCatch({ psvr_mape(...); NA_character_ },
                                error = function(e) conditionMessage(e))
  for (bad in c(NaN, Inf, -Inf)) {
    Xb <- X
    Xb[5L, 1L] <- bad
    for (st in c("none", "even", "odd")) {
      m_rcpp <- msg(Xb, y, sym_type = st, kernel = K, C = 10, eps = 5, engine = "rcpp")
      m_r    <- msg(Xb, y, sym_type = st, kernel = K, C = 10, eps = 5, engine = "r")
      expect_match(m_r, "non-finite")
      expect_identical(m_r, m_rcpp)
    }
  }
})

test_that("a non-finite entry in X is rejected before the SMO core runs", {
  for (bad in c(NaN, Inf, -Inf)) {
    Xb <- X
    Xb[5L, 1L] <- bad
    expect_error(psvr_mape(Xb, y, kernel = K, C = 10, eps = 5),
                 "non-finite")
  }
  Xb <- X
  Xb[5L, 1L] <- NaN
  expect_error(psvr_mape(Xb, y, sym_type = "even", kernel = K, C = 10, eps = 5),
               "non-finite")
})

# The two least-squares fitters solve with base::solve(), which does not fail
# on a non-finite system: before this check they returned a fit whose alpha and
# b were all NaN. Same message as the MAPE fitters.
test_that("a non-finite entry in X is rejected by the LS-SVR fitters, plain and symmetric", {
  for (bad in c(NaN, Inf, -Inf)) {
    Xb <- X
    Xb[5L, 1L] <- bad
    expect_error(psvr_rmspe(Xb, y, kernel = K, gamma = 1), "non-finite")
    expect_error(psvr_rmspe(Xb, y, sym_type = "even", kernel = K, gamma = 1),
                 "non-finite")
  }
})

test_that("a non-finite entry in X is rejected by the LS-SVR fitters under odd symmetry and both preconditioner settings", {
  Xb <- X
  Xb[5L, 1L] <- NaN
  Kp <- make_kernel("polynomial", degree = 2L)
  expect_error(psvr_rmspe(Xb, y, sym_type = "odd", kernel = Kp, gamma = 1),
               "non-finite")
  expect_error(psvr_rmspe(Xb, y, kernel = K, gamma = 1, precondition = "never"),
               "non-finite")
  expect_error(psvr_rmspe(Xb, y, kernel = K, gamma = 1, precondition = "always"),
               "non-finite")
})

test_that("finite input still fits on all four models (control)", {
  expect_s3_class(psvr_mape(X, y, kernel = K, C = 10, eps = 5), "psvr_mape")
  expect_s3_class(psvr_mape(X, y, sym_type = "even", kernel = K, C = 10, eps = 5),
                  "psvr_mape_sym")
  f3 <- psvr_rmspe(X, y, kernel = K, gamma = 1)
  f4 <- psvr_rmspe(X, y, sym_type = "even", kernel = K, gamma = 1)
  expect_true(all(is.finite(f3[["alpha"]])))
  expect_true(all(is.finite(f4[["alpha"]])))
})

test_that("Model 1 with solver = 'osqp' gives the same non-finite-X error as solver = 'smo'", {
  skip_if_not_installed("osqp")
  msg <- function(Xb, solver) {
    tryCatch({
      psvr_mape(Xb, y, kernel = K, C = 10, eps = 5, solver = solver)
      NA_character_
    }, error = conditionMessage)
  }
  for (bad in c(NaN, Inf, -Inf)) {
    Xb <- X
    Xb[5L, 1L] <- bad
    m_smo <- msg(Xb, "smo")
    expect_match(m_smo, "non-finite")
    expect_identical(msg(Xb, "osqp"), m_smo)
  }
})
