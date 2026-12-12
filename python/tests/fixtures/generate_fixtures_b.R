#!/usr/bin/env Rscript
# Part-B reference fixtures for the psvr Python port: the functional layer that
# sits between the kernel and the solver.
#
#   proj/   Algorithm 1 (.warm_start_init): PRE-projection inputs and R's output.
#           Hand-built cases, a random search that keeps one case per control-flow
#           branch, and the real starts psvr_cv() hands to the solver.
#   spec/   Algorithm 2 (.adaptive_spectral_shift): input matrix, mu, both Rayleigh
#           estimates (as binary64 in the .bin, not text), branch, iteration counts.
#   ls/     Models 3 and 4: the bordered system R assembles, intercepted at the
#           solve() call, plus R's solution; and R's own fitted values.
#
# Usage (repo root):   R_LIBS=<scratch lib with psvr HEAD> \
#                      Rscript python/tests/fixtures/generate_fixtures_b.R
#
# Output (next to this script): psvr_fixtures_b.bin / psvr_fixtures_b.json.
# psvr_fixtures.{bin,json} (Phase 1) are NOT touched; a regeneration of this
# file cannot alter them.

script_dir <- local({
  a <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  if (length(a)) dirname(normalizePath(sub("^--file=", "", a[1]))) else getwd()
})
repo_root <- normalizePath(file.path(script_dir, "..", "..", ".."))
suppressPackageStartupMessages(library(psvr))
source(file.path(script_dir, "fixture_common.R"))
fx_guard_version(repo_root)

reg <- fx_registry()
put <- reg$put
meta <- list(proj_cases = list(), spec_cases = list(), ls_cases = list())

# =============================================================================
# proj/ : Algorithm 1
# =============================================================================
ws_fn <- psvr:::.warm_start_init

# An independent transcription of the control flow of .warm_start_init, used ONLY
# to label which branch a case exercises. Every case asserts that it reproduces
# the package function's output bit for bit, so a mislabel cannot survive.
ws_trace <- function(alpha0, alpha_star0, C_k) {
  g <- function(lambda) {
    sum(pmin(pmax(alpha0      - lambda, 0), C_k)) -
    sum(pmin(pmax(alpha_star0 + lambda, 0), C_k))
  }
  lo <- -max(0, max(alpha_star0)); hi <- max(0, max(alpha0))
  iters <- 0L; branch <- NA_character_
  if (g(lo) <= 0) { lambda <- lo; branch <- "lo" }
  else if (g(hi) >= 0) { lambda <- hi; branch <- "hi" }
  else {
    branch <- "bisect"
    for (it in seq_len(200L)) {
      mid <- 0.5 * (lo + hi)
      if (mid <= lo || mid >= hi) break
      iters <- it
      if (g(mid) > 0) lo <- mid else hi <- mid
    }
    lambda <- 0.5 * (lo + hi)
  }
  lambda_bisect <- lambda
  a_arg <- alpha0 - lambda; s_arg <- alpha_star0 + lambda
  free_a <- a_arg > 0 & a_arg < C_k; free_s <- s_arg > 0 & s_arg < C_k
  n_free <- sum(free_a) + sum(free_s)
  polish <- if (n_free == 0L) "n_free_0" else "rejected"
  if (n_free > 0L) {
    lambda_p <- ((sum(alpha0[free_a]) + sum(C_k[a_arg >= C_k])) -
                 (sum(alpha_star0[free_s]) + sum(C_k[s_arg >= C_k]))) / n_free
    ap <- alpha0 - lambda_p; sp <- alpha_star0 + lambda_p
    if (identical(ap > 0 & ap < C_k, free_a) && identical(sp > 0 & sp < C_k, free_s)) {
      lambda <- lambda_p; polish <- "accepted"
    }
  }
  list(alpha = pmin(pmax(alpha0 - lambda, 0), C_k),
       alpha_star = pmin(pmax(alpha_star0 + lambda, 0), C_k),
       lambda = lambda, lambda_bisect = lambda_bisect, branch = branch,
       bisect_iters = iters, cap200 = (branch == "bisect" && iters >= 200L),
       polish = polish, n_free = n_free)
}

proj_add <- function(name, alpha0, alpha_star0, C_k, note, source = "synthetic") {
  N <- length(C_k)
  # `warm_start_check = FALSE` where x0 is outside the box is not needed: the
  # check inspects the PROJECTED point, which is always inside it.
  res <- ws_fn(alpha0, alpha_star0, N, C_k, warm_start_check = TRUE)
  tr  <- ws_trace(alpha0, alpha_star0, C_k)
  stopifnot(identical(res[["alpha"]], tr$alpha), identical(res[["alpha_star"]], tr$alpha_star))
  put(sprintf("proj/%s/alpha0", name), alpha0)
  put(sprintf("proj/%s/alpha_star0", name), alpha_star0)
  put(sprintf("proj/%s/C_k", name), C_k)
  put(sprintf("proj/%s/alpha", name), res[["alpha"]])
  put(sprintf("proj/%s/alpha_star", name), res[["alpha_star"]])
  put(sprintf("proj/%s/lambda", name), c(tr$lambda, tr$lambda_bisect))
  meta$proj_cases[[name]] <<- list(
    N = N, note = note, source = source,
    violation = sum(alpha0) - sum(alpha_star0),
    in_box = all(alpha0 >= 0 & alpha0 <= C_k & alpha_star0 >= 0 & alpha_star0 <= C_k),
    branch = tr$branch, bisect_iters = tr$bisect_iters, cap200 = tr$cap200,
    polish = tr$polish, n_free = tr$n_free,
    eq_resid_after = abs(sum(res[["alpha"]] - res[["alpha_star"]])))
  invisible(tr)
}

mk_Ck <- function(N, seed, C = 10, spread = "lognorm") {
  set.seed(seed)
  y <- switch(spread, lognorm = exp(rnorm(N)) + 0.05, extreme = exp(1.6 * rnorm(N)) + 0.01,
              smooth = 1 + runif(N))
  100 * C / y
}

set.seed(4401)
N <- 40; Ck <- mk_Ck(N, 4402)
# interior violations: both signs, nothing near the box
a0 <- runif(N, 0, 0.30) * Ck; s0 <- runif(N, 0, 0.10) * Ck
proj_add("pos_violation_interior", a0, s0, Ck, "sum(alpha) > sum(alpha*), no box contact")
a0 <- runif(N, 0, 0.10) * Ck; s0 <- runif(N, 0, 0.30) * Ck
proj_add("neg_violation_interior", a0, s0, Ck, "sum(alpha) < sum(alpha*), no box contact")
# box binds: the correction is larger than the free capacity of many entries
a0 <- runif(N, 0.85, 1.0) * Ck; s0 <- runif(N, 0, 0.05) * Ck
proj_add("box_binds_pos", a0, s0, Ck, "large positive violation; alpha entries saturate/clip")
a0 <- runif(N, 0, 0.05) * Ck; s0 <- runif(N, 0.85, 1.0) * Ck
proj_add("box_binds_neg", a0, s0, Ck, "large negative violation; alpha* entries saturate/clip")
# the case the pre-0.0.2.9010 shift-then-clip destroyed: half the samples are
# new (zero), the retained half carries a POSITIVE violation
a0 <- c(runif(N / 2, 0.2, 0.6) * Ck[1:(N / 2)], numeric(N / 2)); s0 <- c(runif(N / 2, 0, 0.1) * Ck[1:(N / 2)], numeric(N / 2))
proj_add("new_samples_zero_pos", a0, s0, Ck, "psvr_cv-shaped: new samples zero, retained half violates positively")
a0 <- c(runif(N / 2, 0, 0.1) * Ck[1:(N / 2)], numeric(N / 2)); s0 <- c(runif(N / 2, 0.2, 0.6) * Ck[1:(N / 2)], numeric(N / 2))
proj_add("new_samples_zero_neg", a0, s0, Ck, "as above, negative violation")
v <- runif(N, 0, 0.4) * Ck
proj_add("already_feasible", v, v, Ck, "x0 feasible: lambda* = 0, bisection converges onto 0 geometrically (200-iteration cap)")
vz <- runif(N, 0, 0.4) * Ck; vz[sample(N, 15)] <- 0
proj_add("feasible_with_zeros", vz, rev(vz), Ck, "x0 feasible (alpha* = rev(alpha)) with exact zeros")
# The 200-iteration cap of the bisection can only bind when the initial bracket is
# ~1e40 or more times wider than the root's own scale, i.e. only for a start far outside the box.
a0 <- runif(N, 0, 0.2) * Ck; a0[5] <- 1e60; s0 <- runif(N, 0, 0.1) * Ck
proj_add("cap200_huge_outside_box", a0, s0, Ck, "alpha0[5] = 1e60: bracket 1e60 wide, 200 halvings do not collapse it; the closed-form polish finishes the job")
proj_add("zeros", numeric(N), numeric(N), Ck, "x0 = 0: g(lo) = 0 -> lambda = lo")
a0 <- runif(N, 0, 0.2) * Ck; a0[c(3, 17)] <- 2.5 * Ck[c(3, 17)]; s0 <- runif(N, 0, 0.1) * Ck
proj_add("outside_box_above", a0, s0, Ck, "alpha0 > C_k on two entries (x0 outside the box)")
a0 <- runif(N, -0.2, 0.3) * Ck; s0 <- runif(N, -0.1, 0.2) * Ck
proj_add("outside_box_negative", a0, s0, Ck, "negative entries in both vectors")
proj_add("all_at_upper_bound", Ck, Ck, Ck, "alpha = alpha* = C_k: feasible, every variable saturated")
Ck_e <- mk_Ck(60, 4410, spread = "extreme")
a0 <- runif(60, 0, 0.5) * Ck_e; s0 <- runif(60, 0, 0.2) * Ck_e
proj_add("extreme_y_box", a0, s0, Ck_e, "C_k spans ~4 orders of magnitude (y in 0.01..~100)")
proj_add("tiny_N1", 0.3, 0.1, 5, "N = 1")

# Random search: keep the first case that lands in each control-flow category
# that the hand-built cases did not reach, so every branch has a fixture.
want <- c("polish_rejected", "n_free_0_after_bisect", "branch_hi")
have <- character()
cats <- function(tr) {
  c(if (tr$polish == "rejected") "polish_rejected",
    if (tr$polish == "n_free_0" && tr$branch == "bisect") "n_free_0_after_bisect",
    if (tr$branch == "hi") "branch_hi")
}
set.seed(4499)
found <- list()
for (trial in 1:60000) {
  if (all(want %in% have)) break
  Nn <- sample(c(1:12, 20, 33), 1)
  Cn <- mk_Ck(Nn, 1000L + trial, spread = sample(c("lognorm", "extreme", "smooth"), 1))
  mode <- sample(5, 1)
  qa <- if (mode == 1) runif(Nn, -0.3, 1.4) else if (mode == 2) round(runif(Nn, 0, 1) * 3) / 3 else runif(Nn, 0, 1)
  qs <- if (mode == 1) runif(Nn, -0.3, 1.4) else if (mode == 2) round(runif(Nn, 0, 1) * 3) / 3 else runif(Nn, 0, 1)
  if (mode == 3) { qa[sample(Nn, ceiling(Nn / 2))] <- 0 }
  if (mode == 4) { qa <- ifelse(runif(Nn) < 0.5, 0, 1); qs <- ifelse(runif(Nn) < 0.5, 0, 1) }
  # feasible start with exact zeros: lambda* = 0 sits where g is NOT flat
  if (mode == 5) { qa <- runif(Nn) * (runif(Nn) < 0.6); qs <- rev(qa) }
  a0 <- qa * Cn; s0 <- qs * Cn
  tr <- tryCatch(ws_trace(a0, s0, Cn), error = function(e) NULL)
  if (is.null(tr)) next
  for (cname in setdiff(cats(tr), have)) {
    found[[cname]] <- list(a0 = a0, s0 = s0, Cn = Cn, trial = trial)
    have <- c(have, cname)
  }
}
cat("random-search categories reached:", paste(have, collapse = ", "), "\n")
cat("random-search categories NOT reached:", paste(setdiff(want, have), collapse = ", "), "\n")
for (cname in names(found)) {
  f <- found[[cname]]
  ok <- tryCatch({ proj_add(paste0("search_", cname), f$a0, f$s0, f$Cn,
                            sprintf("random search (trial %d): first case landing in '%s'", f$trial, cname),
                            source = "random_search"); TRUE }, error = function(e) { cat("  skipped", cname, ":", conditionMessage(e), "\n"); FALSE })
}
meta$proj_search_coverage <- list(reached = as.list(have), not_reached = as.list(setdiff(want, have)))

# Closes the loop with Phase 1: the pre-projection vectors behind the Phase-1 fixture
# m1_rbf_warm (which stored only the PROJECTED ones). Same construction as
# generate_fixtures.R: ds1 = mk_data(7, 100, 4, "smooth"); a fit with C = 2 provides the duals.
mk_data1 <- function(seed, N, P) {
  set.seed(seed)
  X <- matrix(runif(N * P, -2, 2), N, P)
  y <- as.numeric(exp(0.4 * X[, 1] - 0.3 * X[, 2]^2) + 1 + 0.05 * rnorm(N))
  list(X = X, y = y)
}
ds1 <- mk_data1(7L, 100L, 4L)
base1 <- suppressWarnings(psvr:::.fit_mape(X = ds1$X, y = ds1$y, kernel = psvr:::make_kernel("rbf", sigma = 1.5),
                                            C = 2, eps = 5, max_iter = 100000L, block_k4_enabled = TRUE))
NS <- nrow(ds1$X)
proj_add("phase1_m1_rbf_warm_pre", 0.3 * base1[["alpha"]],
         0.3 * base1[["alpha_star"]] + 0.01 * (seq_len(NS) %% 7L), 100 * 10 / ds1$y,
         "pre-projection vectors of the Phase-1 fixture m1_rbf_warm (ds1, C = 10 box)", source = "phase1_loop")
put("proj/phase1_m1_rbf_warm_pre/X", ds1$X); put("proj/phase1_m1_rbf_warm_pre/y", ds1$y)

# Real starts: what psvr_cv() actually hands to the solver. .warm_start_init is
# wrapped so every call records its inputs and result.
rec <- list()
ws_wrapper <- function(alpha_init, alpha_star_init, N, C_k, warm_start_check = TRUE) {
  r <- ws_fn(alpha_init, alpha_star_init, N, C_k, warm_start_check = warm_start_check)
  rec[[length(rec) + 1L]] <<- list(a0 = alpha_init, s0 = alpha_star_init, Ck = C_k, res = r)
  r
}
utils::assignInNamespace(".warm_start_init", ws_wrapper, ns = "psvr")
on.exit(utils::assignInNamespace(".warm_start_init", ws_fn, ns = "psvr"), add = TRUE)

cv_data <- function(seed, N, ymode) {
  set.seed(seed)
  d <- data.frame(x1 = runif(N, -2, 2), x2 = runif(N, -2, 2), x3 = runif(N, -2, 2))
  d$y <- switch(ymode,
    smooth  = exp(0.4 * d$x1 - 0.3 * d$x2^2) + 1 + 0.05 * rnorm(N),
    lognorm = exp(rnorm(N)) + 0.05)
  d
}
cv_cases <- list(
  cv_m1_rbf    = list(seed = 71, N = 90, ymode = "smooth",  v = 5, sym = "none", C = 10, eps = 5),
  cv_m1_lognorm = list(seed = 72, N = 90, ymode = "lognorm", v = 5, sym = "none", C = 10, eps = 5),
  cv_m2_even   = list(seed = 73, N = 90, ymode = "smooth",  v = 4, sym = "even", C = 10, eps = 5))
for (cn in names(cv_cases)) {
  cs <- cv_cases[[cn]]
  d <- cv_data(cs$seed, cs$N, cs$ymode)
  set.seed(cs$seed + 1000L)
  folds <- rsample::vfold_cv(d, v = cs$v)
  rec <- list()
  res <- suppressWarnings(psvr::psvr_cv(folds, X_var = c("x1", "x2", "x3"), y_var = "y",
                                        kernel = psvr:::make_kernel("rbf", sigma = 1.5),
                                        C = cs$C, eps = cs$eps, sym_type = cs$sym))
  stopifnot(length(rec) == cs$v - 1L)   # folds 2..v are warm-started
  for (k in seq_along(rec)) {
    r <- rec[[k]]
    tr <- ws_trace(r$a0, r$s0, r$Ck)
    stopifnot(identical(r$res[["alpha"]], tr$alpha), identical(r$res[["alpha_star"]], tr$alpha_star))
    nm <- sprintf("%s_fold%d", cn, k + 1L)
    put(sprintf("proj/%s/alpha0", nm), r$a0); put(sprintf("proj/%s/alpha_star0", nm), r$s0)
    put(sprintf("proj/%s/C_k", nm), r$Ck)
    # the training y of this fold, so a test can hand the start to the binding with the real box
    put(sprintf("proj/%s/y", nm), as.numeric(rsample::analysis(folds$splits[[k + 1L]])[["y"]]))
    put(sprintf("proj/%s/alpha", nm), r$res[["alpha"]]); put(sprintf("proj/%s/alpha_star", nm), r$res[["alpha_star"]])
    put(sprintf("proj/%s/lambda", nm), c(tr$lambda, tr$lambda_bisect))
    meta$proj_cases[[nm]] <- list(
      N = length(r$Ck), note = sprintf("psvr_cv() fold %d start (%s, vfold_cv v=%d)", k + 1L, cs$sym, cs$v),
      source = "psvr_cv", C = cs$C, eps = cs$eps, violation = sum(r$a0) - sum(r$s0),
      in_box = all(r$a0 >= 0 & r$a0 <= r$Ck & r$s0 >= 0 & r$s0 <= r$Ck),
      branch = tr$branch, bisect_iters = tr$bisect_iters, cap200 = tr$cap200, polish = tr$polish,
      n_free = tr$n_free, eq_resid_after = abs(sum(r$res[["alpha"]] - r$res[["alpha_star"]])))
  }
}
utils::assignInNamespace(".warm_start_init", ws_fn, ns = "psvr")

# =============================================================================
# spec/ : Algorithm 2
# =============================================================================
spec_fn <- psvr:::.adaptive_spectral_shift
spec_add <- function(name, Omega_in, note, raw = NULL, jitter = NULL, kernel = NULL, args = list(), X = NULL) {
  r <- do.call(spec_fn, c(list(Omega_in), args))
  stopifnot(is.matrix(r[["Omega_use"]]))
  put(sprintf("spec/%s/Omega_in", name), Omega_in)
  put(sprintf("spec/%s/out", name),
      c(r[["mu"]], r[["lambda_min_hat"]], r[["lambda_max_hat"]]))   # mu, lambda_min_hat, lambda_max_hat
  put(sprintf("spec/%s/n_iter", name), as.integer(r[["n_power_iterations"]]), "<i4")
  if (!is.null(raw)) put(sprintf("spec/%s/Omega_raw", name), raw)
  if (!is.null(X)) put(sprintf("spec/%s/X", name), X)
  # Omega_use must be Omega_in with mu added on the diagonal, nothing else.
  chk <- Omega_in; diag(chk) <- diag(chk) + r[["mu"]]
  if (r[["mu"]] != 0) stopifnot(identical(chk, r[["Omega_use"]])) else stopifnot(identical(Omega_in, r[["Omega_use"]]))
  meta$spec_cases[[name]] <<- list(
    N = nrow(Omega_in), note = note, branch = r[["branch_taken"]],
    n_power_iterations = as.list(r[["n_power_iterations"]]),
    jitter = jitter, kernel = kernel, args = args)
  invisible(r)
}

mk_X <- function(seed, N, p, scale = 1) { set.seed(seed); matrix(runif(N * p, -2, 2) * scale, N, p) }
kern <- list(
  rbf    = list(maker = function() psvr:::make_kernel("rbf", sigma = 1.5), desc = "rbf sigma=1.5"),
  lin    = list(maker = function() psvr:::make_kernel("linear"), desc = "linear"),
  poly2  = list(maker = function() psvr:::make_kernel("polynomial", degree = 2L, coef0 = 1), desc = "poly d=2 c=1"),
  poly2n = list(maker = function() psvr:::make_kernel("polynomial", degree = 2L, coef0 = -1), desc = "poly d=2 c=-1"),
  poly2m = list(maker = function() psvr:::make_kernel("polynomial", degree = 2L, coef0 = -0.1), desc = "poly d=2 c=-0.1"),
  poly3  = list(maker = function() psvr:::make_kernel("polynomial", degree = 3L, coef0 = 1), desc = "poly d=3 c=1"),
  poly3n = list(maker = function() psvr:::make_kernel("polynomial", degree = 3L, coef0 = -1), desc = "poly d=3 c=-1"),
  poly4  = list(maker = function() psvr:::make_kernel("polynomial", degree = 4L, coef0 = 1), desc = "poly d=4 c=1"))

spec_sym <- function(name, kname, a, N, p, seed, note, scale = 1) {
  X <- mk_X(seed, N, p, scale)
  raw <- psvr:::sym_kernel_matrix(kern[[kname]]$maker(), X, a)
  Om <- raw; diag(Om) <- diag(Om) + 0.5e-6        # Model 2's jitter, as .fit_mape_sym applies it
  spec_add(name, Om, note, raw = raw, jitter = 0.5e-6, X = X,
           kernel = list(name = kname, desc = kern[[kname]]$desc, a = a, N = N, p = p, seed = seed, scale = scale))
}
# PSD: no_shift expected
spec_sym("rbf_even_n100",  "rbf",  1L, 100, 4, 7,  "PSD, no_shift")
spec_sym("rbf_odd_n100",   "rbf", -1L, 100, 4, 7,  "odd rbf: Omega_s = (K - K*)/2 is indefinite in general")
spec_sym("rbf_even_n150",  "rbf",  1L, 150, 4, 11, "PSD, no_shift")
spec_sym("poly2_even_n100", "poly2", 1L, 100, 4, 7, "PSD, no_shift")
spec_sym("poly4_even_n100", "poly4", 1L, 100, 4, 7, "no_shift expected")
# Odd symmetry of odd-degree poly with c=1: PSD by the Schur product theorem, so no_shift (kept as controls)
spec_sym("poly3_odd_n40",  "poly3", -1L,  40, 3, 21, "odd, d=3: Omega_s = d^3 + 3d: indefinite")
spec_sym("poly3_odd_n80",  "poly3", -1L,  80, 3, 22, "same, N=80")
spec_sym("poly3_odd_n120", "poly3", -1L, 120, 4, 23, "same, N=120")
spec_sym("poly4_odd_n80",  "poly4", -1L,  80, 3, 24, "odd, d=4: Omega_s = 8d^3 + 8d")
spec_sym("poly2n_odd_n100", "poly2n", -1L, 100, 4, 7, "Omega_s = 2 c (x.x'), negative semidefinite: |lambda_min| > lambda_max")
# Schur: odd powers of the dot product are PSD, so poly3/poly4 odd (c=1) do NOT shift (see the cases above).
# With c = -1 the EVEN symmetrisation of d=3 is -(6 d^2 + 2): negative definite.
spec_sym("poly3n_even_n60", "poly3n",  1L, 60, 3, 28, "even, d=3, c=-1: Omega_s = -(6 d^2 + 2)/2, negative definite")
spec_sym("poly3n_odd_n60",  "poly3n", -1L, 60, 3, 28, "odd, d=3, c=-1: PSD, no_shift")
spec_sym("poly2m_odd_n60",  "poly2m", -1L,  60, 3, 25, "small |c|: shift magnitude ~ 0.2 * |lambda|")
spec_sym("poly2n_odd_scaled", "poly2n", -1L, 60, 3, 26, "features x10: lambda_min ~ -1e3", scale = 10)
# Degenerate branches
spec_sym("linear_even_n50", "lin", 1L, 50, 3, 27,
         "K* = -K bitwise, so Omega_s = 0 + jitter*I: Pass 2 operator is ~0 (degenerate branch)")
spec_sym("linear_odd_n50",  "lin", -1L, 50, 3, 27, "Omega_s = K (rank 3) + jitter: lambda_min ~ jitter")
spec_add("zero_matrix_direct", matrix(0, 6, 6), "Pass-1 early return (Av_norm < eps)")
set.seed(31)
W <- matrix(rnorm(50 * 50), 50, 50); W <- (W + t(W)) / sqrt(2 * 50)
spec_add("wigner_n50", W, "random symmetric indefinite (GOE-like): lambda_max ~ |lambda_min|")
spec_add("wigner_n50_T20", W, "same, T_pi = 20", args = list(T_pi = 20L))
spec_add("wigner_n50_delta", W, "same, delta_stab = 0.5", args = list(delta_stab = 0.5))
set.seed(32)
Q <- qr.Q(qr(matrix(rnorm(40 * 40), 40, 40))); L <- c(5, 3, 2, rep(1, 36), 0.8)
spec_add("psd_known_spectrum", Q %*% (L * t(Q)), "PSD with lambda_min = 0.8, lambda_max = 5")

# =============================================================================
# ls/ : Models 3 and 4
# =============================================================================
solve_cap <- NULL
cap_solve <- function(a, b, ...) { solve_cap <<- list(A = a, rhs = b); base::solve(a, b, ...) }
with_cap <- function(f) { environment(f) <- list2env(list(solve = cap_solve), parent = asNamespace("psvr")); f }
fit3 <- with_cap(psvr:::.fit_rmspe)
fit4 <- with_cap(psvr:::.fit_rmspe_sym)

ls_data <- function(seed, N, p, ymode) {
  set.seed(seed)
  X <- matrix(runif(N * p, -2, 2), N, p)
  y <- switch(ymode,
    smooth  = as.numeric(exp(0.4 * X[, 1] - 0.3 * X[, 2]^2) + 1 + 0.05 * rnorm(N)),   # ratio < 10
    lognorm = as.numeric(exp(1.0 * rnorm(N)) + 0.05),                                  # ratio > 10
    extreme = as.numeric(exp(1.6 * rnorm(N)) + 0.01))
  list(X = X, y = y)
}
ls_cases <- list(
  m3_rbf_smooth_auto   = list(m = 3, k = "rbf",   ds = c(41, 60, 3), ymode = "smooth",  gamma = 10,   prec = "auto"),
  m3_rbf_lognorm_auto  = list(m = 3, k = "rbf",   ds = c(42, 60, 3), ymode = "lognorm", gamma = 10,   prec = "auto"),
  m3_rbf_extreme_auto  = list(m = 3, k = "rbf",   ds = c(43, 80, 3), ymode = "extreme", gamma = 100,  prec = "auto"),
  m3_rbf_smooth_always = list(m = 3, k = "rbf",   ds = c(44, 60, 3), ymode = "smooth",  gamma = 0.5,  prec = "always"),
  m3_rbf_lognorm_never = list(m = 3, k = "rbf",   ds = c(45, 60, 3), ymode = "lognorm", gamma = 10,   prec = "never"),
  m3_poly3_lognorm_auto = list(m = 3, k = "poly3", ds = c(46, 60, 3), ymode = "lognorm", gamma = 1000, prec = "auto"),
  m3_linear_smooth_auto = list(m = 3, k = "lin",  ds = c(47, 50, 3), ymode = "smooth",  gamma = 10,   prec = "auto"),
  m3_rbf_thresh_numeric = list(m = 3, k = "rbf",  ds = c(48, 60, 3), ymode = "smooth",  gamma = 10,   prec = 1.5),
  m4_rbf_even_smooth   = list(m = 4, a = 1L,  k = "rbf",   ds = c(51, 60, 3), ymode = "smooth",  gamma = 10,  prec = "auto"),
  m4_rbf_odd_lognorm   = list(m = 4, a = -1L, k = "rbf",   ds = c(52, 60, 3), ymode = "lognorm", gamma = 10,  prec = "auto"),
  m4_poly3_odd_lognorm = list(m = 4, a = -1L, k = "poly3", ds = c(53, 60, 3), ymode = "lognorm", gamma = 100, prec = "auto"),
  m4_poly2_even_smooth = list(m = 4, a = 1L,  k = "poly2", ds = c(54, 60, 3), ymode = "smooth",  gamma = 10,  prec = "never"),
  m4_rbf_odd_extreme_always = list(m = 4, a = -1L, k = "rbf", ds = c(55, 80, 3), ymode = "extreme", gamma = 1000, prec = "always"),
  m4_linear_even_smooth = list(m = 4, a = 1L, k = "lin", ds = c(56, 50, 3), ymode = "smooth", gamma = 10, prec = "auto"))
for (cn in names(ls_cases)) {
  cs <- ls_cases[[cn]]
  d <- ls_data(cs$ds[1], cs$ds[2], cs$ds[3], cs$ymode)
  K <- kern[[cs$k]]$maker()
  solve_cap <- NULL
  fit <- if (cs$m == 3) fit3(d$X, d$y, K, cs$gamma, precondition = cs$prec)
         else           fit4(d$X, d$y, K, cs$gamma, a = cs$a, precondition = cs$prec)
  stopifnot(!is.null(solve_cap))
  raw <- if (cs$m == 3) psvr:::kernel_matrix(K, d$X) else psvr:::sym_kernel_matrix(K, d$X, cs$a)
  sol <- base::solve(solve_cap$A, solve_cap$rhs)
  stopifnot(identical(sol[2:length(sol)] / if (fit[["precondition_applied"]]) d$y else 1, fit[["alpha"]]) ||
            !fit[["precondition_applied"]])
  put(sprintf("ls/%s/X", cn), d$X); put(sprintf("ls/%s/y", cn), d$y)
  put(sprintf("ls/%s/Omega_raw", cn), raw)
  put(sprintf("ls/%s/A", cn), solve_cap$A); put(sprintf("ls/%s/rhs", cn), solve_cap$rhs)
  put(sprintf("ls/%s/sol", cn), as.numeric(sol))
  put(sprintf("ls/%s/alpha", cn), fit[["alpha"]]); put(sprintf("ls/%s/b", cn), fit[["b"]])
  put(sprintf("ls/%s/fitted", cn), fit[["fitted_values"]])
  put(sprintf("ls/%s/rcond", cn), rcond(solve_cap$A))
  meta$ls_cases[[cn]] <- list(
    model = cs$m, a = if (cs$m == 4) cs$a else NULL, kernel = cs$k, kernel_desc = kern[[cs$k]]$desc,
    N = nrow(d$X), p = ncol(d$X), seed = cs$ds[1], ymode = cs$ymode, gamma = cs$gamma,
    precondition = cs$prec, precondition_applied = fit[["precondition_applied"]],
    y_ratio = max(d$y) / min(d$y))
}

# .resolve_precondition decision table (exact boundary at ratio == 10)
rp <- psvr:::.resolve_precondition
y_at <- function(r) c(1, r)
rp_cases <- list(
  list(y = y_at(10), arg = "auto"), list(y = y_at(10 * (1 + 4 * .Machine$double.eps)), arg = "auto"),
  list(y = y_at(9.999), arg = "auto"), list(y = y_at(50), arg = "auto"),
  list(y = y_at(2), arg = "always"), list(y = y_at(1e6), arg = "never"),
  list(y = y_at(3), arg = 2), list(y = y_at(3), arg = 3), list(y = y_at(3), arg = 4))
meta$precondition_table <- lapply(rp_cases, function(cs)
  list(y = cs$y, arg = cs$arg, result = rp(cs$arg, cs$y)))

# ---- write ------------------------------------------------------------------
prov <- fx_provenance(repo_root, "python/tests/fixtures/generate_fixtures_b.R")
fx_write(reg, script_dir, "psvr_fixtures_b", prov, meta)
