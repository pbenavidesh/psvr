## Replication campaign, INSTRUMENT A -- the SHIPPED package, no build changes.
##
## Replaces single-draw efficiency figures (dev/bench-F4.R, bench-F5.R,
## bench-F7.R) with S replicated fixtures and a reported dispersion.
## See PSVR_STATUS.md (section "Replication campaign") for the design.
##
## Grid: warm_start {FALSE,TRUE} x block_k4_enabled {FALSE,TRUE} x N {300,1000}
## x S seeds; engine "rcpp"; 10-fold CV; RBF sigma = 1, C = 10, eps = 5;
## y ~ rlnorm(sdlog = 1.5), x ~ N(0, I_5).  Fixture generation order is
## identical to dev/bench-F7.R Part B (set.seed; y; X; vfold_cv), so
## seed 2026 reproduces the published fixture.
##
## Two passes, because iteration counts are deterministic and timing is not:
##   iter : iterations, convergence and accuracy for every cell x tolerance
##          (tol ladder); parallel over seeds; no timing is read from it.
##   time : >= 5 interleaved repetitions of every cell at the shipped tol,
##          SERIAL, meant to be run pinned:  taskset -c 4 Rscript ...
##          Asserts iteration counts equal the iter pass (determinism gate).
##
## Fold convention (one-ring THESIS_STATUS, Aug 9): fold 1 runs cold in every
## cell and has no predecessor, so every warm/cold ratio is taken over the
## NINE folds 2..10 on BOTH sides.  The 10-fold cumulative form is also kept,
## labelled, because it is what the published 1.949 / 1.755 are.
##
## Accuracy: dist = max_k |f_k - f*_k| / y_k over the fold's training set,
## f* from a cold tol = 1e-10 solve of the SAME fold problem (one reference per
## (N, seed, fold), shared by all cells and tolerances).
##
## Usage (all paths absolute or repo-relative; the package comes from --lib,
## default the installed one; NEVER devtools::load_all(), which would rebuild
## src/ in place):
##   Rscript dev/bench-replication.R --mode iter --S 10 --N 300 --out x.rds
##   taskset -c 4 Rscript dev/bench-replication.R --mode time --S 10 --N 300 \
##        --iter x.rds --out x_time.rds
##   Rscript dev/bench-replication.R --mode summary --iter x.rds [--time y.rds]

suppressPackageStartupMessages(library(parallel))

## ---- arguments --------------------------------------------------------------
parse_args <- function(a) {
  o <- list(mode = "iter", S = 30L, N = "300,1000", out = NULL, iter = NULL,
            time = NULL, lib = NULL, reps = 5L, cores = 10L, seed0 = 2026L,
            tols = "1e-2,1e-3,1e-4,1e-5", sha = NA_character_)
  i <- 1L
  while (i <= length(a)) {
    k <- sub("^--", "", a[i]); o[[k]] <- a[i + 1L]; i <- i + 2L
  }
  o$S <- as.integer(o$S); o$reps <- as.integer(o$reps)
  o$cores <- as.integer(o$cores); o$seed0 <- as.integer(o$seed0)
  o$N <- as.integer(strsplit(o$N, ",")[[1]])
  o$tols <- as.numeric(strsplit(o$tols, ",")[[1]])
  o
}
opt <- parse_args(commandArgs(trailingOnly = TRUE))
if (!is.null(opt$lib)) .libPaths(c(opt$lib, .libPaths()))
if (opt$mode != "summary") {
  suppressPackageStartupMessages({ library(psvr); library(rsample) })
}

CELLS <- expand.grid(warm = c(FALSE, TRUE), bk4 = c(FALSE, TRUE))
CELLS$id <- sprintf("w%d_b%d", CELLS$warm, CELLS$bk4)
TOL_SHIPPED <- 1e-3
MAX_ITER    <- 5000000L      # far above the shipped 1e5 cap; `converged` is recorded per fold
XV <- paste0("x", 1:5)

## ---- platform -----------------------------------------------------------------
sh <- function(cmd) tryCatch(trimws(paste(system(cmd, intern = TRUE, ignore.stderr = TRUE), collapse = " ")),
                             error = function(e) NA_character_)
platform_info <- function() {
  si <- sessionInfo()
  list(
    when     = format(Sys.time(), tz = "UTC", usetz = TRUE),
    cpu      = sh("lscpu | sed -n 's/^Model name: *//p'"),
    governor = sh("cat /sys/devices/system/cpu/cpu4/cpufreq/scaling_governor"),
    kernel   = sh("uname -sr"),
    glibc    = sh("ldd --version | head -1"),
    blas     = si$BLAS, lapack = si$LAPACK,
    r        = R.version.string,
    cxx      = sh("R CMD config CXX"),
    cxxflags = sh("R CMD config CXXFLAGS"),
    psvr     = as.character(packageVersion("psvr")),
    psvr_path = find.package("psvr"),
    psvr_sha = opt$sha,
    affinity = sh(sprintf("taskset -cp %d", Sys.getpid())),
    tmpdir   = Sys.getenv("TMPDIR"),
    blas_threads = Sys.getenv("OPENBLAS_NUM_THREADS")
  )
}

## ---- fixture (same order as bench-F7 make_cv_fixture) --------------------------
make_fixture <- function(N, seed, sdlog = 1.5) {
  set.seed(seed)
  d <- data.frame(y = rlnorm(N, sdlog = sdlog),
                  matrix(rnorm(N * 5), N, 5, dimnames = list(NULL, XV)))
  list(d = d, folds = vfold_cv(d, v = 10L), rho_y = max(d$y) / min(d$y))
}

quiet_cv <- function(folds, K, warm, bk4, tol = TOL_SHIPPED) {
  suppressMessages(withCallingHandlers(
    psvr_cv(folds, X_var = XV, y_var = "y", kernel = K, C = 10, eps = 5,
            warm_start = warm, block_k4_enabled = bk4, engine = "rcpp",
            tol = tol, max_iter = MAX_ITER),
    warning = function(w) {
      if (grepl("did not converge", conditionMessage(w), fixed = TRUE))
        invokeRestart("muffleWarning")
    }))
}

## ---- iteration / accuracy pass -----------------------------------------------
one_fixture_iter <- function(N, seed, tols) {
  K  <- make_kernel("rbf", sigma = 1)
  fx <- make_fixture(N, seed)
  nf <- nrow(fx$folds)
  ## references: one per fold, cold, tol 1e-10
  ref_f <- vector("list", nf); ref_it <- integer(nf); ref_conv <- logical(nf)
  for (i in seq_len(nf)) {
    tr <- rsample::analysis(fx$folds$splits[[i]])
    f  <- suppressWarnings(psvr_mape(as.matrix(tr[, XV]), tr$y, kernel = K, C = 10, eps = 5,
                                     tol = 1e-10, max_iter = MAX_ITER, block_k4_enabled = TRUE))
    ref_f[[i]] <- f[["fitted_values"]]; ref_it[i] <- f[["iterations"]]; ref_conv[i] <- isTRUE(f[["converged"]])
  }
  cells <- list()
  for (ci in seq_len(nrow(CELLS))) for (tol in tols) {
    r <- quiet_cv(fx$folds, K, CELLS$warm[ci], CELLS$bk4[ci], tol)
    dist <- vapply(seq_len(nf), function(i) {
      tr <- rsample::analysis(fx$folds$splits[[i]])
      max(abs(r$fit[[i]][["fitted_values"]] - ref_f[[i]]) / tr$y)
    }, numeric(1))
    cells[[sprintf("%s_t%g", CELLS$id[ci], tol)]] <- list(
      cell = CELLS$id[ci], tol = tol, iter = r$iter_count,
      conv = vapply(r$fit, function(f) isTRUE(f[["converged"]]), logical(1)), dist = dist)
  }
  list(N = N, seed = seed, rho_y = fx$rho_y,
       rho_train = vapply(seq_len(nf), function(i) { y <- rsample::analysis(fx$folds$splits[[i]])$y; max(y) / min(y) }, numeric(1)),
       ref_iter = ref_it, ref_conv = ref_conv, cells = cells)
}

## ---- timing pass -----------------------------------------------------------------
one_fixture_time <- function(N, seed, reps, iter_rec) {
  K  <- make_kernel("rbf", sigma = 1)
  fx <- make_fixture(N, seed)
  invisible(quiet_cv(fx$folds, K, FALSE, TRUE))            # warm-up, discarded
  out <- vector("list", reps * nrow(CELLS)); j <- 0L
  set.seed(seed + 1e6L)                                    # order shuffle only; fixture already built
  for (rep in seq_len(reps)) for (ci in sample(nrow(CELLS))) {
    gc(reset = TRUE, verbose = FALSE)
    t0 <- proc.time()[["elapsed"]]
    r  <- quiet_cv(fx$folds, K, CELLS$warm[ci], CELLS$bk4[ci])
    wall <- proc.time()[["elapsed"]] - t0
    j <- j + 1L
    out[[j]] <- list(cell = CELLS$id[ci], rep = rep, wall = wall,
                     fold_sec = r$elapsed_sec, iter = r$iter_count)
  }
  ## determinism gate: every repetition and the iteration pass must agree exactly
  ok <- vapply(out, function(o) {
    ref <- iter_rec$cells[[sprintf("%s_t%g", o$cell, TOL_SHIPPED)]]$iter
    identical(as.integer(o$iter), as.integer(ref))
  }, logical(1))
  list(N = N, seed = seed, runs = out, iter_identical = ok)
}

## ---- summary ------------------------------------------------------------------------
ci_ratio <- function(x) {            # mean and 95% t-interval of a vector of per-seed ratios
  x <- x[is.finite(x)]; n <- length(x); m <- mean(x); s <- sd(x)
  h <- qt(0.975, n - 1) * s / sqrt(n)
  c(n = n, mean = m, sd = s, lo = m - h, hi = m + h, median = median(x))
}
cell_iter <- function(rec, id, tol = TOL_SHIPPED) rec$cells[[sprintf("%s_t%g", id, tol)]]$iter

summarise_iter <- function(it) {
  rows <- list()
  for (N in sort(unique(vapply(it, `[[`, 0L, "N")))) {
    R <- Filter(function(r) r$N == N, it)
    f9 <- function(r, id) sum(cell_iter(r, id)[2:10])
    f10 <- function(r, id) sum(cell_iter(r, id))
    mk <- function(name, num, den) rows[[length(rows) + 1L]] <<- c(list(N = N, quantity = name),
                                                   as.list(ci_ratio(vapply(R, function(r) num(r) / den(r), 0))))
    ## warm/cold over the nine warm folds, per block-k4 setting
    mk("warm/cold, folds 2-10, bk4=OFF", function(r) f9(r, "w1_b0"), function(r) f9(r, "w0_b0"))
    mk("warm/cold, folds 2-10, bk4=ON ", function(r) f9(r, "w1_b1"), function(r) f9(r, "w0_b1"))
    ## block-k4 iteration reduction (cold / bk4 ... ), all ten folds, then 2-10
    mk("cold: iters(bk4 off)/iters(bk4 on), 10 folds", function(r) f10(r, "w0_b0"), function(r) f10(r, "w0_b1"))
    ## 2x2 factorial, 10-fold cumulative form (what the published 1.949 / 1.755 are)
    mk("2x2: B0/B3 = w0b0 / w1b1, 10-fold cum.", function(r) f10(r, "w0_b0"), function(r) f10(r, "w1_b1"))
    mk("2x2: B0/B1 warm alone, 10-fold cum.",    function(r) f10(r, "w0_b0"), function(r) f10(r, "w1_b0"))
    mk("2x2: B0/B2 bk4 alone, 10-fold cum.",     function(r) f10(r, "w0_b0"), function(r) f10(r, "w0_b1"))
    mk("2x2: B2/B3 warm marginal on bk4, 10-fold", function(r) f10(r, "w0_b1"), function(r) f10(r, "w1_b1"))
    mk("2x2: B0/B3 nine-fold form (folds 2-10)", function(r) f9(r, "w0_b0"), function(r) f9(r, "w1_b1"))
    mk("rho_y of fixture", function(r) r$rho_y, function(r) 1)
  }
  do.call(rbind.data.frame, lapply(rows, as.data.frame))
}

## ---- main ---------------------------------------------------------------------------------
if (opt$mode == "iter") {
  seeds <- opt$seed0 + seq_len(opt$S) - 1L
  jobs  <- expand.grid(N = opt$N, seed = seeds)
  t0 <- proc.time()[["elapsed"]]
  res <- mclapply(seq_len(nrow(jobs)), function(j) one_fixture_iter(jobs$N[j], jobs$seed[j], opt$tols),
                  mc.cores = opt$cores, mc.preschedule = FALSE)
  bad <- vapply(res, inherits, NA, "try-error")
  if (any(bad)) stop("fixtures failed: ", paste(which(bad), collapse = ","))
  saveRDS(list(platform = platform_info(), opt = opt, grid = list(N = opt$N, seeds = seeds, tols = opt$tols),
               elapsed_sec = proc.time()[["elapsed"]] - t0, iter = res), opt$out)
  cat(sprintf("iter pass: %d fixtures in %.1f s -> %s\n", length(res), proc.time()[["elapsed"]] - t0, opt$out))
} else if (opt$mode == "time") {
  it <- readRDS(opt$iter)$iter
  key <- function(r) paste(r$N, r$seed)
  idx <- setNames(it, vapply(it, key, ""))
  seeds <- opt$seed0 + seq_len(opt$S) - 1L
  jobs  <- expand.grid(N = opt$N, seed = seeds)
  res <- vector("list", nrow(jobs)); t0 <- proc.time()[["elapsed"]]
  for (j in seq_len(nrow(jobs))) {
    res[[j]] <- one_fixture_time(jobs$N[j], jobs$seed[j], opt$reps, idx[[paste(jobs$N[j], jobs$seed[j])]])
    cat(sprintf("  time N=%d seed=%d done (%.0f s elapsed)\n", jobs$N[j], jobs$seed[j], proc.time()[["elapsed"]] - t0))
  }
  saveRDS(list(platform = platform_info(), opt = opt, elapsed_sec = proc.time()[["elapsed"]] - t0, time = res), opt$out)
  cat(sprintf("time pass -> %s\n", opt$out))
} else if (opt$mode == "summary") {
  d <- readRDS(opt$iter)
  print(summarise_iter(d$iter), digits = 4, row.names = FALSE)
}
