## Replication campaign, INSTRUMENT B (freeze rule x tolerance rule at N = 200).
##
## Needs the SCRATCH build of the core (copy of src/ with two environment
## switches, PSVR_FREEZERULE and PSVR_TOLRULE; the shipped src/ is untouched),
## installed into its own library and passed as --lib.  Unset == shipped rules.
##
## What the published 24.7 % actually is (dev/archive/F4-freeze-tolerance.md):
## ONE fit, set.seed(2026), rlnorm(200, sdlog = 1.5), F3 372 iterations ->
## F4 280 iterations, where F4 introduced Theorem 3 (asymmetric freeze) AND
## Theorem 8 (per-pair tolerance) together.  The arms below separate them:
##   freeze  in {uniform n_freeze = 5, asym (shipped)}
##   tolrule in {uniform tol*mean(y), max (shipped), min}
## "F3 -> F4" is (uniform, uniform) -> (asym, max).
##
## Fixture: y first, then X (the archive's order; set.seed(seed); rlnorm(N,
## sdlog = 1.5)); p = 10 as in dev/bench-F4.R; RBF sigma = 1, C = 10, eps = 5.
## Per cell: iterations, converged, and dist = max_k |f - f*| / y_k against a
## cold tol = 1e-10 solve of the same problem under the SHIPPED rules.
##
## Usage: Rscript dev/bench-replication-B-freeze.R --lib <scratch lib> --S 30 --out x.rds

suppressPackageStartupMessages(library(parallel))
a <- commandArgs(trailingOnly = TRUE)
o <- list(lib = NULL, S = 30L, out = "bench_replication_B_freeze.rds", seed0 = 2026L, cores = 10L, N = 200L,
          tols = "1e-2,3e-3,1e-3,3e-4,1e-4,1e-5,1e-6", p = 10L)
for (i in seq(1, length(a), by = 2)) o[[sub("^--", "", a[i])]] <- a[i + 1L]
o$S <- as.integer(o$S); o$seed0 <- as.integer(o$seed0); o$cores <- as.integer(o$cores); o$N <- as.integer(o$N); o$p <- as.integer(o$p)
o$tols <- as.numeric(strsplit(o$tols, ",")[[1]])
.libPaths(c(o$lib, .libPaths()))
suppressPackageStartupMessages(library(psvr))

ARMS <- expand.grid(freeze = c("uniform", "asym"), tolrule = c("uniform", "max", "min"), stringsAsFactors = FALSE)
set_rules <- function(freeze, tolrule) Sys.setenv(PSVR_FREEZERULE = freeze, PSVR_TOLRULE = tolrule)
unset_rules <- function() Sys.unsetenv(c("PSVR_FREEZERULE", "PSVR_TOLRULE"))

fit <- function(X, y, K, tol, max_iter = 5e6L)
  suppressWarnings(psvr_mape(X, y, kernel = K, C = 10, eps = 5, tol = tol, max_iter = as.integer(max_iter)))

one_seed <- function(seed) {
  set.seed(seed); N <- o$N
  y <- rlnorm(N, sdlog = 1.5); X <- matrix(rnorm(N * o$p), N, o$p)
  K <- make_kernel("rbf", sigma = 1)
  unset_rules()
  ref <- fit(X, y, K, 1e-10)
  fstar <- ref[["fitted_values"]]
  cells <- list()
  for (ai in seq_len(nrow(ARMS))) for (tol in o$tols) {
    set_rules(ARMS$freeze[ai], ARMS$tolrule[ai])
    f <- fit(X, y, K, tol)
    cells[[length(cells) + 1L]] <- list(freeze = ARMS$freeze[ai], tolrule = ARMS$tolrule[ai], tol = tol,
                                        iter = f[["iterations"]], conv = isTRUE(f[["converged"]]),
                                        dist = max(abs(f[["fitted_values"]] - fstar) / y))
  }
  unset_rules()
  ## shipped-rule fit with env explicitly unset, kept for the identity gate against the HEAD build
  shipped <- fit(X, y, K, 1e-3)
  list(seed = seed, rho_y = max(y) / min(y), ref_iter = ref[["iterations"]], ref_conv = isTRUE(ref[["converged"]]),
       cells = cells, shipped_iter = shipped[["iterations"]], shipped_fitted = shipped[["fitted_values"]])
}

seeds <- o$seed0 + seq_len(o$S) - 1L
t0 <- proc.time()[["elapsed"]]
res <- mclapply(seeds, one_seed, mc.cores = o$cores, mc.preschedule = FALSE)
if (any(vapply(res, inherits, NA, "try-error"))) stop("a seed failed")
si <- sessionInfo()
saveRDS(list(opt = o, platform = list(r = R.version.string, blas = si$BLAS, psvr = as.character(packageVersion("psvr")),
                                      path = find.package("psvr")),
             elapsed_sec = proc.time()[["elapsed"]] - t0, res = res), o$out)
cat(sprintf("freeze x tolrule: %d seeds, %d fits each, %.1f s -> %s\n", length(res),
            length(res[[1]]$cells), proc.time()[["elapsed"]] - t0, o$out))
