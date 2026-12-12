#!/usr/bin/env Rscript
# Generate the Phase-1 reference fixtures for the psvr Python binding.
#
# Usage (from the repo root; R_LIBS must point at the psvr build to be
# recorded -- the script refuses to run against a version that differs from
# DESCRIPTION, because a stale install silently encodes an older core):
#
#   R_LIBS=/path/to/lib Rscript python/tests/fixtures/generate_fixtures.R
#
# Output (next to this script):
#   psvr_fixtures.bin   every array, concatenated, little-endian, COLUMN-MAJOR
#   psvr_fixtures.json  provenance + manifest (name -> dtype, shape, offset)
#
# Doubles are written with writeBin (raw IEEE-754 binary64), never through
# text: write.csv/format/sprintf("%.15g") round to <= 15-17 digits and would
# manufacture drift that is not in the numbers. After writing, the script
# reads both files back and asserts identical() on every array.
#
# What is captured, and from where:
#   * kernels      : psvr:::kernel_{rbf,linear,poly}_cpp -- the R BUILD of the
#                    core (accum_t = long double, powl for degree >= 3).
#   * symmetric    : psvr:::sym_kernel_matrix(K, X, a), a in {+1, -1}.
#   * solver cases : the EXACT (Omega, y, opts) that .fit_mape / .fit_mape_sym
#                    hand to psvr:::psvr_smo_fit_rcpp -- i.e. after jitter,
#                    the 0.5 factor, the adaptive spectral shift and the
#                    warm-start projection -- captured by interception, plus
#                    the result. Python receives identical bytes and opts.

suppressPackageStartupMessages({
  library(psvr)
  library(jsonlite)
})

script_dir <- local({
  a <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  if (length(a)) dirname(normalizePath(sub("^--file=", "", a[1]))) else getwd()
})
repo_root <- normalizePath(file.path(script_dir, "..", "..", ".."))

# ---- guard: the loaded psvr must be the checked-out source ------------------
desc_ver <- read.dcf(file.path(repo_root, "DESCRIPTION"), "Version")[1, 1]
if (as.character(packageVersion("psvr")) != desc_ver)
  stop(sprintf("Loaded psvr is %s but DESCRIPTION says %s. Install HEAD to a ",
               packageVersion("psvr"), desc_ver),
       "scratch library and point R_LIBS at it.")

sh <- function(cmd) {
  out <- suppressWarnings(system(cmd, intern = TRUE, ignore.stderr = TRUE))
  if (length(out)) paste(out, collapse = "\n") else NA_character_
}

# ---- registry of arrays -----------------------------------------------------
arrays <- list()
put <- function(name, x, dtype = "<f8") {
  stopifnot(!(name %in% names(arrays)))
  if (dtype == "<f8") storage.mode(x) <- "double" else storage.mode(x) <- "integer"
  arrays[[name]] <<- list(x = x, dtype = dtype,
                          shape = if (is.null(dim(x))) length(x) else dim(x))
}

# ---- Part A: kernels --------------------------------------------------------
set.seed(20261212L)
N1 <- 80L; N2 <- 37L; P <- 7L          # N1 != N2 on purpose: exposes layout bugs
X1 <- matrix(runif(N1 * P, -2, 2), N1, P)
X2 <- matrix(runif(N2 * P, -2, 2), N2, P)
put("kern/X1", X1); put("kern/X2", X2)

kernels <- list(
  rbf      = list(maker = function() psvr:::make_kernel("rbf", sigma = 1.5),
                  params = list(sigma = 1.5)),
  linear   = list(maker = function() psvr:::make_kernel("linear"),
                  params = list()),
  poly2    = list(maker = function() psvr:::make_kernel("polynomial", degree = 2L, coef0 = 1),
                  params = list(degree = 2L, coef0 = 1)),
  poly3    = list(maker = function() psvr:::make_kernel("polynomial", degree = 3L, coef0 = 1),
                  params = list(degree = 3L, coef0 = 1)),
  poly4    = list(maker = function() psvr:::make_kernel("polynomial", degree = 4L, coef0 = 1),
                  params = list(degree = 4L, coef0 = 1))
)
for (nm in names(kernels)) {
  K <- kernels[[nm]]$maker()
  put(sprintf("kern/%s/self",  nm), psvr:::kernel_matrix(K, X1, X1))    # N1 x N1
  put(sprintf("kern/%s/cross", nm), psvr:::kernel_matrix(K, X1, X2))    # N1 x N2
  put(sprintf("kern/%s/neg",   nm), psvr:::kernel_matrix(K, X1, -X1))   # Omega*
  for (a in c(1L, -1L)) {
    tag <- if (a == 1L) "even" else "odd"
    put(sprintf("kern/%s/sym_%s", nm, tag), psvr:::sym_kernel_matrix(K, X1, a))
  }
}

# ---- Part B: solver cases ---------------------------------------------------
# Intercept the call that crosses into C++ AND the spectral-shift step, so the
# fixture records exactly what the core received and what Algorithm 2 did.
captured <- NULL
spec_rec <- NULL
real_fit  <- psvr:::psvr_smo_fit_rcpp
real_spec <- psvr:::.adaptive_spectral_shift
recorder <- function(Omega, y, opts) {
  res <- real_fit(Omega, y, opts)
  captured <<- list(Omega = Omega, y = y, opts = opts, res = res)
  res
}
spec_wrapper <- function(...) {
  r <- real_spec(...)
  spec_rec <<- r[setdiff(names(r), "Omega_use")]
  r
}
utils::assignInNamespace("psvr_smo_fit_rcpp", recorder, ns = "psvr")
utils::assignInNamespace(".adaptive_spectral_shift", spec_wrapper, ns = "psvr")
on.exit({
  utils::assignInNamespace("psvr_smo_fit_rcpp", real_fit, ns = "psvr")
  utils::assignInNamespace(".adaptive_spectral_shift", real_spec, ns = "psvr")
})

# Datasets. y matters to the solver beyond its values: mean(y) (a long-double
# sum in the R build, double standalone) sets tol_eff and the ceil/floor
# freeze thresholds, so y's dynamic range is varied on purpose.
mk_data <- function(seed, N, P, ymode) {
  set.seed(seed)
  X <- matrix(runif(N * P, -2, 2), N, P)
  y <- switch(ymode,
    smooth  = as.numeric(exp(0.4 * X[, 1] - 0.3 * X[, 2]^2) + 1 + 0.05 * rnorm(N)),
    lognorm = as.numeric(exp(1.0 * rnorm(N)) + 0.05),      # ~0.05 .. ~15
    extreme = as.numeric(exp(1.6 * rnorm(N)) + 0.01))      # ~0.01 .. ~100+
  stopifnot(all(y > 0))
  list(X = X, y = y)
}
datasets <- list(
  ds1 = mk_data(7L,  100L, 4L, "smooth"),
  ds2 = mk_data(11L, 150L, 4L, "lognorm"),
  ds3 = mk_data(13L,  80L, 3L, "extreme"))
dataset_meta <- list(ds1 = list(seed = 7L,  N = 100L, p = 4L, y = "smooth"),
                     ds2 = list(seed = 11L, N = 150L, p = 4L, y = "lognorm"),
                     ds3 = list(seed = 13L, N = 80L,  p = 3L, y = "extreme"))

extra_kernels <- list(
  poly2neg = list(maker = function() psvr:::make_kernel("polynomial", degree = 2L, coef0 = -1),
                  params = list(degree = 2L, coef0 = -1)))
all_kernels <- c(kernels, extra_kernels)

cases <- list(
  m1_rbf         = list(ds = "ds1", sym = NULL, k = "rbf",   C = 10, eps = 5),
  m1_poly3       = list(ds = "ds1", sym = NULL, k = "poly3", C = 10, eps = 5),
  m2_even_rbf    = list(ds = "ds1", sym = 1L,   k = "rbf",   C = 10, eps = 5),
  m2_odd_rbf     = list(ds = "ds1", sym = -1L,  k = "rbf",   C = 10, eps = 5),
  m2_even_poly2  = list(ds = "ds1", sym = 1L,   k = "poly2", C = 0.1, eps = 5),
  m1_rbf_nok4    = list(ds = "ds1", sym = NULL, k = "rbf",   C = 10, eps = 5, block_k4_enabled = FALSE),
  m1_rbf_trace   = list(ds = "ds1", sym = NULL, k = "rbf",   C = 10, eps = 5, trace = TRUE),
  m1_rbf_cap     = list(ds = "ds1", sym = NULL, k = "rbf",   C = 10, eps = 5, max_iter = 40L,
                        expect_converged = FALSE),
  m1_rbf_warm    = list(ds = "ds1", sym = NULL, k = "rbf",   C = 10, eps = 5, warm = TRUE),
  # wide-dynamic-range y (different N, different freeze thresholds)
  m1_rbf_lognorm      = list(ds = "ds2", sym = NULL, k = "rbf", C = 10, eps = 5),
  m1_rbf_extreme      = list(ds = "ds3", sym = NULL, k = "rbf", C = 10, eps = 5),
  m2_even_rbf_lognorm = list(ds = "ds2", sym = 1L,   k = "rbf", C = 10, eps = 5),
  m2_odd_rbf_extreme  = list(ds = "ds3", sym = -1L,  k = "rbf", C = 10, eps = 5),
  # Algorithm 2 fires: odd symmetry with even-degree poly and coef0 < 0 makes
  # Omega_s = 2 c (x.x') negative semidefinite
  m2_odd_poly2neg     = list(ds = "ds1", sym = -1L,  k = "poly2neg", C = 10, eps = 5,
                             expect_converged = NA),
  # long runs that stop at the DEFAULT max_iter (the documented SMO limitation;
  # the regime where the core header itself predicts different iterates)
  m1_linear_cap  = list(ds = "ds1", sym = NULL, k = "linear", C = 10, eps = 5,
                        expect_converged = FALSE),
  m2_even_poly4_cap = list(ds = "ds1", sym = 1L, k = "poly4", C = 10, eps = 5,
                        expect_converged = FALSE),
  m1_rbf_lognorm_cap = list(ds = "ds2", sym = NULL, k = "rbf", C = 1000, eps = 0.5,
                            max_iter = 3000L, expect_converged = NA)
)

solver_meta <- list()
for (cn in names(cases)) {
  cs <- cases[[cn]]
  ds <- datasets[[cs$ds]]
  K  <- all_kernels[[cs$k]]$maker()
  args <- list(X = ds$X, y = ds$y, kernel = K, C = cs$C, eps = cs$eps,
               max_iter = if (is.null(cs$max_iter)) 100000L else cs$max_iter,
               block_k4_enabled = if (is.null(cs$block_k4_enabled)) TRUE else cs$block_k4_enabled)
  if (isTRUE(cs$warm)) {
    # A deliberately wrong start: 0.3 x the duals of a fit with a different C.
    # .smo_solve projects it (Algorithm 1) before the core call;
    # `captured$opts` therefore holds the PROJECTED vectors.
    args2 <- args; args2$C <- 2
    base <- suppressWarnings(do.call(psvr:::.fit_mape, args2))
    NS <- nrow(ds$X)
    args$alpha_init      <- 0.3 * base$alpha
    args$alpha_star_init <- 0.3 * base$alpha_star + 0.01 * (seq_len(NS) %% 7L)
  }
  captured <- NULL; spec_rec <- NULL
  fit <- suppressWarnings(
    if (is.null(cs$sym)) do.call(psvr:::.fit_mape, args)
    else do.call(psvr:::.fit_mape_sym, c(args, list(a = cs$sym))))
  stopifnot(!is.null(captured))
  if (isTRUE(cs$trace)) {
    # .fit_mape does not expose trace; re-issue the captured call with it on.
    captured$opts$trace <- TRUE
    captured$res <- real_fit(captured$Omega, captured$y, captured$opts)
  }
  want_conv <- cs$expect_converged
  if (is.null(want_conv)) want_conv <- TRUE
  if (!is.na(want_conv) && !identical(captured$res$converged, want_conv))
    stop(sprintf("case %s: converged = %s, expected %s", cn,
                 captured$res$converged, want_conv))

  # R-side reproducibility: same bytes in -> same bytes out, twice more.
  for (rep in 1:2) {
    again <- real_fit(captured$Omega, captured$y, captured$opts)
    if (!identical(again$alpha, captured$res$alpha) ||
        !identical(again$alpha_star, captured$res$alpha_star) ||
        !identical(again$b, captured$res$b) ||
        !identical(again$iterations, captured$res$iterations))
      stop(sprintf("case %s: R core is not run-to-run reproducible", cn))
  }

  # Pre-preparation kernel, and a check of the documented preparation recipe:
  #   Model 1: Omega = K,  diag += 1e-6
  #   Model 2: Omega = Omega_s = 0.5 (K + a K*), diag += 0.5e-6, then Algorithm 2
  #            adds mu * I if it shifts.
  raw <- if (is.null(cs$sym)) psvr:::kernel_matrix(K, ds$X)
         else psvr:::sym_kernel_matrix(K, ds$X, cs$sym)
  jit <- if (is.null(cs$sym)) 1e-6 else 0.5e-6
  mu  <- if (is.null(cs$sym)) 0 else spec_rec$mu
  prep <- raw; diag(prep) <- diag(prep) + jit
  if (mu != 0) diag(prep) <- diag(prep) + mu
  if (!identical(prep, captured$Omega))
    stop(sprintf("case %s: documented preparation recipe does not reproduce Omega", cn))

  o <- captured$opts; r <- captured$res
  put(sprintf("solver/%s/X", cn), ds$X)
  put(sprintf("solver/%s/y", cn), ds$y)
  put(sprintf("solver/%s/Omega_raw", cn), raw)
  put(sprintf("solver/%s/Omega", cn), captured$Omega)
  put(sprintf("solver/%s/alpha", cn), r$alpha)
  put(sprintf("solver/%s/alpha_star", cn), r$alpha_star)
  put(sprintf("solver/%s/b", cn), r$b)
  if (!is.null(o$alpha_init))
    put(sprintf("solver/%s/alpha_init", cn), o$alpha_init)
  if (!is.null(o$alpha_star_init))
    put(sprintf("solver/%s/alpha_star_init", cn), o$alpha_star_init)
  if (!is.null(r$delta_history))
    put(sprintf("solver/%s/delta_history", cn), r$delta_history)
  if (!is.null(r$active_history))
    put(sprintf("solver/%s/active_history", cn), r$active_history, "<i4")
  put(sprintf("solver/%s/rates", cn),
      c(r$decoupling_rate, r$early_phase_decoupling_rate, r$late_phase_decoupling_rate))
  if (!is.null(cs$sym)) put(sprintf("solver/%s/mu", cn), mu)

  solver_meta[[cn]] <- list(
    model = if (is.null(cs$sym)) "mape" else "mape_sym",
    a = if (is.null(cs$sym)) NULL else cs$sym,
    kernel = cs$k, dataset = cs$ds,
    preparation = list(diag_jitter = jit, spectral = if (is.null(cs$sym)) NULL else
      list(branch = spec_rec$branch_taken, lambda_min_hat = spec_rec$lambda_min_hat,
           lambda_max_hat = spec_rec$lambda_max_hat,
           n_power_iterations = as.list(spec_rec$n_power_iterations))),
    opts = list(C = o$C, eps = o$eps, tol = o$tol, max_iter = o$max_iter,
                n_check = o$n_check, n_freeze = o$n_freeze,
                block_k4_enabled = o$block_k4_enabled,
                alpha_couple = o$alpha_couple,
                warm_start_check = o$warm_start_check, trace = o$trace),
    converged = r$converged, iterations = r$iterations,
    joint_updates = r$joint_updates, k2_fallbacks = r$k2_fallbacks)
}

# ---- write ------------------------------------------------------------------
bin_path  <- file.path(script_dir, "psvr_fixtures.bin")
json_path <- file.path(script_dir, "psvr_fixtures.json")
con <- file(bin_path, "wb")
manifest <- list(); offset <- 0
for (nm in names(arrays)) {
  a <- arrays[[nm]]
  if (a$dtype == "<f8") writeBin(as.double(a$x), con, size = 8L, endian = "little")
  else                  writeBin(as.integer(a$x), con, size = 4L, endian = "little")
  nbytes <- length(a$x) * (if (a$dtype == "<f8") 8L else 4L)
  manifest[[nm]] <- list(dtype = a$dtype, shape = as.list(a$shape),
                         order = "F", offset = offset, nbytes = nbytes)
  offset <- offset + nbytes
}
close(con)

# The last commit that touched the package sources: HEAD itself may be a later
# commit that only adds python/ files. The loaded build is asserted (above) to
# match DESCRIPTION; "dirty" flags uncommitted edits to the package sources.
git_sha   <- sh(sprintf("git -C '%s' log -1 --format=%%H -- R src DESCRIPTION NAMESPACE", repo_root))
git_dirty <- sh(sprintf("git -C '%s' status --porcelain -- R src DESCRIPTION NAMESPACE", repo_root))
si <- sessionInfo()
cpu_flags <- sh("grep -m1 '^flags' /proc/cpuinfo")
provenance <- list(
  generated_utc   = format(Sys.time(), tz = "UTC", usetz = TRUE),
  generator       = "python/tests/fixtures/generate_fixtures.R",
  psvr_version    = as.character(packageVersion("psvr")),
  psvr_install    = packageDescription("psvr")$Built,
  psvr_git_sha    = git_sha,
  psvr_source_dirty_in_R_src = nzchar(ifelse(is.na(git_dirty), "", git_dirty)),
  r_version       = R.version.string,
  platform        = R.version$platform,
  os              = si$running,
  blas            = si$BLAS,
  lapack          = si$LAPACK,
  la_library      = La_library(),
  ext_soft_version = as.list(extSoftVersion()),
  cpu_model       = sh("grep -m1 'model name' /proc/cpuinfo | sed 's/.*: //'"),
  cpu_has_fma     = grepl(" fma", cpu_flags, fixed = TRUE),
  cpu_has_avx2    = grepl(" avx2", cpu_flags, fixed = TRUE),
  glibc           = sh("ldd --version | head -1"),
  cxx             = sh("R CMD config CXX"),
  cxx_version     = sh("g++ --version | head -1"),
  cxxflags        = sh("R CMD config CXXFLAGS"),
  fp_contraction_in_R_build = paste("gcc default (-ffp-contract=fast; R's CXXFLAGS has no -ffp-contract flag)",
                                    "on a baseline x86-64 target (no -march / -mfma), so no FMA instruction",
                                    "existed to fuse. NOT comparable with an arm64 or -march=native regeneration."),
  blas_realpath   = sh(sprintf("readlink -f '%s'", si$BLAS)),
  blas_is_reference_netlib = !grepl("openblas|mkl|atlas|blis|accelerate",
                                    tolower(sh(sprintf("readlink -f '%s'", si$BLAS)))),
  r_build_flavour = "R build: accum_t = long double, powl for degree >= 3, BLAS dgemv matvec",
  sizeof_longdouble = .Machine$sizeof.longdouble,
  longdouble_digits = .Machine$longdouble.digits,
  rng_kind        = RNGkind(),
  seeds           = list(kernels = 20261212L),
  dims            = list(kern = list(N1 = N1, N2 = N2, p = P)),
  solver_datasets = dataset_meta,
  kernel_params   = lapply(all_kernels, `[[`, "params"),
  byte_order      = "little", float_format = "IEEE-754 binary64",
  array_order     = "column-major (Fortran) for every array",
  bin_bytes       = offset
)
writeLines(toJSON(list(provenance = provenance, solver_cases = solver_meta,
                       arrays = manifest),
                  auto_unbox = TRUE, digits = NA, pretty = TRUE, null = "null"),
           json_path)

# ---- read-back verification (bit level) -------------------------------------
meta <- fromJSON(json_path, simplifyVector = FALSE)
raw_all <- readBin(bin_path, "raw", n = file.size(bin_path))
stopifnot(length(raw_all) == offset)
for (nm in names(arrays)) {
  m <- meta$arrays[[nm]]
  seg <- raw_all[(m$offset + 1):(m$offset + m$nbytes)]
  back <- if (m$dtype == "<f8") readBin(seg, "double", n = m$nbytes / 8L, size = 8L, endian = "little")
          else                  readBin(seg, "integer", n = m$nbytes / 4L, size = 4L, endian = "little")
  want <- as.vector(arrays[[nm]]$x)
  if (m$dtype == "<i4") storage.mode(want) <- "integer"
  if (!identical(back, want)) stop("read-back mismatch: ", nm)
}
cat(sprintf("wrote %d arrays, %d bytes; read-back identical for all\n",
            length(arrays), offset))
for (cn in names(solver_meta))
  cat(sprintf("  %-14s converged=%s iterations=%d\n", cn,
              solver_meta[[cn]]$converged, solver_meta[[cn]]$iterations))
