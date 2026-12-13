#!/usr/bin/env Rscript
# R side of the cross-implementation suite. Reads inputs.{json,bin}, fits each case with the INSTALLED psvr
# (the public entry points psvr_mape()/psvr_rmspe() + predict()), writes r_out.{json,bin}.
# Usage: Rscript crossimpl/fit_r.R <workdir>      Needs R + psvr (HEAD) + jsonlite. NO Python.
suppressPackageStartupMessages({library(psvr); library(jsonlite)})
args <- commandArgs(TRUE); wd <- args[1]
repo <- normalizePath(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])), ".."))
src <- file.path(repo, "python", "tests", "fixtures", "fixture_common.R")
source(src); fx_guard_version(repo)       # refuses a stale installed psvr (see fixture_common.R)

inp <- fromJSON(file.path(wd, "inputs.json"), simplifyVector = FALSE)
H <- inp$hyper
bin <- readBin(file.path(wd, "inputs.bin"), "raw", n = inp$bin_bytes)
get <- function(e) { n <- prod(unlist(e$shape)); m <- readBin(bin[(e$offset + 1):(e$offset + 8 * n)], "double", n = n)
                     if (length(e$shape) > 1) matrix(m, e$shape[[1]], e$shape[[2]]) else m }
out <- raw(0); meta <- list()
put <- function(x) { x <- as.double(x); r <- writeBin(x, raw()); off <- length(out); out <<- c(out, r)
                     list(offset = off, n = length(x)) }
for (cs in inp$cases) {
  X <- get(cs$X); y <- get(cs$y); Xn <- get(cs$Xnew)
  k <- switch(cs$kernel, rbf = make_kernel("rbf", sigma = H$sigma), linear = make_kernel("linear"),
              polynomial = make_kernel("polynomial", degree = as.integer(H$degree), coef0 = H$coef0))
  st <- if (is.null(cs$a)) "none" else if (cs$a == 1) "even" else "odd"
  conv <- NA; it <- NA
  fit <- withCallingHandlers(
    if (cs$model == "mape") psvr_mape(X, y, sym_type = st, kernel = k, C = H$C, eps = H$eps, solver = "smo",
                                      tol = H$tol, max_iter = as.integer(H$max_iter))
    else psvr_rmspe(X, y, sym_type = st, kernel = k, gamma = H$gamma),
    warning = function(w) invokeRestart("muffleWarning"))
  pr <- as.numeric(predict(fit, Xn))
  e <- list(id = cs$id, fitted = put(fit$fitted_values), pred = put(pr), b = put(fit$b))
  if (cs$model == "mape") { e$alpha <- put(fit$alpha); e$alpha_star <- put(fit$alpha_star)
                            e$converged <- isTRUE(fit$converged); e$iterations <- fit$iterations
  } else { e$alpha <- put(fit$alpha); e$converged <- TRUE; e$iterations <- 0L
           e$precondition_applied <- isTRUE(fit$precondition_applied) }
  meta[[length(meta) + 1]] <- e
}
writeBin(out, file.path(wd, "r_out.bin"))
prov <- list(r_version = R.version.string, psvr_version = as.character(packageVersion("psvr")),
             psvr_git_sha = fx_sh(sprintf("git -C '%s' rev-parse --short HEAD", repo)),
             lapack = La_library(), blas = extSoftVersion()[["BLAS"]], platform = R.version$platform,
             generated_utc = format(Sys.time(), tz = "UTC", usetz = TRUE), bin_bytes = length(out))
write(toJSON(list(provenance = prov, cases = meta), auto_unbox = TRUE, digits = NA), file.path(wd, "r_out.json"))
cat(sprintf("R: %d cases fitted (psvr %s)\n", length(meta), prov$psvr_version))
