#!/usr/bin/env Rscript
# R side of the cross-implementation suite. Reads inputs.{json,bin}, fits each case with the INSTALLED psvr
# (the public entry points psvr_mape()/psvr_rmspe() + predict()), writes r_out.{json,bin}.
# Usage: Rscript crossimpl/fit_r.R <workdir>      Needs R + psvr (HEAD) + jsonlite. NO Python.
suppressPackageStartupMessages({library(psvr); library(jsonlite)})
args <- commandArgs(TRUE); wd <- args[1]
repo <- normalizePath(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])), ".."))
src <- file.path(repo, "python", "tests", "fixtures", "fixture_common.R")
source(src); fx_guard_version(repo)       # refuses a stale installed psvr (see fixture_common.R)

## ---- which BLAS kernel THIS process (the one that fits) loaded (PSVR_STATUS.md 22.2.2) --------------------------------
## The fault cross-impl exists to catch was an OpenBLAS fault; a result without the kernel R's own process loaded is a
## number without its platform. Direct route: crossimpl/blas_readback.c does dlopen(<path from /proc/self/maps>,
## RTLD_NOLOAD) in THIS process (see that file). The shim is built here with PKG_LIBS=-ldl and nothing else and must not
## link a BLAS: we check its NEEDED list and compare the BLAS/LAPACK file mappings before and after dyn.load. Every
## failure is recorded as text, never swallowed and never fatal to the comparison.
blas_readback <- function(wd, repo) {
  lines <- character(0); add <- function(...) lines <<- c(lines, paste0(...))
  maps_files <- function() {
    if (!file.exists("/proc/self/maps")) stop("no /proc/self/maps (not Linux)")
    f <- sub("^\\S+ \\S+ \\S+ \\S+ \\S+\\s*", "", readLines("/proc/self/maps"))
    sort(unique(f[grepl("^lib.*(blas|lapack)", basename(f), ignore.case = TRUE)]))   # library files only (not the shim, named blas_readback.so)
  }
  r <- tryCatch({
    d <- file.path(wd, "blas_readback_build"); dir.create(d, showWarnings = FALSE)
    file.copy(file.path(repo, "crossimpl", "blas_readback.c"), file.path(d, "blas_readback.c"), overwrite = TRUE)
    so <- file.path(d, "blas_readback.so")
    b <- suppressWarnings(system2(file.path(R.home("bin"), "R"), c("CMD", "SHLIB", "-o", shQuote(so), shQuote(file.path(d, "blas_readback.c"))),
                                  env = "PKG_LIBS=-ldl", stdout = TRUE, stderr = TRUE))
    if (!is.null(attr(b, "status")) && attr(b, "status") != 0) stop("R CMD SHLIB failed: ", paste(utils::tail(b, 4), collapse = " | "))
    needed <- tryCatch(grep("NEEDED", system2("readelf", c("-d", shQuote(so)), stdout = TRUE, stderr = TRUE), value = TRUE),
                       error = function(e) paste("ERROR reading NEEDED list:", conditionMessage(e)))
    add("shim ", basename(so), " built with PKG_LIBS=-ldl; ELF NEEDED: ", paste(trimws(sub(".*\\[(.*)\\].*", "\\1", needed)), collapse = ", "))
    if (any(grepl("blas|lapack", needed, ignore.case = TRUE))) stop("the shim links a BLAS/LAPACK (", paste(needed, collapse = "; "), "); readback refused")
    before <- maps_files()
    dyn.load(so)
    after <- maps_files()
    add("BLAS/LAPACK file mappings of this process, before dyn.load: ", paste(before, collapse = ", "))
    add("BLAS/LAPACK file mappings of this process, after  dyn.load: ", paste(after, collapse = ", "))
    if (!identical(before, after)) stop("dyn.load of the shim changed the BLAS/LAPACK mappings (new: ", paste(setdiff(after, before), collapse = ", "), "); the readback is contaminated")
    add("no new BLAS/LAPACK mapping appeared with the shim: TRUE")
    v <- .Call("psvr_blas_readback", PACKAGE = "blas_readback")
    if (identical(v[1], "ERROR")) stop(v[2])
    add("R's OWN process, dlopen(RTLD_NOLOAD) of the mapped file ", v[1], ": core=", v[2], " config=", v[3])
    list(ok = TRUE, path = v[1], core = v[2], config = v[3])
  }, error = function(e) {
    add("ERROR reading this value (R's own process): ", conditionMessage(e))
    list(ok = FALSE)
  })
  r$lines <- lines
  r
}
rb <- blas_readback(wd, repo)
cat("R side, BLAS kernel read from the fitting process:\n", paste0("- ", rb$lines, "\n", collapse = ""), sep = "")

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
             generated_utc = format(Sys.time(), tz = "UTC", usetz = TRUE), bin_bytes = length(out),
             blas_readback = rb)
write(toJSON(list(provenance = prov, cases = meta), auto_unbox = TRUE, digits = NA), file.path(wd, "r_out.json"))
cat(sprintf("R: %d cases fitted (psvr %s)\n", length(meta), prov$psvr_version))
