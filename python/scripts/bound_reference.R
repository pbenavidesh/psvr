#!/usr/bin/env Rscript
# Reference kernels from the R BUILD of psvr's core, for scripts/bound_study.py
# and scripts/bound_mutation.py.
#
# Usage: R_LIBS=<lib with psvr HEAD> Rscript bound_reference.R <dir> <N> <p> <reps> <sigma> <coef0>
# Reads  <dir>/X_<rep>.bin   (float64 LE, column-major N x p)
# Writes <dir>/K_<rep>_<kernel>.bin   K(X, X)    kernel in rbf, linear, poly2, poly3, poly4
#        <dir>/Kn_<rep>_<kernel>.bin  K(X, -X)   (the Omega* block)
#        <dir>/Os_<rep>_<kernel>_<a>.bin  psvr:::sym_kernel_matrix(), rep 0 only, a in {1, -1}
#
# Refuses to run against a psvr whose version differs from DESCRIPTION: the
# default R library on this machine holds a stale 0.0.2.9009.
suppressPackageStartupMessages(library(psvr))
a <- commandArgs(TRUE)
dir <- a[1]; N <- as.integer(a[2]); p <- as.integer(a[3])
reps <- as.integer(a[4]); sigma <- as.numeric(a[5]); coef0 <- as.numeric(a[6])
want <- Sys.getenv("PSVR_EXPECT_VERSION", "0.1.0")
if (as.character(packageVersion("psvr")) != want)
  stop(sprintf("psvr %s loaded, expected %s (set R_LIBS to the HEAD build)",
               packageVersion("psvr"), want))
wr <- function(M, f) { con <- file(f, "wb"); writeBin(as.double(M), con, size = 8L, endian = "little"); close(con) }
mk <- list(
  rbf    = function() psvr:::make_kernel("rbf", sigma = sigma),
  linear = function() psvr:::make_kernel("linear"),
  poly2  = function() psvr:::make_kernel("polynomial", degree = 2L, coef0 = coef0),
  poly3  = function() psvr:::make_kernel("polynomial", degree = 3L, coef0 = coef0),
  poly4  = function() psvr:::make_kernel("polynomial", degree = 4L, coef0 = coef0))
for (r in seq_len(reps) - 1L) {
  con <- file(file.path(dir, sprintf("X_%d.bin", r)), "rb")
  X <- matrix(readBin(con, "double", n = N * p, size = 8L, endian = "little"), N, p)
  close(con)
  for (nm in names(mk)) {
    K <- mk[[nm]]()
    wr(psvr:::kernel_matrix(K, X, X),  file.path(dir, sprintf("K_%d_%s.bin",  r, nm)))
    wr(psvr:::kernel_matrix(K, X, -X), file.path(dir, sprintf("Kn_%d_%s.bin", r, nm)))
    if (r == 0L) for (s in c(1L, -1L))
      wr(psvr:::sym_kernel_matrix(K, X, s), file.path(dir, sprintf("Os_%d_%s_%d.bin", r, nm, s)))
  }
}
