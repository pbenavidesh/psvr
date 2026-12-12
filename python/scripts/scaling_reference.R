#!/usr/bin/env Rscript
# Reference kernels from the R BUILD of psvr's core, for scripts/scaling_study.py.
# Usage: Rscript scaling_reference.R <dir> <N> <p> <reps> <sigma>
# Reads <dir>/X_<rep>.bin (float64 LE, column-major N x p); writes
# <dir>/K_<rep>_<kernel>.bin (float64 LE, column-major N x N).
suppressPackageStartupMessages(library(psvr))
a <- commandArgs(TRUE)
dir <- a[1]; N <- as.integer(a[2]); p <- as.integer(a[3])
reps <- as.integer(a[4]); sigma <- as.numeric(a[5])
wr <- function(M, f) { con <- file(f, "wb"); writeBin(as.double(M), con, size = 8L, endian = "little"); close(con) }
for (r in seq_len(reps) - 1L) {
  con <- file(file.path(dir, sprintf("X_%d.bin", r)), "rb")
  X <- matrix(readBin(con, "double", n = N * p, size = 8L, endian = "little"), N, p)
  close(con)
  wr(psvr:::kernel_rbf_cpp(X, X, sigma),      file.path(dir, sprintf("K_%d_rbf.bin", r)))
  wr(psvr:::kernel_linear_cpp(X, X),          file.path(dir, sprintf("K_%d_linear.bin", r)))
  for (d in 2:4)
    wr(psvr:::kernel_poly_cpp(X, X, 1, d),    file.path(dir, sprintf("K_%d_poly%d.bin", r, d)))
}
