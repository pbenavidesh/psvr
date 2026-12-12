// psvr — Portable C++ core: kernel constructors (RBF, linear, polynomial).
//
// These functions are direct ports of the F6 Rcpp kernels in
// src/kernel_*.cpp. The pure-C++ inner loop (already long-double-
// accumulated in the F6 implementation) moves here; the Rcpp wrapping
// layer lives in src/binding_kernel.cpp.
//
// Memory: all output buffers are caller-allocated (column-major
// N1 × N2). For self-kernel calls (X1 == X2), pass the same pointer
// twice; the implementation computes the full matrix (no upper-
// triangle shortcut, matching the R baseline).
//
// Bit-identicality discipline (per F6 / paper TODO #8) -- R BUILD:
//   - RBF/linear/poly accumulate the inner reduction in `long double`
//     (matches R's LDOUBLE in `sum()`). A naive `double` accumulator
//     drifts at ~5e-17 for RBF, ~2e-15 for linear.
//   - polynomial degree >= 3 uses std::pow(long double, long double)
//     (matches R's powl via R_POW under HAVE_LONG_DOUBLE). degree == 2
//     uses the special-case base * base. Plain std::pow(double, double)
//     drifts at ~9e-13 (core_kernel_poly.cpp records ~1e-13; unreconciled).
// STANDALONE BUILD (-DPSVR_STANDALONE_BUILD): the accumulator and the
// pow() argument type are `accum_t` == double (core_smo_types.h), so the
// three kernels carry exactly the drifts quoted above relative to R and
// are NOT bit-identical to the R build. See core_smo_types.h.

#ifndef PSVR_CORE_KERNEL_H
#define PSVR_CORE_KERNEL_H

#include "core_smo_types.h"

namespace psvr {

// Indexing convention (applies to kernel_rbf, kernel_linear, kernel_poly):
// X1 (N1 × p), X2 (N2 × p) and `out` (N1 × N2) are ALL COLUMN-MAJOR,
// matching R's default. Feature k of sample i is X1[k*N1 + i]; feature
// k of sample j is X2[k*N2 + j]; K(i, j) is written to out[j*N1 + i].
// The leading dimension is the number of SAMPLES (N1 / N2), not p.
//
// This is easy to get wrong: a C-order (row-major) array, e.g. a
// numpy default, is NOT accepted here. Passing one raises no error and
// no warning — the same bytes are read as a different (scrambled)
// N × p matrix, so the kernel values come out wrong. Bindings must
// pass Fortran-order data (numpy: np.asfortranarray).
//
// RBF kernel: K(x, x') = exp(-||x - x'||^2 / (2 * sigma^2))
void kernel_rbf(const double* X1, const double* X2,
                Index N1, Index N2, Index p, double sigma,
                double* out);

// Linear kernel: K(x, x') = x . x'
void kernel_linear(const double* X1, const double* X2,
                   Index N1, Index N2, Index p,
                   double* out);

// Polynomial kernel: K(x, x') = (x . x' + coef0)^degree
void kernel_poly(const double* X1, const double* X2,
                 Index N1, Index N2, Index p,
                 double coef0, int degree,
                 double* out);

}  // namespace psvr

#endif  // PSVR_CORE_KERNEL_H
