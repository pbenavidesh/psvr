// psvr — Portable C++ core: polynomial kernel.
//
// Pure-C++ port of src/kernel_poly.cpp (F6). See core_kernel_rbf.cpp
// for the long-double accumulator rationale. Both the inner-product
// accumulator and the pow() argument type are `accum_t`
// (core_smo_types.h), so the two builds differ here:
//   R build:    the degree >= 3 path uses std::pow(long double, long
//               double) to match R's `(double) powl((LDOUBLE) x,
//               (LDOUBLE) y)` (arithmetic.c under HAVE_LONG_DOUBLE).
//   standalone: accum_t is double, so it is std::pow(double, double).
//               That drifts from R's powl by ~1e-13 (the figure
//               recorded when this file was written; core_kernel.h
//               quotes ~9e-13 -- the two were never reconciled).
// MEASURED standalone-vs-R-build drift of the whole kernel (N = 300,
// p = 7, coef0 = 1, uniform(-2,2) inputs; 2026-12-12): max relative
// 5.9e-12 (degree 2), 8.9e-12 (degree 3), 7.8e-12 (degree 4). Degree 2
// has no pow() at all, so most of this is the double-vs-long-double inner
// product amplified by cancellation near zero, not the pow() change; the
// ~1e-13 / ~9e-13 figures above do not bound the standalone drift.
// degree == 2 uses base * base (R_POW special case) in both builds.

#include <cmath>
#include "core_kernel.h"

namespace psvr {

void kernel_poly(const double* X1, const double* X2,
                 Index N1, Index N2, Index p,
                 double coef0, int degree,
                 double* out) {
  const accum_t deg_ld = static_cast<accum_t>(degree);

  for (Index i = 0; i < N1; ++i) {
    for (Index j = 0; j < N2; ++j) {
      accum_t dot_ld = 0.0;
      for (Index k = 0; k < p; ++k) {
        const double pp = X1[k * N1 + i] * X2[k * N2 + j];
        dot_ld += static_cast<accum_t>(pp);
      }
      const double dot  = static_cast<double>(dot_ld);
      const double base = dot + coef0;
      double val;
      if (degree == 1) {
        val = base;
      } else if (degree == 2) {
        val = base * base;
      } else {
        val = static_cast<double>(
                std::pow(static_cast<accum_t>(base), deg_ld));
      }
      out[j * N1 + i] = val;
    }
  }
}

}  // namespace psvr
