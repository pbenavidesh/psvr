// psvr — Portable C++ core: SMO solver for the percentage-error
// epsilon-SVR dual (Models 1 and 2).
//
// Pure-C++ port of R/smo_solve.R. The R-side dispatcher (.smo_solve
// with engine = "rcpp") feeds an already-jittered Omega (Model 1) or
// Omega_s (Model 2 — with adaptive spectral shift already applied)
// into smo_fit. The warm-start projection (Algorithm 1) runs in R
// before the call; the core receives already-feasible alpha_init /
// alpha_star_init in FitOptions.
//
// Bit-identicality with the R reference (engine = "r") is the strict
// Phase 3 gate. The implementation matches R's:
//   - loop directions and traversal orders
//   - long-double accumulator pattern (where applicable)
//   - which.max first-occurrence-of-max tie-breaking
//   - alpha-pool-before-astar-pool concatenation order for I_down
//   - BLAS dgemv for the matvec (warm-start refresh + post-loop
//     refresh + unshrink-rebuild), invoked via F77_CALL(dgemv) +
//     FCONE so R's BLAS implementation is used directly.
// All of the above describes the R BUILD ONLY.
//
// STANDALONE BUILD (-DPSVR_STANDALONE_BUILD) -- the contract, in short;
// the full text lives in core_smo_types.h:
//   guarantees:  no R/Rcpp headers; no BLAS and no external symbols
//                (dgemv_ is neither declared nor needed -- the matvec is
//                a self-contained column-order loop, documented at
//                matvec() in core_smo_solve.cpp); double accumulators
//                (accum_t == double); Index arithmetic with no int cap;
//                deterministic for a fixed toolchain/flags, provided FP
//                contraction is off (-ffp-contract=off), SSE2 doubles,
//                no -ffast-math.
//   NOT:         bit-identical to the R build, to engine = "r", or
//                across platforms/compilers. Expect agreement to numerical
//                precision on converged fits only; iteration counts and
//                the iterate at max_iter may differ.

#ifndef PSVR_CORE_SMO_SOLVE_H
#define PSVR_CORE_SMO_SOLVE_H

#include "core_smo_types.h"

namespace psvr {

#ifdef PSVR_STANDALONE_BUILD
// Behavioural probe for the standalone determinism contract
// (core_smo_types.h, "FLOATING-POINT CONTRACTION"). Returns true iff one
// specific contractible expression, `a * b + c`, was evaluated as two rounded
// operations by THIS compiler in core_smo_solve.cpp. That is all it
// establishes: it does not prove contraction is off globally. There is no
// preprocessor macro for -ffp-contract on GCC or Clang, so a behavioural
// probe is the only option. Not called by smo_fit(): call it where a build is
// validated, or once from a wrapper's module init (e.g. a pybind11 module
// init at import). Tested on gcc only; clang and MSVC are untested.
bool fp_contraction_is_off();
#endif

// Solve the MAPE epsilon-SVR dual on the given precomputed (and
// jittered / shifted) Omega. The caller owns Omega and y; the return
// value owns its FitResult vectors via std::vector.
FitResult smo_fit(const double* Omega,   // N×N, column-major
                  Index N,
                  const double* y,
                  const FitOptions& opts);

}  // namespace psvr

#endif  // PSVR_CORE_SMO_SOLVE_H
