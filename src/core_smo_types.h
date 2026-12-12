// psvr — Portable C++ core: shared types for SMO + block-k=4 + kernels.
//
// This header is consumed by every core_*.cpp file (and by the Rcpp
// binding layer). It MUST NOT include any Rcpp types (Rcpp.h,
// NumericVector, etc.) — the core is pure C++ so a future pybind11
// binding can wrap the same code without R-isms leaking through.
//
// Memory ownership convention:
//  - All double*/Index* arguments to core functions are CALLER-OWNED.
//  - The core never allocates output buffers; it writes into pre-
//    allocated storage provided by the caller (Vec / std::vector).
//  - Vec inside FitOptions / FitResult are owning std::vectors so the
//    binding layer can copy results out into Rcpp::List.
//
// Indexing convention: Omega is stored COLUMN-MAJOR (matching R's
// default). For a sample index p ∈ [0, N), the column K_p is the
// contiguous slice Omega[p*N .. p*N + N - 1]. Omega(i, j) is at
// Omega[j*N + i].
//
// Per the F7 C-full plan, these types are stable across versions.
// The engine = "r" fallback path uses the R reference algorithm
// directly; the engine = "rcpp" path uses this core via the Rcpp
// binding layer.
//
// ---------------------------------------------------------------------
// BUILD FLAVOURS AND THE STANDALONE CONTRACT
// ---------------------------------------------------------------------
// The core compiles in two flavours, selected by PSVR_STANDALONE_BUILD.
//
// R build (default; macro undefined)
//   - Matvec calls Fortran BLAS dgemv via F77_CALL(dgemv) + FCONE, so R's
//     own BLAS is linked (src/Makevars: PKG_LIBS = $(BLAS_LIBS) $(FLIBS)).
//   - Extended-precision sites use `long double` (see accum_t below).
//   - Goal: bit-identical to the engine = "r" reference ON THE SAME
//     toolchain and platform. This is what tests/testthat gates.
//
// Standalone build (-DPSVR_STANDALONE_BUILD; no R, Rcpp or BLAS)
//   GUARANTEES
//   - No R headers, no Rcpp, no BLAS/LAPACK, no Fortran runtime: the
//     translation units need only a C++14 compiler and libstdc++/libc++.
//     No external symbol (in particular no dgemv_) is required at link.
//   - A self-contained matvec (traversal order documented at the
//     matvec() definition in core_smo_solve.cpp); N is used as Index
//     (ptrdiff_t) with no narrowing to int, so N*N may exceed INT_MAX.
//   - Every accumulator is plain `double` (accum_t == double), and
//     polynomial degree >= 3 uses std::pow(double, double).
//   - For a fixed input, compiler and flags the result is deterministic
//     run to run. Cross-platform agreement is to numerical precision,
//     not to the bit, and additionally REQUIRES: IEEE-754 binary64 with
//     SSE2-style (no x87 extended) evaluation, floating-point
//     contraction disabled (GCC/Clang: -ffp-contract=off; GCC's default
//     is =fast, which fuses multiply-adds on FMA targets such as
//     aarch64 and x86 -march=native), and no -ffast-math. Also the
//     libm exp()/pow() are not correctly rounded and differ between
//     platforms, so even then agreement is to a few ulp, not zero.
//
//   FLOATING-POINT CONTRACTION -- REQUIRED BUILD FLAG, CHECKED AT BUILD VALIDATION
//   - Pass -ffp-contract=off to EVERY translation unit of the core. It is
//     not a convenience flag: without it, FMA targets (aarch64, x86
//     -march=native) fuse a*b+c and the determinism guarantee above is
//     silently void. Build systems that do not pass it by default
//     (setuptools / scikit-build / pybind11, CMake) MUST add it explicitly
//     (e.g. extra_compile_args=["-ffp-contract=off"]; MSVC: /fp:precise is the
//     expected analogue, UNVERIFIED -- no MSVC or clang build has been run).
//   - It cannot be checked at compile time: neither GCC nor Clang defines a
//     preprocessor macro for the contraction mode (verified: gcc 15.2
//     `-dM -E` is identical for =off/=on/=fast), so there is no #error to
//     write. Instead fp_contraction_is_off() (core_smo_solve.cpp) is a
//     behavioural probe. It is NOT called by smo_fit() -- contraction is a
//     property of the build, not of a fit, and a throw per fit would surface a
//     compile-flag problem as an opaque training-time failure. It is run by
//     dev/check_core.cpp, first, and a wrapper (e.g. a pybind11 module) should
//     call it once at init/import.
//   - What it establishes is narrow: that ONE expression was not fused by THIS
//     compiler in core_smo_solve.cpp. It does not establish that contraction
//     is off in the other translation units or for other expressions. Only
//     gcc has been tested; clang and MSVC -- the likely pybind11 toolchains --
//     have not. See the comment on the function for why a stronger claim
//     would be dishonest (its first draft passed under -ffp-contract=fast).
//
//   DOES NOT GUARANTEE
//   - It is NOT bit-identical to the R build. Double accumulators
//     replace long double in the kernels (RBF/linear/poly) and in the
//     solver's y-mean and bias sums, and a column-order loop replaces
//     R's BLAS. Iteration counts can differ on hard problems, and a fit
//     that stops at max_iter may stop at a different iterate.
//   - It is NOT a proof that bit-identicality survives a language port.
//     That claim is false; see PSVR_STATUS.md (section 6.1).
//   - Non-finite inputs are not detected (no NaN/Inf checks, nothing
//     validates y > 0); the caller validates, as the R layer does.
//
// Column-major input is mandatory in both flavours (see core_kernel.h).

#ifndef PSVR_CORE_SMO_TYPES_H
#define PSVR_CORE_SMO_TYPES_H

#include <cstddef>
#include <vector>

namespace psvr {

using Index    = std::ptrdiff_t;

// Accumulator for the extended-precision reductions: the kernel inner
// sums (core_kernel_*.cpp), the solver's mean(y) and the bias sum
// (core_smo_solve.cpp), and the polynomial pow() argument type.
//   R build:    long double -- matches R's LDOUBLE in sum() / powl() and is
//               load-bearing for bit-equality with engine = "r" for the
//               kernels. (On x87 targets this is 80-bit; it is 64-bit on
//               MSVC and Apple arm64, where it silently equals double.)
//   standalone: double      -- fixed width on every platform, so the
//               build is portable and deterministic, at the cost of
//               R bit-parity. Do not "fix" this back to long double.
#ifdef PSVR_STANDALONE_BUILD
using accum_t  = double;
#else
using accum_t  = long double;
#endif
using Vec      = std::vector<double>;
using IndexVec = std::vector<Index>;
// std::vector<bool> is not an addressable contiguous array; use
// unsigned char for R-interop and pointer arithmetic. 0 = false, 1 = true.
using BoolVec  = std::vector<unsigned char>;
// Used for integer-valued telemetry returned to R (IntegerVector).
using IntVec   = std::vector<int>;

// All inputs to smo_fit live here. The R-side .smo_solve() dispatcher
// fills this struct from its function arguments before calling the core.
struct FitOptions {
  double C            = 1.0;       // box parameter
  double eps          = 0.1;       // insensitivity tube half-width (percent)
  double tol          = 1e-3;      // SMO KKT-gap tolerance

  Index  max_iter     = 100000;    // outer-loop bound
  Index  n_check      = -1;        // shrinking check cadence; -1 -> min(N, 1000)
  Index  n_freeze     = 5;         // base shrinking threshold

  bool   block_k4_enabled = true;  // F7 — Theorem 7
  double alpha_couple     = 0.5;   // F7 — pair-2 coupling penalty weight

  bool   warm_start_check = false; // F5 — emit projection-residual warning

  // Already-projected warm-start state (R side runs Algorithm 1).
  // Empty vectors = cold start.
  Vec      alpha_init;
  Vec      alpha_star_init;

  // F7.5 — record WSS1 Delta per iter into FitResult::delta_history.
  bool   trace            = false;
};

// All outputs from smo_fit live here. The R-side binding wraps this
// into an Rcpp::List with field-by-field copies.
struct FitResult {
  Vec   alpha;          // length N, pre-pruning (handed back to warm-start)
  Vec   alpha_star;     // length N
  double b              = 0.0;
  bool   converged      = false;
  Index  iterations     = 0;

  // F7 telemetry
  Index  joint_updates  = 0;
  Index  k2_fallbacks   = 0;
  double decoupling_rate              = -1.0;  // -1 sentinels for NA on R side
  double early_phase_decoupling_rate  = -1.0;
  double late_phase_decoupling_rate   = -1.0;

  // F7.5 — per-iter WSS1 Delta when FitOptions::trace; empty otherwise.
  // length == iterations on return.
  Vec    delta_history;

  // F7.6 — per-iter active-set count (sum of active_alpha + active_astar
  // masks) when FitOptions::trace; empty otherwise. length == iterations
  // on return. Used by validate_v3.R's Figure 1 active-set fraction panel.
  IntVec active_history;
};

}  // namespace psvr

#endif  // PSVR_CORE_SMO_TYPES_H
