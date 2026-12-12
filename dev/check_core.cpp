// psvr — Standalone smoke test for the portable C++ core.
//
// Compiles core_*.cpp WITHOUT R headers and WITHOUT any BLAS. Under
// PSVR_STANDALONE_BUILD the core carries its own matvec, so this file
// supplies no dgemv_ (the naive stub that used to live here is gone, and
// with it its beta = 0 NaN hazard). Exit status is 0 iff every assertion
// holds; any failure prints "FAIL ..." and the process exits non-zero.
//
// What it checks
//   0. CONTRACT psvr::fp_contraction_is_off() must be true: one contractible
//               expression was not fused by this compiler in core_smo_solve.cpp
//               (core_smo_types.h). Narrower than "contraction is off
//               globally". Checked first; on failure the binary exits 1
//               without running the numerics. smo_fit() does NOT check this.
//   1. LAYOUT   kernel_linear / kernel_poly (deg 1,2,3) / kernel_rbf on
//               N1 != N2, p = 2, integer inputs with hand-computed,
//               asymmetric expected values (column-major in and out). A
//               2.24-class error (row-major misread, swapped N1/N2
//               leading dimension) fails here, loudly.
//   2. SOLVER   for {rbf, linear, poly d=2} x {block_k4 off, on}, a cold
//               fit must: converge; give sum(alpha - alpha*) ~ 0; satisfy
//               the box 0 <= alpha, alpha* <= C_k = 100*C/y_k exactly; and
//               satisfy KKT, recomputed here independently of the solver
//               (own row-wise Omega*beta, own I_up / I_down, own gap).
//   3. WARM     refit at a different eps (5 -> 10) with the same C from the cold
//               solution (same box, same sum(beta) = 0, so it is feasible
//               without the R-side projection); same assertions, plus the
//               fitted values must agree with a cold fit at that eps.
//   4. CONTROLS negative controls inside the binary: transposed (C-order)
//               input must FAIL the layout comparison; an unconverged
//               fit and a perturbed alpha must be REJECTED by the
//               checkers. A checker that cannot fire proves nothing.
//
// Build + run (Linux / macOS). NOTE the flags: -ffp-contract=off is part
// of the standalone determinism contract (core_smo_types.h); GCC defaults
// to =fast, which fuses multiply-adds on FMA targets.
//   g++ -O2 -std=c++14 -ffp-contract=off -Wall -Wextra -DPSVR_STANDALONE_BUILD -I src dev/check_core.cpp src/core_*.cpp -o dev/check_core
//   ./dev/check_core            # exit 0 = all assertions held
//   ./dev/check_core --inject-fault   # corrupts a fit on purpose; MUST exit 1
//
// Build (Windows / Rtools45 — PowerShell with PATH set to rtools45 bin):
//   g++ -O2 -std=c++14 -ffp-contract=off -DPSVR_STANDALONE_BUILD `
//       -I src dev/check_core.cpp `
//       src/core_smo_solve.cpp src/core_block_k4.cpp `
//       src/core_kernel_rbf.cpp src/core_kernel_linear.cpp `
//       src/core_kernel_poly.cpp -o dev/check_core.exe
//
// Verify there is no BLAS dependency:  nm dev/check_core | grep -i dgemv
// must print nothing. Values here are NOT those of the R build (see
// core_smo_types.h); this is a correctness smoke test, not a parity test.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "core_smo_solve.h"
#include "core_smo_types.h"
#include "core_kernel.h"

using namespace psvr;

// ---------------------------------------------------------------------
// Tiny assertion framework
// ---------------------------------------------------------------------
static int g_checks = 0;
static int g_fails  = 0;

#define CHECK(cond, ...)                                                   \
  do {                                                                     \
    ++g_checks;                                                            \
    if (!(cond)) {                                                         \
      ++g_fails;                                                           \
      std::printf("FAIL  %s:%d  %s  --  ", __FILE__, __LINE__, #cond);     \
      std::printf(__VA_ARGS__);                                            \
      std::printf("\n");                                                   \
    }                                                                      \
  } while (0)

// ---------------------------------------------------------------------
// 1. LAYOUT — N1 != N2, asymmetric, hand-computed
// ---------------------------------------------------------------------
// X1 is 3 x 2 (samples x features), X2 is 2 x 2. Written as rows, then
// stored COLUMN-MAJOR (feature k of sample i at X[k*N + i]).
//   X1 rows: (1,2) (3,-1) (0,4)        X2 rows: (2,1) (-1,3)
static const Index L_N1 = 3, L_N2 = 2, L_P = 2;
static const double L_X1[6] = { 1, 3, 0,   2, -1, 4 };
static const double L_X2[4] = { 2, -1,     1, 3 };
// The same data in C (row-major) order — what a numpy default hands over.
static const double L_X1_C[6] = { 1, 2,  3, -1,  0, 4 };
static const double L_X2_C[4] = { 2, 1, -1, 3 };

// Expected K(i,j) stored out[j*N1 + i] (column-major, N1 x N2 = 3 x 2).
//   dot(x1_i, x2_j):   i0: 4 5   i1: 5 -6   i2: 4 12
static const double E_LIN[6] = { 4, 5, 4,    5, -6, 12 };
//   squared distances: i0: 2 5   i1: 5 32   i2: 13 2
static const double E_D2[6]  = { 2, 5, 13,   5, 32, 2 };

static double rel_err(double a, double b) {
  const double d = std::fabs(a - b);
  const double s = std::max(std::fabs(a), std::fabs(b));
  return s > 0 ? d / s : d;
}

// Returns the number of entries that differ from `expect` by more than
// `tol` (relative); tol = 0 demands exact equality.
static int count_mismatch(const double* got, const double* expect,
                          int n, double tol) {
  int bad = 0;
  for (int t = 0; t < n; ++t) if (!(rel_err(got[t], expect[t]) <= tol)) ++bad;
  return bad;
}

// All layout comparisons against the column-major inputs in one place so
// the negative control can reuse them with the C-order buffers.
static int layout_mismatches(const double* X1, const double* X2) {
  int bad = 0;
  double out[6];

  kernel_linear(X1, X2, L_N1, L_N2, L_P, out);
  bad += count_mismatch(out, E_LIN, 6, 0.0);                 // exact (integers)

  for (int deg = 1; deg <= 3; ++deg) {
    double exp_p[6];
    for (int t = 0; t < 6; ++t) {
      const double b = E_LIN[t] + 1.0;                       // coef0 = 1
      exp_p[t] = deg == 1 ? b : (deg == 2 ? b * b : b * b * b);
    }
    kernel_poly(X1, X2, L_N1, L_N2, L_P, 1.0, deg, out);
    // deg 1, 2 are exact integers. deg 3 goes through libm pow(): demand
    // 1e-12 relative (it is exact on glibc, but pow is not guaranteed
    // correctly rounded everywhere).
    bad += count_mismatch(out, exp_p, 6, deg == 3 ? 1e-12 : 0.0);
  }

  double exp_r[6];
  for (int t = 0; t < 6; ++t) exp_r[t] = std::exp(-E_D2[t] / 2.0);  // sigma = 1
  kernel_rbf(X1, X2, L_N1, L_N2, L_P, 1.0, out);
  bad += count_mismatch(out, exp_r, 6, 1e-14);
  return bad;
}

static void test_layout() {
  std::printf("-- layout (N1=%td != N2=%td, p=%td)\n", L_N1, L_N2, L_P);
  const int bad = layout_mismatches(L_X1, L_X2);
  CHECK(bad == 0, "%d kernel entries differ from the hand-computed values", bad);
}

// ---------------------------------------------------------------------
// Deterministic fixture (own PRNG; <random> distributions are not
// reproducible across standard libraries)
// ---------------------------------------------------------------------
struct Rng {
  unsigned long long s;
  explicit Rng(unsigned long long seed) : s(seed) {}
  double u() {  // uniform in [0, 1)
    s += 0x9E3779B97F4A7C15ULL;
    unsigned long long z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= (z >> 31);
    return static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
  }
};

struct Problem {
  Index N = 60, p = 3;
  std::vector<double> X, y;       // X column-major N x p
};

static Problem make_problem() {
  Problem pr;
  Rng g(20260101ULL);
  pr.X.resize(pr.N * pr.p);
  pr.y.resize(pr.N);
  for (auto& v : pr.X) v = 4.0 * g.u() - 2.0;
  for (Index i = 0; i < pr.N; ++i) {
    double s = 0;
    for (Index k = 0; k < pr.p; ++k) s += pr.X[k * pr.N + i];
    pr.y[i] = 5.0 + std::sin(s) + 0.3 * g.u();   // in (3.7, 6.3): y > 0
  }
  return pr;
}

enum KernelKind { K_RBF, K_LINEAR, K_POLY2 };
static const char* kname(KernelKind k) {
  return k == K_RBF ? "rbf" : (k == K_LINEAR ? "linear" : "poly2");
}

static std::vector<double> build_omega(const Problem& pr, KernelKind kind) {
  std::vector<double> Om(pr.N * pr.N);
  if (kind == K_RBF)
    kernel_rbf(pr.X.data(), pr.X.data(), pr.N, pr.N, pr.p, 1.5, Om.data());
  else if (kind == K_LINEAR)
    kernel_linear(pr.X.data(), pr.X.data(), pr.N, pr.N, pr.p, Om.data());
  else
    kernel_poly(pr.X.data(), pr.X.data(), pr.N, pr.N, pr.p, 1.0, 2, Om.data());
  for (Index k = 0; k < pr.N; ++k) Om[k * pr.N + k] += 1e-6;   // R-side jitter
  return Om;
}

// ---------------------------------------------------------------------
// Independent solution checkers (each returns true iff the property holds)
// ---------------------------------------------------------------------

// Own Omega * v: row-wise dot product, a DIFFERENT traversal from the
// core's column-wise matvec, so a matvec bug cannot cancel itself.
static std::vector<double> omega_times(const std::vector<double>& Om,
                                       Index N, const std::vector<double>& v) {
  std::vector<double> r(N, 0.0);
  for (Index i = 0; i < N; ++i) {
    double acc = 0.0;
    for (Index j = 0; j < N; ++j) acc += Om[j * N + i] * v[j];
    r[i] = acc;
  }
  return r;
}

static bool finite_all(const FitResult& r) {
  for (double v : r.alpha)      if (!std::isfinite(v)) return false;
  for (double v : r.alpha_star) if (!std::isfinite(v)) return false;
  return std::isfinite(r.b);
}

// Box: 0 <= alpha_k, alpha*_k <= C_k = 100*C/y_k. Exact — no slack.
static bool check_box(const FitResult& r, const Problem& pr, double C) {
  for (Index k = 0; k < pr.N; ++k) {
    const double Ck = 100.0 * C / pr.y[k];
    if (!(r.alpha[k]      >= 0.0 && r.alpha[k]      <= Ck)) return false;
    if (!(r.alpha_star[k] >= 0.0 && r.alpha_star[k] <= Ck)) return false;
  }
  return true;
}

static double sum_beta(const FitResult& r) {
  double s = 0.0, mag = 0.0;
  for (size_t k = 0; k < r.alpha.size(); ++k) {
    s   += r.alpha[k] - r.alpha_star[k];
    mag += std::fabs(r.alpha[k]) + std::fabs(r.alpha_star[k]);
  }
  return mag > 0 ? s / mag : s;   // relative to the total mass moved
}

struct Kkt { bool ok; double delta, bound, free_dev; };

// KKT, recomputed from alpha/alpha*/y/Omega alone. Mirrors the solver's
// own stopping rule (core_smo_solve.cpp): with
//   tau_alpha_k = y_k (1 - eps/100) - (Omega beta)_k
//   tau_astar_k = y_k (1 + eps/100) - (Omega beta)_k
//   I_up   = {alpha_k < C_k} u {alpha*_k > 0}
//   I_down = {alpha_k > 0}   u {alpha*_k < C_k}      (tol_bound = 1e-10)
// the solver stops when  max_{I_up} tau - min_{I_down} tau <= tol*max(y_p,y_q)
// for the maximising / minimising pair. Over the whole set that implies
//   Delta <= tol * max_k y_k,
// which is what is asserted. Additionally every free variable
// (0 < . < C_k) must have tau within Delta of the bias b.
static Kkt check_kkt(const FitResult& r, const Problem& pr,
                     const std::vector<double>& Om, double C, double eps,
                     double tol) {
  const Index N = pr.N;
  const double scale = eps / 100.0, tb = 1e-10;
  std::vector<double> beta(N);
  for (Index k = 0; k < N; ++k) beta[k] = r.alpha[k] - r.alpha_star[k];
  const std::vector<double> Kb = omega_times(Om, N, beta);

  double up = -std::numeric_limits<double>::infinity();
  double dn =  std::numeric_limits<double>::infinity();
  double ymax = 0.0;
  for (Index k = 0; k < N; ++k) {
    ymax = std::max(ymax, pr.y[k]);
    const double Ck = 100.0 * C / pr.y[k];
    const double ta = pr.y[k] * (1.0 - scale) - Kb[k];
    const double ts = pr.y[k] * (1.0 + scale) - Kb[k];
    if (r.alpha[k]      < Ck - tb) up = std::max(up, ta);
    if (r.alpha_star[k] > tb)      up = std::max(up, ts);
    if (r.alpha[k]      > tb)      dn = std::min(dn, ta);
    if (r.alpha_star[k] < Ck - tb) dn = std::min(dn, ts);
  }
  Kkt out;
  out.delta = up - dn;
  out.bound = tol * ymax;
  out.free_dev = 0.0;
  for (Index k = 0; k < N; ++k) {
    const double Ck = 100.0 * C / pr.y[k];
    if (r.alpha[k] > tb && r.alpha[k] < Ck - tb)
      out.free_dev = std::max(out.free_dev,
          std::fabs(pr.y[k] * (1.0 - scale) - Kb[k] - r.b));
    if (r.alpha_star[k] > tb && r.alpha_star[k] < Ck - tb)
      out.free_dev = std::max(out.free_dev,
          std::fabs(pr.y[k] * (1.0 + scale) - Kb[k] - r.b));
  }
  out.ok = std::isfinite(out.delta) && out.delta <= out.bound &&
           out.free_dev <= out.bound;
  return out;
}

static std::vector<double> fitted_values(const FitResult& r,
                                         const std::vector<double>& Om,
                                         Index N) {
  std::vector<double> beta(N);
  for (Index k = 0; k < N; ++k) beta[k] = r.alpha[k] - r.alpha_star[k];
  std::vector<double> f = omega_times(Om, N, beta);
  for (Index k = 0; k < N; ++k) f[k] += r.b;
  return f;
}

// Apply every solution assertion to one fit. `tag` labels the output.
static void assert_solution(const std::string& tag, const FitResult& r,
                            const Problem& pr, const std::vector<double>& Om,
                            double C, double eps, double tol, bool inject) {
  FitResult rr = r;
  if (inject) rr.alpha[0] = 100.0 * C / pr.y[0] + 1.0;   // breaks the box
  CHECK(finite_all(rr), "%s: non-finite output", tag.c_str());
  CHECK(rr.converged, "%s: did not converge (iterations=%td)", tag.c_str(),
        rr.iterations);
  const double sb = sum_beta(rr);
  CHECK(std::fabs(sb) <= 1e-9, "%s: sum(alpha-alpha*)/mass = %.3e", tag.c_str(), sb);
  CHECK(check_box(rr, pr, C), "%s: box 0 <= alpha <= C_k violated", tag.c_str());
  const Kkt kk = check_kkt(rr, pr, Om, C, eps, tol);
  CHECK(kk.ok, "%s: KKT gap %.3e (free-SV dev %.3e) vs bound %.3e",
        tag.c_str(), kk.delta, kk.free_dev, kk.bound);
  int at_bound = 0, free_sv = 0;   // non-triviality: some bound, some free
  for (Index k = 0; k < pr.N; ++k) {
    const double Ck = 100.0 * C / pr.y[k];
    const double v[2] = { rr.alpha[k], rr.alpha_star[k] };
    for (double a : v) {
      if (a >= Ck - 1e-10) ++at_bound; else if (a > 1e-10) ++free_sv;
    }
  }
  std::printf("   %-30s iters=%-6td conv=%d sumb=%+.1e KKT gap/bound=%.3f  bound=%d free=%d\n",
              tag.c_str(), rr.iterations, (int)rr.converged, sb,
              kk.bound > 0 ? kk.delta / kk.bound : 0.0, at_bound, free_sv);
}

// ---------------------------------------------------------------------
// 2./3. SOLVER and WARM START
// ---------------------------------------------------------------------
static FitOptions base_opts(double C, double eps, double tol, bool bk4) {
  FitOptions o;
  o.C = C; o.eps = eps; o.tol = tol; o.max_iter = 200000;
  o.block_k4_enabled = bk4;
  return o;
}

static void test_solver(bool inject) {
  const Problem pr = make_problem();
  const double tol = 1e-3;
  const double eps_a = 5.0, eps_b = 10.0;
  for (KernelKind kind : {K_RBF, K_LINEAR, K_POLY2}) {
    // FIXTURE NOTE: with C = 10 the linear and poly2 fits on
    // this N = 60 problem run to max_iter without converging (the known SMO
    // limitation, PSVR_STATUS.md 2.23) -- a 200000-iteration poly2 fit ends
    // at KKT gap ~50x the bound. The converged assertion is NOT relaxed;
    // the fixture is instead chosen so that all three kernels converge
    // (C = 0.1) while still making the box bind, which the per-fit
    // "bound=" count below confirms (it is > 0 for every cold fit).
    const double C = 0.1;
    const std::vector<double> Om = build_omega(pr, kind);
    for (int bk4 = 0; bk4 <= 1; ++bk4) {
      const std::string tag = std::string(kname(kind)) + (bk4 ? " bk4=on " : " bk4=off");
      std::printf("-- solver %s\n", tag.c_str());

      // Cold fit at eps_a.
      const FitResult cold = smo_fit(Om.data(), pr.N, pr.y.data(),
                                     base_opts(C, eps_a, tol, bk4));
      // The fault is injected into the first fit only, so a single
      // corrupted fit is enough to exercise the failing exit path.
      assert_solution(tag + " cold eps=5 ", cold, pr, Om, C, eps_a, tol,
                      inject && kind == K_RBF && bk4 == 0);

      // Warm start at eps_b from the eps_a solution. Same C and y, so the
      // box is unchanged and sum(beta) = 0 is preserved: feasible as is.
      FitOptions ow = base_opts(C, eps_b, tol, bk4);
      ow.alpha_init = cold.alpha;
      ow.alpha_star_init = cold.alpha_star;
      const FitResult warm = smo_fit(Om.data(), pr.N, pr.y.data(), ow);
      assert_solution(tag + " warm eps=10", warm, pr, Om, C, eps_b, tol, false);

      // The warm solution must be the same model as a cold fit at eps_b,
      // up to the solver tolerance (the dual optimum need not be unique in
      // alpha, but the fitted values are determined to O(tol)).
      const FitResult cold_b = smo_fit(Om.data(), pr.N, pr.y.data(),
                                       base_opts(C, eps_b, tol, bk4));
      CHECK(cold_b.converged, "%s cold eps=10 did not converge", tag.c_str());
      const std::vector<double> fw = fitted_values(warm, Om, pr.N);
      const std::vector<double> fc = fitted_values(cold_b, Om, pr.N);
      double dmax = 0.0, ymax = 0.0;
      for (Index k = 0; k < pr.N; ++k) {
        dmax = std::max(dmax, std::fabs(fw[k] - fc[k]));
        ymax = std::max(ymax, pr.y[k]);
      }
      CHECK(dmax <= 100.0 * tol * ymax,
            "%s warm vs cold fitted values differ by %.3e (bound %.3e)",
            tag.c_str(), dmax, 100.0 * tol * ymax);
      std::printf("   warm-vs-cold max|f diff| = %.3e (bound %.3e)  warm iters=%td cold iters=%td\n",
                  dmax, 100.0 * tol * ymax, warm.iterations, cold_b.iterations);
    }
  }
}

// ---------------------------------------------------------------------
// 4. NEGATIVE CONTROLS — prove the checks can fire
// ---------------------------------------------------------------------
static void test_controls() {
  std::printf("-- negative controls\n");

  // (a) A C-order (row-major) buffer passed where column-major is required
  //     must change the kernel values. layout_mismatches() must see it.
  const int bad_c = layout_mismatches(L_X1_C, L_X2_C);
  CHECK(bad_c > 0, "layout test did NOT detect a row-major (C-order) misread");
  std::printf("   C-order input -> %d mismatching entries (must be > 0)\n", bad_c);

  const Problem pr = make_problem();
  const double C = 10.0, eps = 5.0, tol = 1e-3;
  const std::vector<double> Om = build_omega(pr, K_RBF);
  const FitResult good = smo_fit(Om.data(), pr.N, pr.y.data(),
                                 base_opts(C, eps, tol, true));
  CHECK(good.converged && check_kkt(good, pr, Om, C, eps, tol).ok,
        "control baseline fit is not a clean solution");

  // (b) An unconverged fit (max_iter = 3) must be rejected by the KKT check.
  FitOptions o3 = base_opts(C, eps, tol, true); o3.max_iter = 3;
  const FitResult early = smo_fit(Om.data(), pr.N, pr.y.data(), o3);
  const Kkt ke = check_kkt(early, pr, Om, C, eps, tol);
  CHECK(!early.converged, "max_iter=3 fit unexpectedly converged");
  CHECK(!ke.ok, "KKT check accepted a 3-iteration fit (gap %.3e <= %.3e)",
        ke.delta, ke.bound);

  // (c) Perturbed alpha: breaks the sum constraint, the box, and KKT.
  FitResult bad = good; bad.alpha[0] += 0.5;
  CHECK(std::fabs(sum_beta(bad)) > 1e-9, "sum check accepted a perturbed alpha");
  FitResult over = good; over.alpha[1] = 100.0 * C / pr.y[1] + 1e-3;
  CHECK(!check_box(over, pr, C), "box check accepted alpha > C_k");
  FitResult neg = good; neg.alpha_star[2] = -1e-3;
  CHECK(!check_box(neg, pr, C), "box check accepted alpha* < 0");
  // Feasibility-preserving KKT violation: shift mass between two free-ish
  // coordinates (4 and 5) so sum(beta) and the box still hold but
  // optimality does not.
  FitResult shifted = good;
  shifted.alpha[4] = std::min(good.alpha[4] + 1.0, 100.0 * C / pr.y[4]);
  shifted.alpha[5] = std::max(good.alpha[5] - (shifted.alpha[4] - good.alpha[4]), 0.0);
  const Kkt ks = check_kkt(shifted, pr, Om, C, eps, tol);
  CHECK(!ks.ok, "KKT check accepted a mass-shifted fit (gap %.3e <= %.3e)",
        ks.delta, ks.bound);
  std::printf("   3-iter KKT gap %.3e / bound %.3e ; shifted gap %.3e\n",
              ke.delta, ke.bound, ks.delta);
}

int main(int argc, char** argv) {
  const bool inject = (argc > 1 && std::strcmp(argv[1], "--inject-fault") == 0);
  std::printf("psvr standalone smoke test (accum_t = %s, no BLAS)%s\n",
              sizeof(accum_t) == sizeof(double) ? "double" : "long double",
              inject ? "  [FAULT INJECTION: expect FAIL]" : "");
  // 0. CONTRACTION  the determinism contract requires -ffp-contract=off; the
  //    core probes for it (core_smo_solve.cpp). Checked first and by name so a
  //    mis-built binary reports THIS instead of a later numeric failure.
  CHECK(psvr::fp_contraction_is_off(),
        "core was compiled with FP contraction ON; rebuild with -ffp-contract=off");
  if (!psvr::fp_contraction_is_off()) {
    std::printf("\n%d checks, %d failed -> FAILED\n", g_checks, g_fails);
    return 1;  // mis-built core: its numerics are not meaningful, do not run them
  }
  test_layout();
  test_solver(inject);
  test_controls();
  std::printf("\n%d checks, %d failed -> %s\n", g_checks, g_fails,
              g_fails == 0 ? "OK" : "FAILED");
  return g_fails == 0 ? 0 : 1;
}
