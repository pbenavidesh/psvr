// Standalone C++ driver for psvr::smo_fit -- a test tool, not shipped.
//
// Purpose: isolate the Python BINDING from the standalone core. It links the
// same core_*.cpp (same CMake project, so the same -ffp-contract=off and
// optimisation flags as the extension module) and runs smo_fit on the exact
// bytes a Python test hands it. Python compares driver output to the pybind
// output; any difference is introduced by the binding, not by the core.
//
// Protocol (little-endian, native on every supported host):
//   argv[1] input file, argv[2] output file.
//   input : int64 N, f64 C, f64 eps, f64 tol, i64 max_iter, i64 n_check,
//           i64 n_freeze, i64 block_k4, f64 alpha_couple, i64 trace,
//           i64 has_init, f64 Omega[N*N] (column-major), f64 y[N],
//           [if has_init] f64 alpha_init[N], f64 alpha_star_init[N]
//   output: i64 converged, i64 iterations, i64 joint_updates, i64 k2_fallbacks,
//           f64 b, f64 alpha[N], f64 alpha_star[N]
#include <cstdint>
#include <cstdio>
#include <vector>
#include "core_smo_solve.h"

template <class T> static bool rd(std::FILE* f, T* p, size_t n = 1) {
  return std::fread(p, sizeof(T), n, f) == n;
}
template <class T> static void wr(std::FILE* f, const T* p, size_t n = 1) {
  std::fwrite(p, sizeof(T), n, f);
}

int main(int argc, char** argv) {
  if (argc != 3) { std::fprintf(stderr, "usage: driver in out\n"); return 2; }
  if (!psvr::fp_contraction_is_off()) { std::fprintf(stderr, "FMA fused\n"); return 3; }
  std::FILE* f = std::fopen(argv[1], "rb");
  if (!f) return 2;
  std::int64_t N, max_iter, n_check, n_freeze, k4, trace, has_init;
  double C, eps, tol, couple;
  bool ok = rd(f, &N) && rd(f, &C) && rd(f, &eps) && rd(f, &tol) &&
            rd(f, &max_iter) && rd(f, &n_check) && rd(f, &n_freeze) &&
            rd(f, &k4) && rd(f, &couple) && rd(f, &trace) && rd(f, &has_init);
  std::vector<double> Om(N * N), y(N), a0, s0;
  ok = ok && rd(f, Om.data(), Om.size()) && rd(f, y.data(), y.size());
  if (has_init) {
    a0.resize(N); s0.resize(N);
    ok = ok && rd(f, a0.data(), N) && rd(f, s0.data(), N);
  }
  std::fclose(f);
  if (!ok) { std::fprintf(stderr, "short read\n"); return 2; }
  psvr::FitOptions o;
  o.C = C; o.eps = eps; o.tol = tol; o.max_iter = max_iter; o.n_check = n_check;
  o.n_freeze = n_freeze; o.block_k4_enabled = k4 != 0; o.alpha_couple = couple;
  o.trace = trace != 0; o.alpha_init = a0; o.alpha_star_init = s0;
  psvr::FitResult r = psvr::smo_fit(Om.data(), N, y.data(), o);
  f = std::fopen(argv[2], "wb");
  std::int64_t conv = r.converged, it = r.iterations, ju = r.joint_updates,
               kf = r.k2_fallbacks;
  wr(f, &conv); wr(f, &it); wr(f, &ju); wr(f, &kf); wr(f, &r.b);
  wr(f, r.alpha.data(), N); wr(f, r.alpha_star.data(), N);
  std::fclose(f);
  return 0;
}
