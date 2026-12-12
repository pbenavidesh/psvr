// psvr Python binding (Phase 1): pybind11 wrapper over the portable core.
//
// Wraps psvr::kernel_{rbf,linear,poly}, psvr::smo_fit and
// psvr::fp_contraction_is_off, compiled with -DPSVR_STANDALONE_BUILD.
// No preprocessing lives here (no jitter, spectral shift, projection,
// preconditioning): smo_fit takes an already-prepared Omega.
//
// LAYOUT POLICY -- require, do not convert.
// The core reads matrices COLUMN-MAJOR with the sample count as the leading
// dimension (core_kernel.h). numpy defaults to C order. A C-order buffer
// passed straight through is read as a different matrix (transposed when
// N == p, scrambled otherwise) with no error. This layer therefore accepts
// ONLY a float64 (native byte order), aligned, F-contiguous array and raises
// ValueError otherwise -- it does not silently copy (a copy would also be a
// silent O(N^2) allocation for Omega) and it does not trust the caller.
// Callers convert explicitly: np.asfortranarray(X).
//   * Square C-order input is rejected too: that is exactly the case where a
//     passthrough would be a silent transpose.
//   * Shapes with a unit dimension ((N,1), (1,p)) are both C- and
//     F-contiguous and are accepted; the two layouts are the same bytes.
// Outputs are allocated F-ordered, so they are what the core wrote.
//
// GIL: released around the kernels and smo_fit (pure C++ on raw pointers,
// after every Python-object access is done). Input arrays are NOT snapshotted:
// mutating an argument from another thread during a call is a data race.

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

#include <cmath>
#include <cstdint>
#include <sstream>
#include <string>

#include "core_kernel.h"
#include "core_smo_solve.h"
#include "core_smo_types.h"

namespace py = pybind11;
using psvr::Index;

namespace {

[[noreturn]] void fail(const std::string& msg) { throw py::value_error(msg); }

std::string describe(const py::array& a) {
  std::ostringstream os;
  os << "dtype=" << py::str(a.dtype()).cast<std::string>() << ", shape=(";
  for (py::ssize_t d = 0; d < a.ndim(); ++d)
    os << (d ? ", " : "") << a.shape(d);
  os << "), strides=(";
  for (py::ssize_t d = 0; d < a.ndim(); ++d)
    os << (d ? ", " : "") << a.strides(d);
  os << "), C_contiguous=" << ((a.flags() & py::array::c_style) ? "True" : "False")
     << ", F_contiguous=" << ((a.flags() & py::array::f_style) ? "True" : "False");
  return os.str();
}

// A validated, non-owning view of a caller array. The array stays alive for
// the duration of the call because the caller's py::object holds it.
struct Mat {
  const double* ptr = nullptr;
  Index rows = 0, cols = 0;
};

// Native-byte-order float64 ndarray (no conversion), aligned.
py::array require_f64(const py::object& o, const char* name) {
  if (!py::isinstance<py::array>(o))
    fail(std::string(name) + ": expected a numpy.ndarray, got " +
         py::str(py::type::of(o)).cast<std::string>());
  py::array a = py::reinterpret_borrow<py::array>(o);
  if (!py::array_t<double, 0>::check_(a))
    fail(std::string(name) + ": expected native-endian float64, got " + describe(a) +
         ". Convert explicitly (np.asarray(x, dtype=np.float64)); this layer "
         "does not cast.");
  if (!(a.flags() & py::detail::npy_api::NPY_ARRAY_ALIGNED_))
    fail(std::string(name) + ": array is not aligned: " + describe(a));
  return a;
}

Mat require_matrix(const py::object& o, const char* name) {
  py::array a = require_f64(o, name);
  if (a.ndim() != 2)
    fail(std::string(name) + ": expected a 2-D array, got " + describe(a));
  if (a.shape(0) < 1 || a.shape(1) < 1)
    fail(std::string(name) + ": empty matrix: " + describe(a));
  if (!(a.flags() & py::array::f_style))
    fail(std::string(name) +
         ": must be Fortran-ordered (column-major); the core reads columns "
         "with the sample count as leading dimension and a C-order buffer "
         "would be silently misread. Use np.asfortranarray(). Got " +
         describe(a));
  return Mat{static_cast<const double*>(a.data()),
             static_cast<Index>(a.shape(0)), static_cast<Index>(a.shape(1))};
}

struct VecView {
  const double* ptr = nullptr;
  Index n = 0;
};

VecView require_vector(const py::object& o, const char* name) {
  py::array a = require_f64(o, name);
  if (a.ndim() != 1)
    fail(std::string(name) + ": expected a 1-D array, got " + describe(a));
  if (!(a.flags() & py::array::c_style))  // for 1-D, C == F == unit stride
    fail(std::string(name) + ": must be contiguous (unit stride): " + describe(a));
  return VecView{static_cast<const double*>(a.data()),
                 static_cast<Index>(a.shape(0))};
}

void require_finite(const double* p, Index n, const char* name) {
  for (Index i = 0; i < n; ++i)
    if (!std::isfinite(p[i]))
      fail(std::string(name) + ": non-finite value at flat index " +
           std::to_string(i) + " (the core does not check; this layer does)");
}

// Fresh F-ordered (rows x cols) float64 array; returns it and its buffer.
py::array_t<double> alloc_f(Index rows, Index cols, double** buf) {
  const py::ssize_t s = sizeof(double);
  py::array_t<double> out(
      std::vector<py::ssize_t>{static_cast<py::ssize_t>(rows),
                               static_cast<py::ssize_t>(cols)},
      std::vector<py::ssize_t>{s, static_cast<py::ssize_t>(rows) * s});
  *buf = out.mutable_data();
  return out;
}

py::array_t<double> to_np(const psvr::Vec& v) {
  py::array_t<double> out(static_cast<py::ssize_t>(v.size()));
  std::copy(v.begin(), v.end(), out.mutable_data());
  return out;
}

struct TwoMats {
  Mat x1, x2;
};

TwoMats require_pair(const py::object& X1, const py::object& X2) {
  TwoMats t{require_matrix(X1, "X1"), require_matrix(X2, "X2")};
  if (t.x1.cols != t.x2.cols)
    fail("X1 and X2 must have the same number of columns (features): " +
         std::to_string(t.x1.cols) + " vs " + std::to_string(t.x2.cols));
  require_finite(t.x1.ptr, t.x1.rows * t.x1.cols, "X1");
  require_finite(t.x2.ptr, t.x2.rows * t.x2.cols, "X2");
  return t;
}

py::array_t<double> kernel_rbf_py(const py::object& X1, const py::object& X2,
                                  double sigma) {
  if (!(sigma > 0.0) || !std::isfinite(sigma)) fail("sigma must be positive and finite");
  const TwoMats t = require_pair(X1, X2);
  double* out;
  auto K = alloc_f(t.x1.rows, t.x2.rows, &out);
  {
    py::gil_scoped_release nogil;
    psvr::kernel_rbf(t.x1.ptr, t.x2.ptr, t.x1.rows, t.x2.rows, t.x1.cols, sigma, out);
  }
  return K;
}

py::array_t<double> kernel_linear_py(const py::object& X1, const py::object& X2) {
  const TwoMats t = require_pair(X1, X2);
  double* out;
  auto K = alloc_f(t.x1.rows, t.x2.rows, &out);
  {
    py::gil_scoped_release nogil;
    psvr::kernel_linear(t.x1.ptr, t.x2.ptr, t.x1.rows, t.x2.rows, t.x1.cols, out);
  }
  return K;
}

py::array_t<double> kernel_poly_py(const py::object& X1, const py::object& X2,
                                   double coef0, int degree) {
  if (degree < 1) fail("degree must be >= 1");
  if (!std::isfinite(coef0)) fail("coef0 must be finite");
  const TwoMats t = require_pair(X1, X2);
  double* out;
  auto K = alloc_f(t.x1.rows, t.x2.rows, &out);
  {
    py::gil_scoped_release nogil;
    psvr::kernel_poly(t.x1.ptr, t.x2.ptr, t.x1.rows, t.x2.rows, t.x1.cols,
                      coef0, degree, out);
  }
  return K;
}

// Warm-start vectors must arrive ALREADY PROJECTED (Algorithm 1 runs outside
// the core). Reject what the projection would have prevented, instead of
// letting the solver run from an infeasible point.
void check_feasible_start(const psvr::Vec& a, const psvr::Vec& s,
                          const double* y, Index N, double C) {
  double sa = 0.0, ss = 0.0, scale = 0.0;
  for (Index k = 0; k < N; ++k) {
    const double ub = 100.0 * C / y[k];
    if (a[k] < 0.0 || a[k] > ub || s[k] < 0.0 || s[k] > ub)
      fail("alpha_init/alpha_star_init violate the box 0 <= . <= 100*C/y_k at "
           "index " + std::to_string(k) +
           "; project them first (the core does not).");
    sa += a[k]; ss += s[k]; scale += a[k] + s[k];
  }
  if (std::fabs(sa - ss) > 1e-9 * (1.0 + scale))
    fail("alpha_init/alpha_star_init violate sum(alpha) == sum(alpha_star) "
         "(sum difference " + std::to_string(sa - ss) +
         "); project them first (the core does not).");
}

py::dict smo_fit_py(const py::object& Omega, const py::object& y,
                    double C, double eps, double tol, long long max_iter,
                    long long n_check, long long n_freeze,
                    bool block_k4_enabled, double alpha_couple,
                    const py::object& alpha_init,
                    const py::object& alpha_star_init, bool trace) {
  const Mat om = require_matrix(Omega, "Omega");
  if (om.rows != om.cols)
    fail("Omega must be square, got " + std::to_string(om.rows) + " x " +
         std::to_string(om.cols));
  const Index N = om.rows;
  const VecView yv = require_vector(y, "y");
  if (yv.n != N) fail("y must have length N = " + std::to_string(N));
  require_finite(om.ptr, N * N, "Omega");
  for (Index k = 0; k < N; ++k)
    if (!(yv.ptr[k] > 0.0) || !std::isfinite(yv.ptr[k]))
      fail("y must be strictly positive and finite (violated at index " +
           std::to_string(k) + ")");
  if (!(C > 0.0) || !std::isfinite(C)) fail("C must be positive and finite");
  if (!(eps >= 0.0) || !std::isfinite(eps)) fail("eps must be >= 0 and finite");
  if (!(tol > 0.0) || !std::isfinite(tol)) fail("tol must be positive and finite");
  if (max_iter < 0) fail("max_iter must be >= 0");
  if (n_freeze < 1) fail("n_freeze must be >= 1");
  if (n_check < -1 || n_check == 0) fail("n_check must be -1 (default) or >= 1");
  if (!std::isfinite(alpha_couple)) fail("alpha_couple must be finite");

  psvr::FitOptions fo;
  fo.C = C; fo.eps = eps; fo.tol = tol;
  fo.max_iter = static_cast<Index>(max_iter);
  fo.n_check = static_cast<Index>(n_check);
  fo.n_freeze = static_cast<Index>(n_freeze);
  fo.block_k4_enabled = block_k4_enabled;
  fo.alpha_couple = alpha_couple;
  fo.trace = trace;
  const bool has_a = !alpha_init.is_none(), has_s = !alpha_star_init.is_none();
  if (has_a) {
    const VecView v = require_vector(alpha_init, "alpha_init");
    if (v.n != N) fail("alpha_init must have length N");
    require_finite(v.ptr, N, "alpha_init");
    fo.alpha_init.assign(v.ptr, v.ptr + N);
  }
  if (has_s) {
    const VecView v = require_vector(alpha_star_init, "alpha_star_init");
    if (v.n != N) fail("alpha_star_init must have length N");
    require_finite(v.ptr, N, "alpha_star_init");
    fo.alpha_star_init.assign(v.ptr, v.ptr + N);
  }
  if (has_a || has_s) {
    psvr::Vec a = has_a ? fo.alpha_init : psvr::Vec(N, 0.0);
    psvr::Vec s = has_s ? fo.alpha_star_init : psvr::Vec(N, 0.0);
    check_feasible_start(a, s, yv.ptr, N, C);
  }

  psvr::FitResult r;
  {
    py::gil_scoped_release nogil;
    r = psvr::smo_fit(om.ptr, N, yv.ptr, fo);
  }

  auto sentinel = [](double v) { return v < 0 ? std::nan("") : v; };
  py::dict d;
  d["alpha"] = to_np(r.alpha);
  d["alpha_star"] = to_np(r.alpha_star);
  d["b"] = r.b;
  d["converged"] = r.converged;
  d["iterations"] = static_cast<long long>(r.iterations);
  d["joint_updates"] = static_cast<long long>(r.joint_updates);
  d["k2_fallbacks"] = static_cast<long long>(r.k2_fallbacks);
  // -1 sentinel -> NaN (the R binding maps it to NA).
  d["decoupling_rate"] = sentinel(r.decoupling_rate);
  d["early_phase_decoupling_rate"] = sentinel(r.early_phase_decoupling_rate);
  d["late_phase_decoupling_rate"] = sentinel(r.late_phase_decoupling_rate);
  if (trace) {
    d["delta_history"] = to_np(r.delta_history);
    py::array_t<std::int32_t> ah(static_cast<py::ssize_t>(r.active_history.size()));
    std::copy(r.active_history.begin(), r.active_history.end(), ah.mutable_data());
    d["active_history"] = ah;
  } else {
    d["delta_history"] = py::none();
    d["active_history"] = py::none();
  }
  return d;
}

py::dict build_info_py() {
  py::dict d;
  d["standalone"] = true;
  d["accum_bits"] = static_cast<int>(sizeof(psvr::accum_t) * 8);
#ifdef __VERSION__
  d["compiler"] = std::string(__VERSION__);
#endif
#ifdef __FP_FAST_FMA
  d["target_has_fma"] = true;
#else
  d["target_has_fma"] = false;
#endif
  // On a target without FMA the contraction probe cannot detect a missing
  // -ffp-contract=off; it only carries information when the target has FMA.
  d["fp_probe_informative"] = d["target_has_fma"];
  d["fp_contraction_is_off"] = psvr::fp_contraction_is_off();
  d["sizeof_index"] = static_cast<int>(sizeof(psvr::Index));
  return d;
}

}  // namespace

PYBIND11_MODULE(_core, m) {
  m.doc() = "Binding to the portable psvr C++ core (PSVR_STANDALONE_BUILD).";

  // The core header asks wrappers to run the probe once at init. It only
  // establishes that one expression in core_smo_solve.cpp was not fused; on a
  // non-FMA target it cannot fail (see build_info()["fp_probe_informative"]).
  if (!psvr::fp_contraction_is_off())
    throw py::import_error(
        "psvr: this build fused a*b+c (fp_contraction_is_off() is false). "
        "Rebuild with -ffp-contract=off; results would not be deterministic.");

  m.def("kernel_rbf", &kernel_rbf_py, py::arg("X1"), py::arg("X2"), py::arg("sigma"),
        "K(x, x') = exp(-||x-x'||^2 / (2 sigma^2)); X1 (N1,p), X2 (N2,p) float64 "
        "F-ordered; returns F-ordered (N1, N2).");
  m.def("kernel_linear", &kernel_linear_py, py::arg("X1"), py::arg("X2"),
        "K(x, x') = x . x'; same layout rules as kernel_rbf.");
  m.def("kernel_poly", &kernel_poly_py, py::arg("X1"), py::arg("X2"),
        py::arg("coef0"), py::arg("degree"),
        "K(x, x') = (x . x' + coef0)^degree; same layout rules as kernel_rbf.");
  m.def("smo_fit", &smo_fit_py, py::arg("Omega"), py::arg("y"),
        py::kw_only(), py::arg("C"), py::arg("eps"), py::arg("tol") = 1e-3,
        py::arg("max_iter") = 100000, py::arg("n_check") = -1,
        py::arg("n_freeze") = 5, py::arg("block_k4_enabled") = true,
        py::arg("alpha_couple") = 0.5, py::arg("alpha_init") = py::none(),
        py::arg("alpha_star_init") = py::none(), py::arg("trace") = false,
        "SMO on an ALREADY PREPARED Omega (N,N) F-ordered float64 (jitter, "
        "0.5 factor, spectral shift applied by the caller); y (N,) > 0. "
        "alpha_init/alpha_star_init, if given, must already be projected "
        "onto the constraint set. Returns a dict.");
  m.def("fp_contraction_is_off", &psvr::fp_contraction_is_off,
        "Behavioural probe: True iff one a*b+c in core_smo_solve.cpp was not "
        "fused. Uninformative on targets without FMA.");
  m.def("build_info", &build_info_py, "Facts about how this module was built.");
}
