"""Models 3 and 4 (B4/B5): the bordered LS-SVR system, against R's captured A / rhs / solution.

Three separate questions, kept separate:

  1. ASSEMBLY (ASSERTED, bit for bit): from R's raw Omega, the library builds the exact A and rhs
     that R handed to solve().
  2. THE SOLVE: LU with partial pivoting. scipy wheels bundle OpenBLAS, whose getrf is not netlib's,
     so scipy does not reproduce R's solution bit for bit; the SYSTEM netlib LAPACK, called through
     ctypes, does. Asserted: that statement, and a forward-error bound through cond(A) for the scipy
     solution (a LU solve is only bounded through the conditioning).
  3. END TO END from X: the binding's kernel drift (Part A) enters A, and is amplified by cond(A).
     Bounded through the same perturbation theory; solution fields are REPORTED.
"""
import ctypes
import os

import numpy as np
import pytest
import scipy
import scipy.linalg as sl
from scipy.linalg import lapack

import bounds as B
from bounds import spec_kernel_bound, spec_sym_bound
from psvr import _lssvr
from psvr._kernels import kernel_matrix, sym_kernel_matrix
from psvr._lssvr import (assemble_bordered_system, resolve_precondition, solve_bordered,
                         solve_lssvr)
from conftest import fixture_keys, ulp_distance

BITS = lambda a: np.ascontiguousarray(a, dtype=np.float64).view(np.int64)
K = {"rbf": {"type": "rbf", "sigma": 1.5}, "lin": {"type": "linear"},
     "poly2": {"type": "polynomial", "degree": 2, "coef0": 1.0},
     "poly3": {"type": "polynomial", "degree": 3, "coef0": 1.0}}
CASES = fixture_keys("psvr_fixtures_b", "ls_cases")
SYSTEM_LAPACK = "/usr/lib/x86_64-linux-gnu/lapack/liblapack.so.3.12.1"


def _case(fxb, cn):
    c = fxb.meta["ls_cases"][cn]
    arrs = {k: fxb.arr(f"ls/{cn}/{k}") for k in ("X", "y", "Omega_raw", "A", "rhs", "sol", "alpha", "fitted")}
    arrs["b"] = float(fxb.arr(f"ls/{cn}/b")[0])
    return c, arrs


def _system_dgesv(A, b):
    lib = ctypes.CDLL(SYSTEM_LAPACK)
    A = np.array(A, order="F")
    x = np.array(b, order="F").reshape(-1, 1)
    n = ctypes.c_int(A.shape[0]); one = ctypes.c_int(1); ipiv = (ctypes.c_int * A.shape[0])(); info = ctypes.c_int()
    lib.dgesv_(ctypes.byref(n), ctypes.byref(one), A.ctypes.data_as(ctypes.c_void_p), ctypes.byref(n), ipiv,
               x.ctypes.data_as(ctypes.c_void_p), ctypes.byref(n), ctypes.byref(info))
    assert info.value == 0
    return x[:, 0], np.array(ipiv)


def _forward_bound(A):
    """Higham Thm 9.4 + the normwise perturbation bound, for ONE backward-stable LU solve of A:
    (A + dA) xhat = b, |dA| <= gamma_{3n} |L||U|  =>  ||x - xhat|| / ||x|| <= kappa eta / (1 - kappa eta),
    eta = gamma_{3n} || |L||U| ||_inf / ||A||_inf. Returns (kappa, eta)."""
    n = A.shape[0]
    P, L, U = sl.lu(A)
    eta = float(B.gamma(3 * n)) * np.linalg.norm(np.abs(L) @ np.abs(U), np.inf) / np.linalg.norm(A, np.inf)
    return float(np.linalg.cond(A, np.inf)), eta


# ============================================================ 1. assembly ==
@pytest.mark.parametrize("cn", CASES)
def test_assembly_is_byte_exact_from_r_raw(fxb, report, cn):
    c, a = _case(fxb, cn)
    A, rhs = assemble_bordered_system(a["Omega_raw"], a["y"], c["gamma"], c["precondition_applied"])
    assert A.shape == a["A"].shape and A.flags["F_CONTIGUOUS"]
    assert np.array_equal(BITS(A), BITS(a["A"]))
    assert np.array_equal(BITS(rhs), BITS(a["rhs"]))
    assert resolve_precondition(c["precondition"], a["y"]) == c["precondition_applied"]
    report("LS system assembly vs R (byte-exact)", case=cn, model=c["model"], kernel=c["kernel_desc"],
           N=c["N"], precond=c["precondition_applied"], y_ratio=c["y_ratio"])


@pytest.mark.parametrize("cn", CASES)
def test_fitted_values_identity_on_r_alpha(fxb, cn):
    """fitted = y - (1e-6 + y^2/Gamma) alpha, evaluated on R's own alpha, equals R's fitted bit for bit
    (the identity also holds in the preconditioned branch)."""
    c, a = _case(fxb, cn)
    y = a["y"]
    assert np.array_equal(BITS(y - (1e-6 + y * y / c["gamma"]) * a["alpha"]), BITS(a["fitted"]))


def test_resolve_precondition_table(fxb):
    for row in fxb.meta["precondition_table"]:
        assert resolve_precondition(row["arg"], np.array(row["y"], dtype=float)) == row["result"], row
    # the boundary is strict: ratio exactly 10 does not precondition
    assert resolve_precondition("auto", np.array([1.0, 10.0])) is False
    assert resolve_precondition("auto", np.array([1.0, np.nextafter(10.0, 11.0)])) is True


@pytest.mark.parametrize("bad", ["sometimes", 0, -1.0, float("inf"), None, [1, 2], True])
def test_resolve_precondition_rejects(bad):
    with pytest.raises(ValueError):
        resolve_precondition(bad, np.array([1.0, 2.0]))


def test_input_validation():
    Om = np.eye(3)
    with pytest.raises(ValueError, match="non-positive"):
        solve_lssvr(Om, np.array([1.0, 0.0, 2.0]), 10.0)
    with pytest.raises(ValueError, match="gamma"):
        solve_lssvr(Om, np.ones(3), 0.0)


# =============================================================== 2. solve ==
@pytest.mark.parametrize("cn", CASES)
def test_system_netlib_lapack_reproduces_r_exactly(fxb, cn):
    """The parity break is the LAPACK LIBRARY, not the driver or the algorithm: R's own LAPACK
    (netlib 3.12, here called through ctypes) reproduces R's solution bit for bit."""
    if not os.path.exists(SYSTEM_LAPACK):
        pytest.skip("system netlib liblapack not at the recorded path")
    assert fxb.provenance["lapack_is_reference_netlib"]
    c, a = _case(fxb, cn)
    x, ipiv = _system_dgesv(a["A"], a["rhs"])
    assert np.array_equal(BITS(x), BITS(a["sol"]))


@pytest.mark.parametrize("cn", CASES)
def test_solve_bordered_pivots_equal_netlib(fxb, report, cn):
    c, a = _case(fxb, cn)
    A, rhs = a["A"], a["rhs"]
    x = solve_bordered(A, rhs)
    lu, piv, info = lapack.dgetrf(np.asfortranarray(A))
    assert info == 0
    if os.path.exists(SYSTEM_LAPACK):
        _, ipiv = _system_dgesv(A, rhs)
        assert np.array_equal(piv + 1, ipiv), "pivot sequences differ from netlib's"
    # default scipy.linalg.solve may NOT be gesv: record what it does here (version dependent)
    # not asserted (it is a property of scipy's wrappers, which can change between versions): the port calls
    # getrf/getrs itself, so it does not depend on what solve(assume_a="gen") dispatches to
    d_gen = bool(np.array_equal(BITS(sl.solve(A, rhs, assume_a="gen")), BITS(x)))
    d_default = bool(np.array_equal(BITS(sl.solve(A, rhs)), BITS(x)))
    d_sym = bool(np.array_equal(BITS(sl.solve(A, rhs, assume_a="sym")), BITS(sl.solve(A, rhs))))
    kappa, eta = _forward_bound(A)
    report("LS solve: scipy (OpenBLAS) vs R's netlib solution", case=cn, scipy=scipy.__version__, n=A.shape[0],
           kappa_inf=kappa, ulp_vs_R=int(ulp_distance(x, a["sol"]).max()),
           bit_equal_R=bool(np.array_equal(BITS(x), BITS(a["sol"]))),
           gen_equals_port=d_gen, default_solve_equals_port=d_default, default_solve_equals_sym=d_sym)


@pytest.mark.parametrize("cn", CASES)
def test_solution_within_forward_error_bound_of_r(fxb, report, cn):
    """Two backward-stable LU solves of the SAME A (R's, bytes identical): ||x_py - x_R|| / ||x_R|| <=
    2 kappa eta / (1 - kappa eta). Asserted when kappa eta < 0.5 (otherwise the perturbation bound is
    vacuous and only the measurement is reported)."""
    c, a = _case(fxb, cn)
    x = solve_bordered(a["A"], a["rhs"])
    kappa, eta = _forward_bound(a["A"])
    err = float(np.linalg.norm(x - a["sol"], np.inf) / np.linalg.norm(a["sol"], np.inf))
    ke = kappa * eta
    bound = 2 * ke / (1 - ke) if ke < 0.5 else float("inf")
    assert ke < 0.5, f"kappa*eta = {ke:.3g}: the perturbation bound is vacuous for this case"
    assert err <= bound, f"forward error {err:.3g} > bound {bound:.3g}"
    report("LS solve forward error vs derived bound (same A)", case=cn, kappa_inf=kappa, kappa_eta=ke,
           observed=err, bound=bound, use=err / bound if np.isfinite(bound) else float("nan"),
           asserted=ke < 0.5)


def test_singular_systems_raise_like_r():
    with pytest.raises(np.linalg.LinAlgError, match="exactly singular"):
        solve_bordered(np.zeros((3, 3)), np.ones(3))
    with pytest.raises(np.linalg.LinAlgError, match="computationally singular: reciprocal condition number"):
        solve_bordered(np.diag([1.0, 1e-17]), np.ones(2))
    x = solve_bordered(np.diag([1.0, 1e-3]), np.ones(2))   # well above the 2.2e-16 threshold
    assert np.allclose(x, [1.0, 1e3])


# ====================================================== 3. end to end (X) ==
@pytest.mark.parametrize("cn", CASES)
def test_fit_from_x_vs_r(fxb, report, cn):
    """From X: binding kernel (Part A drift) -> assembly -> LU. The solution of the system is compared
    with R's through  ||dx|| / ||x|| <= kappa (||A_py - A_R|| / ||A|| + 2 eta) / (1 - kappa(...)):
    the input drift plus two backward-stable solves. alpha / b / fitted are REPORTED."""
    c, a = _case(fxb, cn)
    spec = K[c["kernel"]]
    raw = kernel_matrix(spec, a["X"]) if c["model"] == 3 else sym_kernel_matrix(spec, a["X"], c["a"])
    # stage 0: the ported kernel assembly against R's raw matrix, in the Part A bound form, BEFORE anything downstream
    if c["model"] == 3:
        kb = spec_kernel_bound(spec, a["X"], a["X"], a["Omega_raw"])
    else:                                            # R's separate blocks are not stored: scale with the binding's own
        Kp, Kn = kernel_matrix(spec, a["X"]), kernel_matrix(spec, a["X"], np.asfortranarray(-a["X"]))
        kb, _ = spec_sym_bound(spec, a["X"], Kp, Kn)
    assert np.all(np.abs(raw - a["Omega_raw"]) <= kb), f"{cn}: ported kernel assembly outside the Part A bound"
    A_py, rhs_py = assemble_bordered_system(raw, a["y"], c["gamma"], c["precondition_applied"])
    assert np.array_equal(BITS(rhs_py), BITS(a["rhs"]))          # y-only: exact
    x = solve_bordered(A_py, rhs_py)
    kappa, eta = _forward_bound(a["A"])
    d_in = float(np.linalg.norm(A_py - a["A"], np.inf) / np.linalg.norm(a["A"], np.inf))
    total = kappa * (d_in + 2 * eta)
    err = float(np.linalg.norm(x - a["sol"], np.inf) / np.linalg.norm(a["sol"], np.inf))
    bound = total / (1 - total) if total < 0.5 else float("inf")
    assert total < 0.5, f"{cn}: kappa (d_in + 2 eta) = {total:.3g}: the bound is vacuous (assembly bug or ill-conditioning)"
    assert err <= bound, f"end-to-end error {err:.3g} > bound {bound:.3g}"
    fit = solve_lssvr(raw, a["y"], c["gamma"], c["precondition"])
    assert fit["precondition_applied"] == c["precondition_applied"]
    rel = lambda u, v: float(np.max(np.abs(u - v)) / np.max(np.abs(v)))
    report("LS-SVR fit from X vs R (kernel drift amplified by cond(A))", case=cn, kappa_inf=kappa,
           input_drift=d_in, observed_sol=err, bound=bound, asserted=total < 0.5,
           alpha_rel=rel(fit["alpha"], a["alpha"]), b_rel=abs(fit["b"] - a["b"]) / abs(a["b"]),
           fitted_rel_to_y=float(np.max(np.abs(fit["fitted_values"] - a["fitted"]) / a["y"])))
