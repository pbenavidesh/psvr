"""Models 3 and 4 (B4): the bordered LS-SVR system, in numpy + LAPACK. Port of
``.fit_rmspe`` / ``.fit_rmspe_sym`` (R/rmspe_lssvr.R, R/rmspe_sym_lssvr.R) and
``.resolve_precondition`` (R/utils-precondition.R).

    [ 0      b^T            ] [ b     ]   [ 0     ]
    [ b   Omega + 1e-6 I + D ] [ alpha ] = [ rhs_y ]

``D = Y_Gamma = diag(y^2 / Gamma)`` (added to the diagonal in place, never built as an
N x N matrix), ``b = 1``, ``rhs_y = y``. Preconditioned branch: ``P = 1/y``,
``Omega <- (P P^T) * Omega`` (after the jitter), ``D = I / Gamma``, ``b = P``,
``rhs_y = P * y``, and ``alpha = alpha_bar / y`` afterwards. Model 4 differs only in
that ``Omega`` is ``Omega_s``; the jitter is 1e-6 in both.

THE SYSTEM IS SYMMETRIC INDEFINITE (the zero block makes it so): it has no Cholesky
factor. R solves it with ``base::solve`` = LAPACK ``dgesv`` (LU, partial pivoting).
This port does the same factorisation with ``dgetrf`` + ``dgetrs`` + ``dgecon`` from
``scipy.linalg.lapack`` -- one factorisation giving both the solution and R's
singularity test. It deliberately does NOT use a symmetric-indefinite driver
(``sysv``, LDL^T): that would be faster and no worse conditioned, and it would give up
the identical pivot sequence and operation structure.

WHAT scipy DOES AND DOES NOT GIVE (measured, ``PHASE1_DRIFT.md`` section 6):
  * ``scipy.linalg.solve(A, b)`` with default arguments does NOT call gesv on this
    matrix at scipy >= 1.15 (``assume_a=None`` autodetects structure and takes the
    symmetric path; the result equals ``assume_a="sym"`` bit for bit). ``assume_a="gen"``
    is required, and ``dgetrf``/``dgetrs`` reproduce ``solve(assume_a="gen")`` exactly
    at both tested scipy versions.
  * The pivot sequence equals R's. The solution does NOT equal R's bit for bit: scipy
    wheels bundle OpenBLAS, whose ``getrf`` differs from netlib LAPACK 3.12. The same
    system sent to the system netlib LAPACK reproduces R's solution exactly (a development
    measurement: devtools/netlib_oracle.py, results/lapack_oracle.md; the package and the
    test suite never load it), so the break is the LAPACK library, not the driver or the algorithm.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import lapack

from ._kernels import JITTER, add_to_diagonal, kernel_matrix, sym_kernel_matrix

_EPS = float(np.finfo(np.float64).eps)


def resolve_precondition(precondition, y) -> bool:
    """R's ``.resolve_precondition``: ``"always"``, ``"never"``, ``"auto"`` (max/min > 10) or a numeric threshold."""
    y = np.asarray(y, dtype=np.float64)
    if isinstance(precondition, str):
        if precondition not in ("always", "never", "auto"):
            raise ValueError('`precondition` must be one of "always", "never", "auto", '
                             "or a positive numeric threshold")
        if precondition == "always":
            return True
        if precondition == "never":
            return False
        return bool((y.max() / y.min()) > 10)
    if isinstance(precondition, (int, float, np.integer, np.floating)) and not isinstance(precondition, bool):
        t = float(precondition)
        if not np.isfinite(t) or t <= 0:
            raise ValueError("`precondition` numeric threshold must be a single positive finite value")
        return bool((y.max() / y.min()) > t)
    raise ValueError('`precondition` must be one of "always", "never", "auto", or a positive numeric threshold')


def assemble_bordered_system(Omega_raw, y, gamma, use_precond):
    """``(A, rhs)``: jitter, YGamma / preconditioning and the border, in R's operation order."""
    y = np.asarray(y, dtype=np.float64)
    N = y.size
    Omega = add_to_diagonal(np.array(Omega_raw, dtype=np.float64, order="F", copy=True), JITTER["m3"])
    if use_precond:
        P = 1.0 / y
        Omega = np.asfortranarray(np.outer(P, P) * Omega)        # P Omega P
        add_to_diagonal(Omega, 1.0 / gamma)
        border = P
        rhs_y = P * y
    else:
        add_to_diagonal(Omega, y * y / gamma)                     # R: y^2 is x * x
        border = np.ones(N)
        rhs_y = y
    A = np.zeros((N + 1, N + 1), order="F")
    A[0, 1:] = border
    A[1:, 0] = border
    A[1:, 1:] = Omega
    rhs = np.concatenate(([0.0], rhs_y))
    return A, rhs


def solve_bordered(A: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """LU with partial pivoting, as ``base::solve`` (``La_solve``): getrf, getrs, then gecon on ``||A||_1``."""
    A = np.asfortranarray(A, dtype=np.float64)
    anorm = lapack.dlange("1", A)
    lu, piv, info = lapack.dgetrf(A)
    if info > 0:
        raise np.linalg.LinAlgError(
            f"Lapack routine dgesv: system is exactly singular: U[{info},{info}] = 0")
    if info < 0:
        raise ValueError(f"dgetrf: argument {-info} had an illegal value")
    x, info = lapack.dgetrs(lu, piv, np.asfortranarray(rhs, dtype=np.float64))
    if info != 0:
        raise ValueError(f"dgetrs: info = {info}")
    rcond, info = lapack.dgecon(lu, anorm, norm="1")
    if rcond < _EPS:
        raise np.linalg.LinAlgError(
            f"system is computationally singular: reciprocal condition number = {rcond:g}")
    return x


def solve_lssvr(Omega_raw, y, gamma, precondition="auto") -> dict:
    """Models 3/4 from a raw (un-jittered) ``Omega`` or ``Omega_s``.

    Returns ``alpha, b, fitted_values, precondition_applied`` (R's fit fields of the same names).
    """
    y = np.asarray(y, dtype=np.float64)
    if not np.all(y > 0):
        n_bad = int(np.sum(y <= 0))
        raise ValueError(f"{n_bad} target value{' is' if n_bad == 1 else 's are'} non-positive "
                         f"(min = {y.min():g}). All targets must be strictly positive for percentage-error loss.")
    if gamma <= 0:
        raise ValueError("`gamma` must be positive")
    use_precond = resolve_precondition(precondition, y)
    A, rhs = assemble_bordered_system(Omega_raw, y, gamma, use_precond)
    sol = solve_bordered(A, rhs)
    alpha = sol[1:]
    if use_precond:
        alpha = alpha / y
    # f(x_k) = y_k - (1e-6 + y_k^2/Gamma) alpha_k  (KKT identity; no matvec)
    fitted = y - (JITTER["m3"] + y * y / gamma) * alpha
    return dict(alpha=alpha, b=float(sol[0]), fitted_values=fitted, precondition_applied=use_precond)


def fit_rmspe(X, y, kernel: dict, gamma, precondition="auto") -> dict:
    """Model 3 from data."""
    return solve_lssvr(kernel_matrix(kernel, X), y, gamma, precondition)


def fit_rmspe_sym(X, y, kernel: dict, gamma, a, precondition="auto") -> dict:
    """Model 4 from data (``a`` = 1 even, -1 odd)."""
    return solve_lssvr(sym_kernel_matrix(kernel, X, a), y, gamma, precondition)
