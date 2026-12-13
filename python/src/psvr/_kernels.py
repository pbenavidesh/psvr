"""Omega assembly (B1): kernel matrices, symmetrisation, jitter. Ported from R.

R sources: ``R/kernel.R`` (``kernel_matrix``, ``sym_kernel_matrix``),
``R/mape_svr.R:55``, ``R/mape_sym_svr.R:68``, ``R/rmspe_lssvr.R:26``,
``R/rmspe_sym_lssvr.R:33``. Functions only; the estimator will wrap them.

A kernel is described by a plain dict mirroring R's ``attr(K, "kernel_info")``:
``{"type": "rbf", "sigma": s}``, ``{"type": "linear"}``,
``{"type": "polynomial", "degree": d, "coef0": c}``.

JITTER IS NOT UNIFORM (verified against the R sources, ``R/`` untouched):

    Model 1  Omega     + 1e-6      mape_svr.R:55
    Model 2  Omega_s   + 0.5e-6    mape_sym_svr.R:68   (applied to the already-halved Omega_s)
    Model 3  Omega     + 1e-6      rmspe_lssvr.R:26
    Model 4  Omega_s   + 1e-6      rmspe_sym_lssvr.R:33 (NOT halved)

The comment at mape_sym_svr.R:65 explains the 0.5e-6 as a bit-compatibility
carry-over (``diag(Ks) += 1e-6`` was once applied BEFORE the ``0.5 *``); it says
nothing about Model 4, which applies 1e-6 to the halved matrix. So the effective
regularisation of the symmetrised kernel differs by a factor 2 between Models 2
and 4. Ported as is.
"""
from __future__ import annotations

import numpy as np

from . import _core

JITTER = {"m1": 1e-6, "m2": 0.5e-6, "m3": 1e-6, "m4": 1e-6}


def _f64(X) -> np.ndarray:
    return np.asfortranarray(X, dtype=np.float64)


def kernel_matrix(kernel: dict, X1, X2=None) -> np.ndarray:
    """R's ``kernel_matrix(K, X1, X2 = X1)`` over the built-in kernels (F-ordered)."""
    A = _f64(X1)
    B = A if X2 is None else _f64(X2)
    kind = kernel["type"]
    if kind == "rbf":
        return _core.kernel_rbf(A, B, float(kernel["sigma"]))
    if kind == "linear":
        return _core.kernel_linear(A, B)
    if kind == "polynomial":
        return _core.kernel_poly(A, B, float(kernel["coef0"]), int(kernel["degree"]))
    raise ValueError(f"unknown kernel type {kind!r}")


def _check_a(a) -> int:
    if a not in (-1, 1):
        raise ValueError("`a` must be 1 (even) or -1 (odd)")
    return int(a)


def sym_kernel_matrix(kernel: dict, X, a) -> np.ndarray:
    """``0.5 * (Omega + a * Omega*)`` with ``Omega*_kl = K(x_k, -x_l)``, R's operation order."""
    a = _check_a(a)
    X = _f64(X)
    Omega = kernel_matrix(kernel, X, X)
    Omega_neg = kernel_matrix(kernel, X, np.asfortranarray(-X))
    return np.asfortranarray(0.5 * (Omega + a * Omega_neg))


def cross_kernel_matrix(kernel: dict, Xnew, X, a=None) -> np.ndarray:
    """``K(Xnew, X)``, or for ``a = +-1`` the prediction-side symmetrised form
    ``0.5 * (K(Xnew, X) + a * K(Xnew, -X))`` (R's ``sym_kernel_vector``, one row per new point).

    Same operation order as ``tests/agreement.py:cross_kernel``; the estimator's predictions are asserted
    bit-identical to that function, so keep the two in step.
    """
    K = kernel_matrix(kernel, Xnew, X)
    if a is None:
        return K
    a = _check_a(a)
    return 0.5 * (K + a * kernel_matrix(kernel, Xnew, np.asfortranarray(-np.asarray(X))))


def add_to_diagonal(M: np.ndarray, value) -> np.ndarray:
    """``diag(M) <- diag(M) + value`` in place (never builds an N x N diagonal)."""
    idx = np.arange(M.shape[0])
    M[idx, idx] += value
    return M


def prepare_omega_m1(Omega_raw: np.ndarray) -> np.ndarray:
    """Model 1: jittered copy of the raw kernel matrix."""
    return add_to_diagonal(np.array(Omega_raw, dtype=np.float64, order="F", copy=True), JITTER["m1"])


def prepare_omega_m2(Omega_s_raw: np.ndarray, **spectral_kwargs):
    """Model 2: 0.5e-6 jitter on Omega_s, then Algorithm 2. Returns ``(Omega_use, spectral_info)``."""
    from ._spectral import adaptive_spectral_shift
    Om = add_to_diagonal(np.array(Omega_s_raw, dtype=np.float64, order="F", copy=True), JITTER["m2"])
    spec = adaptive_spectral_shift(Om, **spectral_kwargs)
    return spec["Omega_use"], spec
