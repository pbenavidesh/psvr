"""Algorithm 2: adaptive spectral shift (B2). Port of ``.adaptive_spectral_shift``
(R/kernel-spectral.R), iteration for iteration.

Two passes of ``T_pi`` power iterations from the uniform start ``1/sqrt(N)``:
Pass 1 on Omega_s (Rayleigh quotient -> ``lambda_max_hat``, ``rho = |.|``), Pass 2
on ``rho I - Omega_s`` (Rayleigh quotient on the final vector -> ``lambda_min_hat``).
If ``lambda_min_hat < -delta_stab`` adds ``mu = -lambda_min_hat + delta_stab`` to
the diagonal.

Arithmetic follows R: ``%*%`` is netlib ``dgemv('N')`` (``matvec_ref``), ``sum`` is
a sequential long-double sum (``rsum``), ``crossprod`` a sequential double dot
(``dot_ref``). The estimates are only five-step power-iteration Rayleigh quotients,
not eigenvalues; do not read them as such.
"""
from __future__ import annotations

import numpy as np

from ._rnum import dot_ref, matvec_ref, rsum

_EPS = float(np.finfo(np.float64).eps)  # .Machine$double.eps


def adaptive_spectral_shift(Omega_s: np.ndarray, T_pi: int = 5, delta_stab: float = 1e-8) -> dict:
    """Returns ``Omega_use, mu, lambda_min_hat, lambda_max_hat, branch_taken, n_power_iterations``.

    ``Omega_use`` is ``Omega_s`` itself when no shift applies (no copy), else a shifted copy.
    """
    Omega_s = np.asarray(Omega_s, dtype=np.float64)
    N = Omega_s.shape[0]
    v0 = np.ones(N) / np.sqrt(N)

    # ===== Pass 1: power iteration on Omega_s =====
    v = v0
    iter1 = 0
    for t in range(1, T_pi + 1):
        Av = matvec_ref(Omega_s, v)
        Av_norm = np.sqrt(rsum(Av * Av))
        if Av_norm < _EPS:
            # Omega_s is the zero matrix (up to floating point); no shift.
            return dict(Omega_use=Omega_s, mu=0.0, lambda_min_hat=0.0, lambda_max_hat=0.0,
                        branch_taken="no_shift", n_power_iterations=(t, 0))
        v = Av / Av_norm
        iter1 = t
    lambda_max_hat = dot_ref(v, matvec_ref(Omega_s, v))
    rho_hat = abs(lambda_max_hat)

    # ===== Pass 2: power iteration on (rho_hat * I - Omega_s) =====
    v = v0
    iter2 = 0
    lambda_min_hat = None
    for t in range(1, T_pi + 1):
        Av = rho_hat * v - matvec_ref(Omega_s, v)
        Av_norm = np.sqrt(rsum(Av * Av))
        if Av_norm < _EPS:
            lambda_min_hat = lambda_max_hat   # degenerate: Omega_s ~ scalar * I
            iter2 = t
            break
        v = Av / Av_norm
        iter2 = t
    if lambda_min_hat is None:
        lambda_min_hat = dot_ref(v, matvec_ref(Omega_s, v))

    if lambda_min_hat >= -delta_stab:
        return dict(Omega_use=Omega_s, mu=0.0, lambda_min_hat=lambda_min_hat,
                    lambda_max_hat=lambda_max_hat, branch_taken="no_shift",
                    n_power_iterations=(iter1, iter2))
    mu = -lambda_min_hat + delta_stab
    Omega_use = np.array(Omega_s, order="F", copy=True)
    idx = np.arange(N)
    Omega_use[idx, idx] += mu
    return dict(Omega_use=Omega_use, mu=mu, lambda_min_hat=lambda_min_hat,
                lambda_max_hat=lambda_max_hat, branch_taken="shifted",
                n_power_iterations=(iter1, iter2))
