"""Algorithm 1: exact Euclidean warm-start projection (B3). Port of ``.warm_start_init``
(R/warm_start.R:15-84).

Projects ``(alpha0, alpha_star0)`` onto ``{sum(alpha - alpha*) = 0, 0 <= . <= C_k}``:
``alpha_k(l) = clip(alpha0_k - l, 0, C_k)``, ``alpha*_k(l) = clip(alpha*0_k + l, 0, C_k)``
with ``l`` the root of the monotone scalar ``g(l) = sum alpha(l) - sum alpha*(l)``;
bisection on the bracket ``[-max(0, max alpha*0), max(0, max alpha0)]`` (at most 200
halvings) followed by the closed-form polish on the frozen active set. This is the
EXACT projection over all 2N variables, not the uniform shift that the published
arXiv v3 text still describes.

Every ``sum`` is R's sequential long-double sum (``rsum``). The acceptance check is
R's: ABSOLUTE equality tolerance ``1e-9 * max(C_k)``. (The binding's own start check
is relative, ``1e-9 * (1 + sum(alpha + alpha*))``: the two differ; see DESIGN.md.)
"""
from __future__ import annotations

import numpy as np

from ._rnum import rsum


def _clip(x, C_k):
    return np.minimum(np.maximum(x, 0.0), C_k)


def project(alpha_init, alpha_star_init, N, C_k) -> dict:
    """The projection with its diagnostics (``lambda``, branch, iterations, polish outcome)."""
    alpha0 = np.zeros(N) if alpha_init is None else np.asarray(alpha_init, dtype=np.float64).ravel()
    alpha_star0 = np.zeros(N) if alpha_star_init is None else np.asarray(alpha_star_init, dtype=np.float64).ravel()
    C_k = np.asarray(C_k, dtype=np.float64).ravel()
    if alpha0.size != N:
        raise ValueError(f"`alpha_init` has length {alpha0.size} but training set has N = {N}.")
    if alpha_star0.size != N:
        raise ValueError(f"`alpha_star_init` has length {alpha_star0.size} but training set has N = {N}.")
    if N == 0:
        return dict(alpha=alpha0, alpha_star=alpha_star0, lambda_=0.0, lambda_bisect=0.0,
                    branch="empty", bisect_iters=0, polish="n_free_0", n_free=0)

    def g(lam):
        return rsum(_clip(alpha0 - lam, C_k)) - rsum(_clip(alpha_star0 + lam, C_k))

    lo = -max(0.0, float(alpha_star0.max()))   # g(lo) >= 0
    hi = max(0.0, float(alpha0.max()))         # g(hi) <= 0
    iters = 0
    if g(lo) <= 0:
        lam, branch = lo, "lo"
    elif g(hi) >= 0:
        lam, branch = hi, "hi"
    else:
        branch = "bisect"
        for it in range(1, 201):
            mid = 0.5 * (lo + hi)
            if mid <= lo or mid >= hi:   # bracket collapsed to adjacent doubles
                break
            iters = it
            if g(mid) > 0:
                lo = mid
            else:
                hi = mid
        lam = 0.5 * (lo + hi)
    lam_bisect = lam

    # Closed-form polish on the frozen active set; accepted only if it reproduces it.
    a_arg = alpha0 - lam
    s_arg = alpha_star0 + lam
    free_a = (a_arg > 0) & (a_arg < C_k)
    free_s = (s_arg > 0) & (s_arg < C_k)
    n_free = int(free_a.sum() + free_s.sum())
    polish = "n_free_0"
    if n_free > 0:
        lam_p = ((rsum(alpha0[free_a]) + rsum(C_k[a_arg >= C_k]))
                 - (rsum(alpha_star0[free_s]) + rsum(C_k[s_arg >= C_k]))) / n_free
        ap = alpha0 - lam_p
        sp = alpha_star0 + lam_p
        if (np.array_equal((ap > 0) & (ap < C_k), free_a)
                and np.array_equal((sp > 0) & (sp < C_k), free_s)):
            lam, polish = lam_p, "accepted"
        else:
            polish = "rejected"

    return dict(alpha=_clip(alpha0 - lam, C_k), alpha_star=_clip(alpha_star0 + lam, C_k),
                lambda_=lam, lambda_bisect=lam_bisect, branch=branch, bisect_iters=iters,
                polish=polish, n_free=n_free)


def warm_start_init(alpha_init, alpha_star_init, N, C_k, warm_start_check=True) -> dict:
    """R's ``.warm_start_init``: returns ``{"alpha", "alpha_star"}`` (projected, feasible)."""
    r = project(alpha_init, alpha_star_init, N, C_k)
    alpha, alpha_star = r["alpha"], r["alpha_star"]
    if warm_start_check and N > 0:
        C_k = np.asarray(C_k, dtype=np.float64).ravel()
        eq_resid = abs(rsum(alpha - alpha_star))
        eq_tol = 1e-9 * float(C_k.max())
        if eq_resid > eq_tol:
            raise ValueError(
                f"warm-start equality residual {eq_resid:.2e} exceeds tolerance {eq_tol:.2e} after "
                "projection. SMO conserves sum(alpha - alpha_star), so an infeasible start would be "
                "carried through to the returned solution. Pass warm_start_check=False to override.")
        if np.any(alpha < 0 - 1e-12) or np.any(alpha > C_k + 1e-12):
            raise ValueError("warm-start alpha violates per-sample box after projection.")
        if np.any(alpha_star < 0 - 1e-12) or np.any(alpha_star > C_k + 1e-12):
            raise ValueError("warm-start alpha_star violates per-sample box after projection.")
    return {"alpha": alpha, "alpha_star": alpha_star}
