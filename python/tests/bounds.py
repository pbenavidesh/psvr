"""Deterministic error bounds for binding-vs-R kernel parity (Phase 1b).

Replaces the Phase-1 sqrt(p) envelopes (a probabilistic result, Higham & Mary)
with worst-case bounds from Higham, *Accuracy and Stability of Numerical
Algorithms*, Thm 3.1 / Lemma 3.1 (model fl(x op y) = (x op y)(1 + d), |d| <= u),
so that nothing here depends on how many entries are examined.

WHAT IS BOUNDED. Not the binding's error against the exact value, but the
DIFFERENCE between two implementations of the same formula:

    py : accum_t = double (standalone core, SSE2, no contraction)
    R  : accum_t = long double (x87, 64-bit significand), result cast to double

Roundings that happen identically on both sides cancel in the difference and
do not appear: the products x*x', the differences d = x - x', and the squares
d*d are all plain double operations in both builds. What remains per entry:

    py accumulation  : <= gamma_{p-1}(u)    * sum|t_k|            (t_k the shared double products)
    R  accumulation  : <= gamma_{p-1}(u_ld) * sum|t_k|            (u_ld = 2^-64)
    R  final cast    : <= u * |s_ld|                              (long double -> double)
    products         : sum|t_k| <= (1+u) * S,   S = sum|x_k x'_k|

so  |dot_py - dot_R| <= eps_dot(p) * S  with

    eps_dot(p) = (gamma_{p-1}(u) + gamma_{p-1}(u_ld) + u*(1+gamma_{p-1}(u_ld))) * (1+u).

This is NOT gamma_p: Thm 3.1's gamma_p covers one implementation against the
exact value; the cast of the R side is an extra term. eps_dot(p) <= gamma_{p+1}(u)
for 1 <= p <= ~2000 (checked in `test_eps_dot_vs_gamma`), so `gamma_{p+1} * S`
is the simple form that dominates it; this module uses the exact expression.

ASSUMPTIONS (not derived here, and stated where used):
  A1  glibc `exp` and `pow` (double) return within 1 ulp of the exact result;
      R's `powl` rounded to double is taken within 1 ulp as well. 1 ulp is
      <= 2u relative. These are documented-accuracy assumptions, not proofs;
      the measured libm disagreement is <= 1 ulp on ~0.1% of entries.
  A2  No overflow. Underflow is handled for rbf by an absolute floor.
  A3  Same IEEE-754 binary64 semantics, round-to-nearest, no contraction (the
      build enforces -ffp-contract=off; the R reference was built for a baseline
      x86-64 target, so nothing could be fused).
"""
from __future__ import annotations

import numpy as np

U = 2.0 ** -53          # unit roundoff, binary64
U_LD = 2.0 ** -64       # unit roundoff, x87 extended (64-bit significand)
_SAFETY = 1.0 + 1e-12   # the bound itself is evaluated in floating point
_SUBNORMAL_FLOOR = 2.0 ** -1073   # two half-spacings of the subnormal grid, with margin


def gamma(n, u=U):
    """gamma_n = n u / (1 - n u)  (Higham eq. 3.2); n may be an array."""
    n = np.asarray(n, dtype=np.float64)
    return n * u / (1.0 - n * u)


def eps_dot(p):
    """Relative bound on |dot_py - dot_R| / S for a length-p sum of products."""
    n = np.maximum(np.asarray(p, dtype=np.float64) - 1.0, 0.0)
    gl = gamma(n, U_LD)
    return (gamma(n, U) + gl + U * (1.0 + gl)) * (1.0 + U)


def _inflate(p):
    """Factor covering the rounding in a COMPUTED S (or |z|): S_true <= S_comp * this."""
    return 1.0 + gamma(np.asarray(p, dtype=np.float64) + 2.0, U)


# ----------------------------------------------------------- scale helpers --
def abs_gram(X1, X2):
    """S_ij = sum_k |x1_ik x2_jk|, computed in float64 (inflate before use)."""
    return np.abs(X1) @ np.abs(X2).T


def sqdist(X1, X2, sign=-1.0, chunk=16):
    """s_ij = sum_k (x1_ik + sign * x2_jk)^2, direct (no Gram trick: no cancellation).

    sign = -1 gives ||x - x'||^2; sign = +1 gives ||x + x'||^2 (the K* argument).
    """
    out = np.empty((X1.shape[0], X2.shape[0]))
    for i0 in range(0, X1.shape[0], chunk):
        d = X1[i0:i0 + chunk, None, :] + sign * X2[None, :, :]
        out[i0:i0 + chunk] = np.einsum("ijk,ijk->ij", d, d)
    return out


# ----------------------------------------------------------------- bounds --
def bound_linear(S, p):
    """|K_py - K_R| <= bound, K = x.x'.  S = abs_gram(X1, X2)."""
    return eps_dot(p) * S * _inflate(p) * _SAFETY


def bound_poly(S, p, coef0, degree):
    """|K_py - K_R| <= bound, K = (x.x' + c)^d.

    Mean value theorem on b -> b^d (not the (S+|c|)^d form: the derivative is
    d * b^(d-1), and the base itself carries the rounding of dot + c on each side):

        |dK| <= d * Tm^(d-1) * |db|  +  c_d * u * Tm^d
        |db| <= eps_dot * S  +  2 u Tm            (|dot_py - dot_R| plus the two roundings of dot + c)
        Tm    = (S + |c|) * (1 + gamma_{p+3})     (bound on |base| on either side)
        c_1 = 0;  c_2 = 2 (the square rounds on each side);  c_d = 4 for d >= 3 (A1: pow <= 1 ulp
        <= 2u on the binding side, powl-then-cast <= 1 ulp on the R side).
    """
    d = int(degree)
    Sc = S * _inflate(p)
    Tm = (Sc + abs(coef0)) * (1.0 + gamma(np.asarray(p, dtype=np.float64) + 3.0, U))
    db = eps_dot(p) * Sc + 2.0 * U * Tm
    c_d = {1: 0.0, 2: 2.0}.get(d, 4.0)
    return (d * Tm ** (d - 1) * db + c_d * U * Tm ** d) * _SAFETY


def bound_rbf(K_ref, s, p, sigma):
    """|K_py - K_R| <= bound, K = exp(-s / (2 sigma^2)),  s = ||x - x'||^2  (or ||x + x'||^2).

    The accumulator sums squares: all terms >= 0, so there is no cancellation and
    S = s, giving |ds| <= eps_dot * s.  With z = -s / (2 sigma^2) (one division, u):

        |dz| <= (eps_dot + 2u) |z| (1 + 2 eps_dot)  =:  eta          (carries |z|, not a constant)
        K = exp(z)(1 + e), |e| <= 2u (exp rounds <= 1 ulp, A1), so
        |K_py / K_R - 1| <= (e^eta (1+2u)/(1-2u)) - 1
        |dK| <= K_R * ( expm1(eta) (1+2u) + 4u ) / (1 - 2u)  +  2^-1073

    The additive floor covers subnormal / underflowing K, where "relative" has no meaning
    (K_R = 0 on both sides is common once |z| > 745).
    """
    sigma2 = 2.0 * sigma * sigma  # same expression as the core: (2.0 * sigma) * sigma
    z_abs = s * _inflate(p) / sigma2
    e = eps_dot(p)
    eta = (e + 2.0 * U) * z_abs * (1.0 + 2.0 * e)
    rel = (np.expm1(eta) * (1.0 + 2.0 * U) + 4.0 * U) / (1.0 - 2.0 * U)
    return (np.abs(K_ref) * rel + _SUBNORMAL_FLOOR) * _SAFETY


def bound_sym(B_K, B_Kn, K_ref, Kn_ref):
    """Bound on |Omega_s_py - Omega_s_R|, Omega_s = 0.5 * (K + a K*), a = +-1.

    Composes two stages and is ABSOLUTE (a relative error would divide by |Omega_s|,
    which the cancellation K - K* drives toward 0):

        stage 1 (kernels):  each of K, K* keeps ITS OWN bound B_K, B_K*
                            (poly: in terms of S, not of K -- K can be ~0 while S is large)
        stage 2 (the add):  fl(K + aK*) rounds at u |K + aK*|, on each side; |.| <= |K_R| + |K*_R| + B_K + B_K*
                            (the factor 0.5 and a = +-1 are exact)

        |dOs| <= 0.5 (B_K + B_K*) + 0.5 u [ (2 kappa + B) + 2 kappa ]   with kappa = (|K_R| + |K*_R|)/2,
                                                                         B = B_K + B_K*
              =  0.5 B (1 + u) + 2 u kappa

    kappa is the condition scale of the SUM (it only scales the stage-2 term); stage 1 does not use it.
    """
    kappa = 0.5 * (np.abs(K_ref) + np.abs(Kn_ref))
    B = B_K + B_Kn
    return (0.5 * B * (1.0 + U) + 2.0 * U * kappa) * _SAFETY, kappa


def kernel_bound(kind, A, Bop, K_ref, *, sigma=None, coef0=None, degree=None):
    """Per-entry bound for K(A, Bop) given R's reference values.

    ``Bop`` is the operand exactly as it was passed to the kernel (pass ``-X`` for the
    Omega* block); S and ||a - b||^2 are formed from the operands as given.
    """
    p = A.shape[1]
    if kind == "rbf":
        return bound_rbf(K_ref, sqdist(A, Bop, -1.0), p, sigma)
    S = abs_gram(A, Bop)
    if kind == "linear":
        return bound_linear(S, p)
    return bound_poly(S, p, coef0, degree)


# ---- convenience for tests that hold a kernel SPEC (the library's dict) rather than R's parameter record
def spec_kernel_bound(spec, A, Bop, ref):
    """kernel_bound for a library kernel spec dict ({"type": "rbf"|"linear"|"polynomial", ...})."""
    kind = {"rbf": "rbf", "linear": "linear", "polynomial": "poly"}[spec["type"]]
    return kernel_bound(kind, A, Bop, ref, sigma=spec.get("sigma"),
                        coef0=None if "coef0" not in spec else float(spec["coef0"]),
                        degree=None if "degree" not in spec else int(spec["degree"]))


def spec_sym_bound(spec, X, K_ref, Kn_ref):
    """bound_sym for Omega_s = 0.5 (K + a K*) built from X. K_ref / K*_ref only set the SCALE of the bound
    (the condition scale and the poly/rbf magnitudes); when R's separate blocks are not stored, pass the
    binding's own: they differ by O(1e-16) relative, far inside the 1e-12 safety factor."""
    Xn = np.asfortranarray(-X)
    return bound_sym(spec_kernel_bound(spec, X, X, K_ref), spec_kernel_bound(spec, X, Xn, Kn_ref), K_ref, Kn_ref)


# ================================================================ Models 3/4: LU solve ==
def lu_forward_bound(A, d_in=0.0):
    """Declared agreement bound between ANY two backward-stable LU solves of the bordered system A x = b
    (scipy/OpenBLAS vs R's LAPACK, whichever R links). Returns ``(kappa_inf, eta, bound)``.

    Derivation (Higham, ASNA 2nd ed., Thm 9.4 + the normwise perturbation bound, ||.|| = inf-norm).
    Each solve returns xhat_i with (A + dA_i) xhat_i = b, |dA_i| <= gamma_{3n} |L_i||U_i|, hence
    ||dA_i|| <= eta_i ||A||,  eta_i = gamma_{3n} || |L_i||U_i| ||/||A||.  With x the exact solution and
    k = kappa(A):   e_i := ||x - xhat_i||/||x|| <= k eta_i/(1 - k eta_i).   Then
        ||xhat_1 - xhat_2|| <= (e_1 + e_2)||x||  and  ||x|| <= ||xhat_2||/(1 - e_2),  so
        ||xhat_1 - xhat_2|| / ||xhat_2||  <=  (e_1 + e_2)/(1 - e_2)
    and with eta_1 = eta_2 = eta (the two factorisations pivot identically and have |L||U| equal to O(u);
    measured in devtools/netlib_oracle.py) this is   2 k eta / (1 - 2 k eta),  valid for 2 k eta < 1.
    (The Phase-B form 2 k eta/(1 - k eta) dropped a factor 1/(1-2k eta)/(1-k eta); it was never violated
    because the fixtures have k eta <= 1e-3, but it was not a bound.)  The bound is NORMWISE: it controls
    the error relative to max|x|, not each component.  eta is evaluated from scipy's own L, U of A.
    Returns bound = inf when 2 k eta >= 1 (vacuous).

    ``d_in`` = ||A_1 - A_2||_inf/||A||_inf, the drift of the two ASSEMBLED systems (kernel drift, Part A):
    solve 1 is then a backward-stable solve of a matrix within d_in of solve 2's, i.e. eta_1 -> eta + d_in
    (first-order exact: (A + dA_1 + (A_1 - A)) x_1 = b).  The bound is (e_1 + e_2)/(1 - e_2) with
    e_1 = k (eta + d_in)/(1 - k (eta + d_in)), e_2 = k eta/(1 - k eta); inf if k (eta + d_in) >= 1 or 2 k eta >= 1."""
    import scipy.linalg as sl
    n = A.shape[0]
    P, L, U = sl.lu(A)
    eta = float(gamma(3 * n)) * np.linalg.norm(np.abs(L) @ np.abs(U), np.inf) / np.linalg.norm(A, np.inf)
    kappa = float(np.linalg.cond(A, np.inf))
    k1, k2 = kappa * (eta + d_in), kappa * eta
    if k1 >= 1 or k2 >= 1:
        return kappa, eta, float("inf")
    e1, e2 = k1 / (1 - k1), k2 / (1 - k2)
    bound = (e1 + e2) / (1 - e2) if e2 < 1 else float("inf")
    return kappa, eta, bound
