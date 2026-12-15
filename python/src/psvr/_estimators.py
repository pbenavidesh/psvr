"""scikit-learn estimators over the functional layer: ``MapeSVR`` (Models 1-2) and ``RmspeLSSVR`` (Models 3-4).

Shape mirrors R's two fitters ``psvr_mape()`` / ``psvr_rmspe()``: one estimator per loss, ``kernel`` and
``sym_type`` as parameters. Nothing here does numerics of its own: ``fit`` composes ``_kernels`` / ``_spectral`` /
``_lssvr`` and the binding's ``smo_fit``; the estimator adds validation, the scikit-learn protocol and the
fitted-state attributes.

scikit-learn conventions kept on purpose: ``__init__`` stores its arguments verbatim and validates nothing;
every check is in ``fit``; fitted state has a trailing underscore; the positive-target requirement is declared in
``__sklearn_tags__`` (``target_tags.positive_only``) *and* enforced in ``fit`` (the tag lets scikit-learn's own
test generators build valid targets; it does not reject anything at fit time).

Divergences from R, all deliberate (recorded in DESIGN.md "Estimator API"): defaults exist here and not in R;
the kernel width is ``sigma`` (R's name, and the sklearn ``gamma`` of RBF kernels would collide with the LS-SVR
regularisation ``Gamma``); ``epsilon`` is a PERCENTAGE of ``y_k``, not an absolute width; there is no
``solver="osqp"``; at least 2 samples are required.
"""
from __future__ import annotations

import numbers
import warnings

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.exceptions import ConvergenceWarning
from sklearn.utils.validation import check_is_fitted, validate_data

from . import _core
from ._kernels import (JITTER, cross_kernel_matrix, kernel_matrix, prepare_omega_m1, prepare_omega_m2,
                       sym_kernel_matrix)
from ._lssvr import solve_lssvr

_KERNELS = ("rbf", "linear", "polynomial")
_SYM = {"none": None, "even": 1, "odd": -1}


# ------------------------------------------------------------------------------ validation ----
def _real(name, v):
    if isinstance(v, bool) or not isinstance(v, numbers.Real) or not np.isfinite(v):
        raise ValueError(f"`{name}` must be a finite real number, got {v!r}")
    return float(v)


def _positive(name, v):
    v = _real(name, v)
    if v <= 0:
        raise ValueError(f"`{name}` must be positive, got {v:g}")
    return v


def _int_at_least(name, v, lo):
    if isinstance(v, bool) or not isinstance(v, numbers.Integral) or v < lo:
        raise ValueError(f"`{name}` must be an integer >= {lo}, got {v!r}")
    return int(v)


def _validate_targets(y):
    """R's ``.validate_y_positive``, strict positivity half; never coerces. Finiteness is already guaranteed:
    ``validate_data`` (``ensure_all_finite``) rejects NaN / Inf in ``y`` before this runs."""
    if not np.all(y > 0):
        n = int(np.sum(y <= 0))
        raise ValueError(f"{n} target value{' is' if n == 1 else 's are'} non-positive (min = {y.min():g}). "
                         "All targets must be strictly positive for percentage-error loss.")


class _PSVRBase(RegressorMixin, BaseEstimator):
    """Shared kernel / symmetry handling and the tag. Has no ``__init__``: each concrete class declares its own
    (scikit-learn reads the signature of the concrete class)."""

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.target_tags.positive_only = True        # y_k > 0 (Assumption 2); fit() enforces it, never coerces
        return tags

    def _kernel_spec(self) -> dict:
        if self.kernel not in _KERNELS:
            raise ValueError(f"`kernel` must be one of {_KERNELS}, got {self.kernel!r}")
        if self.kernel == "rbf":
            return {"type": "rbf", "sigma": _positive("sigma", self.sigma)}
        if self.kernel == "linear":
            return {"type": "linear"}
        return {"type": "polynomial", "degree": _int_at_least("degree", self.degree, 1),
                "coef0": _real("coef0", self.coef0)}

    def _sym_a(self):
        if not isinstance(self.sym_type, str) or self.sym_type not in _SYM:
            raise ValueError(f"`sym_type` must be one of {tuple(_SYM)}, got {self.sym_type!r}")
        return _SYM[self.sym_type]

    def _validate_fit_data(self, X, y):
        X, y = validate_data(self, X, y, dtype=np.float64, y_numeric=True, ensure_min_samples=2)
        _validate_targets(y)
        # One copy, F-ordered float64, owned by the estimator: the binding rejects anything else (no silent
        # cast), and a caller mutating X after fit must not change predictions.
        return np.array(X, dtype=np.float64, order="F", copy=True), np.array(y, dtype=np.float64, copy=True)

    def _predict_with(self, X, vectors, coef):
        """``K(X, vectors) @ coef + intercept_``. ``vectors`` / ``coef`` are what the concrete class decides the
        decision function is evaluated against: the support vectors (Models 1-2, as R) or all training rows (Models
        3-4, where R prunes nothing)."""
        check_is_fitted(self, "dual_coef_")
        X = validate_data(self, X, reset=False, dtype=np.float64)
        if vectors.shape[0] == 0:          # every beta pruned: f(x) = b (R: colSums of an empty product + b)
            return np.full(X.shape[0], self.intercept_)
        K = cross_kernel_matrix(self._kernel_spec_fitted_, np.array(X, dtype=np.float64, order="F"),
                                vectors, self._a_fitted_)
        return K @ coef + self.intercept_


# ------------------------------------------------------------------------------ Models 1 & 2 ----
class MapeSVR(_PSVRBase):
    """Epsilon-SVR with the MAPE loss (R ``psvr_mape(solver = "smo")``); Model 1, or Model 2 with ``sym_type``.

    Parameters
    ----------
    C : float, default=10.0
        Regularisation. The dual box is per sample: ``0 <= alpha_k, alpha*_k <= 100 C / y_k``.
    epsilon : float, default=5.0
        Insensitivity tube half-width as a PERCENTAGE of ``y_k`` (``eps = 5`` is a 5 % tube). Not scikit-learn's
        absolute ``epsilon``.
    kernel : {"rbf", "linear", "polynomial"}, default="rbf"
    sigma : float, default=1.0
        RBF width, ``K = exp(-||x - x'||^2 / (2 sigma^2))``. Used only when ``kernel="rbf"``.
    degree : int, default=3
    coef0 : float, default=1.0
        Polynomial kernel ``(x . x' + coef0) ** degree``. Used only when ``kernel="polynomial"``.
    sym_type : {"none", "even", "odd"}, default="none"
        Symmetric kernel extension (Model 2): ``Ks(x, x') = K(x, x') + a K(x, -x')``, ``a = +1`` even, ``-1`` odd.
        Needs ``K(-x, x') = K(x, -x')`` (RBF; polynomial of even degree).
    tol : float, default=1e-3
        SMO stopping tolerance, relative to ``y`` (per-pair, ``tol * max(y_p, y_q)``).
    max_iter : int, default=100000
        SMO iteration cap. Reaching it emits a ``ConvergenceWarning``; ``converged_`` is then False.
    block_k4_enabled : bool, default=True
    alpha_couple : float, default=0.5
        Solver internals, exposed as in R.

    Attributes
    ----------
    alpha_, alpha_star_ : ndarray (n_samples,)
        Dual variables, FULL length and in TRAINING-ROW order, never pruned (what a later fold's warm start would
        be mapped from; DESIGN.md requires this, and R keeps the same pair "for warm-start").
    support_ : ndarray of int (n_support,)
        Indices into the training rows of the support vectors: ``|alpha_ - alpha_star_| > tol`` (R's ``sv_idx``,
        ``which(abs(beta) > tol)``). The SAME ``tol`` as the solver's convergence tolerance, reused as the pruning
        threshold for exact parity with R (open design item, DESIGN.md "Estimator API").
    support_vectors_ : ndarray (n_support, n_features)
        ``X_fit_[support_]`` (R's ``X_sv``), F-ordered. ``predict`` evaluates the kernel against these only.
    dual_coef_ : ndarray (n_support,)
        The PRUNED coefficients ``(alpha_ - alpha_star_)[support_]`` (R's ``beta``). 1-D, like R; scikit-learn's
        ``SVR.dual_coef_`` is the same quantity with shape ``(1, n_support)``.
    intercept_ : float
    X_fit_ : ndarray (n_samples, n_features)
        The training inputs (an owned copy). Kept for the full-length dual below.
    n_iter_ : int
    converged_ : bool
    spectral_shift_ : float
        Algorithm 2's shift (symmetric models; 0.0 otherwise).
    n_features_in_ : int

    Notes
    -----
    Requires ``y > 0`` and finite, validated in ``fit`` and never coerced; at least 2 samples; finite ``X``.
    Cross-implementation agreement with R: ``crossimpl/CROSS_IMPL.md``.
    """

    def __init__(self, C=10.0, epsilon=5.0, kernel="rbf", sigma=1.0, degree=3, coef0=1.0, sym_type="none",
                 tol=1e-3, max_iter=100000, block_k4_enabled=True, alpha_couple=0.5):
        self.C = C
        self.epsilon = epsilon
        self.kernel = kernel
        self.sigma = sigma
        self.degree = degree
        self.coef0 = coef0
        self.sym_type = sym_type
        self.tol = tol
        self.max_iter = max_iter
        self.block_k4_enabled = block_k4_enabled
        self.alpha_couple = alpha_couple

    def _validate_params(self):
        spec, a = self._kernel_spec(), self._sym_a()
        C = _positive("C", self.C)
        eps = _real("epsilon", self.epsilon)
        if eps < 0:
            raise ValueError(f"`epsilon` must be non-negative, got {eps:g}")
        tol = _positive("tol", self.tol)
        max_iter = _int_at_least("max_iter", self.max_iter, 1)
        if not isinstance(self.block_k4_enabled, (bool, np.bool_)):
            raise ValueError(f"`block_k4_enabled` must be a bool, got {self.block_k4_enabled!r}")
        couple = _real("alpha_couple", self.alpha_couple)
        return spec, a, dict(C=C, eps=eps, tol=tol, max_iter=max_iter,
                             block_k4_enabled=bool(self.block_k4_enabled), alpha_couple=couple)

    def fit(self, X, y):
        """Fit on ``X`` (n, p) and strictly positive ``y`` (n,). Validation happens here, not in ``__init__``."""
        spec, a, kw = self._validate_params()
        X, y = self._validate_fit_data(X, y)
        raw = kernel_matrix(spec, X) if a is None else sym_kernel_matrix(spec, X, a)
        if a is None:
            Omega, mu = prepare_omega_m1(raw), 0.0
        else:
            Omega, info = prepare_omega_m2(raw)
            mu = float(info["mu"])
        self._fit_prepared(Omega, y, kw)
        self._kernel_spec_fitted_, self._a_fitted_ = spec, a
        self.X_fit_ = X
        self.support_vectors_ = np.asfortranarray(X[self.support_])     # F-ordered: the binding rejects anything else
        self.spectral_shift_ = mu
        return self

    def _fit_prepared(self, Omega, y, kw, alpha_init=None, alpha_star_init=None):
        """The solve on an already-prepared Omega, with an optional PROJECTED warm start. ``fit`` never passes
        one; this is the seam a future ``psvr_cv`` function drives (DESIGN.md "Estimator API")."""
        r = _core.smo_fit(Omega, y, C=kw["C"], eps=kw["eps"], tol=kw["tol"], max_iter=kw["max_iter"],
                          n_check=-1, n_freeze=5, block_k4_enabled=kw["block_k4_enabled"],
                          alpha_couple=kw["alpha_couple"], alpha_init=alpha_init,
                          alpha_star_init=alpha_star_init, trace=False)
        self.alpha_, self.alpha_star_ = r["alpha"], r["alpha_star"]     # full length, training-row order: warm start
        beta = r["alpha"] - r["alpha_star"]
        self.support_ = np.flatnonzero(np.abs(beta) > kw["tol"])         # R: sv_idx <- which(abs(beta) > tol)
        self.dual_coef_ = beta[self.support_]
        self.intercept_ = float(r["b"])
        self.n_iter_ = int(r["iterations"])
        self.converged_ = bool(r["converged"])
        if not self.converged_:
            warnings.warn(f"SMO reached max_iter={kw['max_iter']} without converging (tol={kw['tol']:g}). "
                          "Increase max_iter or tol; see the package notes on non-convergence.",
                          ConvergenceWarning, stacklevel=3)
        return self

    def predict(self, X):
        """``K(X, support_vectors_) @ dual_coef_ + intercept_`` (``K`` symmetrised for ``sym_type != "none"``)."""
        check_is_fitted(self, "dual_coef_")          # before touching fitted attributes: NotFittedError, not AttributeError
        return self._predict_with(X, self.support_vectors_, self.dual_coef_)


# ------------------------------------------------------------------------------ Models 3 & 4 ----
class RmspeLSSVR(_PSVRBase):
    """Least-squares SVR with the RMSPE loss (R ``psvr_rmspe()``); Model 3, or Model 4 with ``sym_type``.

    One bordered linear system solved by LU (LAPACK via scipy). ``Gamma`` is the LS-SVR regularisation of the
    paper (R's ``gamma``); it is capitalised here because scikit-learn's ``gamma`` is a kernel coefficient.

    Parameters
    ----------
    Gamma : float or "auto", default="auto"
        Regularisation; the diagonal added to the kernel is ``y_k**2 / Gamma``. ``"auto"`` resolves at ``fit`` to
        ``var(y, ddof=1) * n_samples``, the same quantity R computes in ``cost_psvr_ls_data()`` (``var(y) * n``;
        Suykens et al. 2002, section 3.1.3): the kernel matrix grows with ``n_samples`` and the diagonal scales with
        ``y**2``, so a fixed Gamma regularises ever more strongly as ``n`` grows. The resolved value is stored in
        ``Gamma_``. NOTE the asymmetry with :class:`MapeSVR`: its ``C`` is a plain number (default 10) because no
        comparable derivation exists for it (R's ``cost_psvr()`` range is not derived); ``C`` should be tuned.
        R itself uses ``var(y) * n`` only as the ANCHOR of a search range (upper bound ``log2(var(y) * n) + 4``),
        not as a point default; ``"auto"`` is the centre of that anchor, not a tuned value.
    kernel, sigma, degree, coef0, sym_type :
        As in :class:`MapeSVR`.
    precondition : {"auto", "always", "never"} or float, default="auto"
        Diagonal scaling ``P = 1/y`` of the system. ``"auto"`` applies it when ``max(y) / min(y) > 10``; a number
        is that threshold (R's ``.resolve_precondition``).

    Attributes
    ----------
    dual_coef_ : ndarray (n_samples,)
        R's ``alpha`` (training-row order); ``intercept_`` : float; ``X_fit_`` : ndarray;
        ``Gamma_`` : float (the Gamma used); ``precondition_applied_`` : bool; ``n_features_in_`` : int.
    """

    def __init__(self, Gamma="auto", kernel="rbf", sigma=1.0, degree=3, coef0=1.0, sym_type="none",
                 precondition="auto"):
        self.Gamma = Gamma
        self.kernel = kernel
        self.sigma = sigma
        self.degree = degree
        self.coef0 = coef0
        self.sym_type = sym_type
        self.precondition = precondition

    def fit(self, X, y):
        """Fit on ``X`` (n, p) and strictly positive ``y`` (n,). Validation happens here, not in ``__init__``."""
        spec, a = self._kernel_spec(), self._sym_a()
        if isinstance(self.Gamma, str):
            if self.Gamma != "auto":
                raise ValueError(f'`Gamma` must be a positive number or "auto", got {self.Gamma!r}')
            gamma = None
        else:
            gamma = _positive("Gamma", self.Gamma)
        X, y = self._validate_fit_data(X, y)
        if gamma is None:      # R's cost_psvr_ls_data(): var(y) * n   (stats::var, ddof = 1)
            gamma = float(np.var(y, ddof=1) * y.shape[0])
            if not (np.isfinite(gamma) and gamma > 0):
                raise ValueError('Gamma="auto" needs var(y) > 0 (constant targets give Gamma = 0); pass Gamma explicitly')
        self.Gamma_ = gamma
        raw = kernel_matrix(spec, X) if a is None else sym_kernel_matrix(spec, X, a)
        r = solve_lssvr(raw, y, gamma, self.precondition)
        self.dual_coef_ = r["alpha"]
        self.intercept_ = float(r["b"])
        self.precondition_applied_ = bool(r["precondition_applied"])
        self._kernel_spec_fitted_, self._a_fitted_ = spec, a
        self.X_fit_ = X
        return self

    def predict(self, X):
        """``K(X, X_fit_) @ dual_coef_ + intercept_`` (``K`` symmetrised for ``sym_type != "none"``). No pruning:
        R's LS-SVR keeps every training row."""
        check_is_fitted(self, "dual_coef_")
        return self._predict_with(X, self.X_fit_, self.dual_coef_)
