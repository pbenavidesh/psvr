"""scikit-learn compatibility and the estimator's own contract.

``parametrize_with_checks`` runs scikit-learn's full ``check_estimator`` battery, one pytest item per check, for 10 CHOSEN
configurations of the two estimators (sym_type none/even/odd with RBF, linear, non-symmetric polynomial; no even/odd
polynomial: an even degree-2 kernel spans only even monomials and cannot fit the check's linear trend, a property of the
model). It is NOT true that every default-constructed instance passes: see the comment at ``ESTIMATORS``. NOTHING is in ``expected_failed_checks``: no
check is waived. The one configuration choice is the regularisation of the symmetric LS-SVR instances, see
``ESTIMATORS``.
"""
import warnings

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning, NotFittedError
from sklearn.utils.estimator_checks import parametrize_with_checks

from psvr import MapeSVR, RmspeLSSVR

# Gamma="auto" (var(y) * n, R's cost_psvr_ls_data() anchor) is the default, so the default-constructed symmetric
# instances pass check_estimator without a per-instance Gamma. At the old fixed default Gamma = 10 both symmetric
# instances failed check_regressors_train (score(X, y) > 0.5 on its own training data). That check scores the
# TRAINING fit only: see DESIGN.md "Estimator API" for what passing does and does not show.
ESTIMATORS = [
    MapeSVR(), MapeSVR(sym_type="even"), MapeSVR(sym_type="odd"),
    MapeSVR(kernel="linear"), MapeSVR(kernel="polynomial", degree=2),
    RmspeLSSVR(), RmspeLSSVR(sym_type="even"), RmspeLSSVR(sym_type="odd"),
    RmspeLSSVR(kernel="linear"), RmspeLSSVR(kernel="polynomial", degree=2),
]


@parametrize_with_checks(ESTIMATORS)
def test_sklearn_check_estimator(estimator, check):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)    # tiny random problems: reported via converged_
        check(estimator)


# ---------------------------------------------------------------------- the estimator's own contract ----
def _xy(n=30, p=3, seed=0):
    g = np.random.default_rng(seed)
    X = g.standard_normal((n, p))
    return X, np.exp(0.3 * X[:, 0] + 0.1 * g.standard_normal(n)) + 0.5


@pytest.mark.parametrize("cls", [MapeSVR, RmspeLSSVR])
def test_init_stores_verbatim_and_validates_nothing(cls):
    bad = dict(kernel="nonsense", sym_type="sideways", sigma=-1, degree=0)
    est = cls(**bad)                        # must not raise
    assert est.get_params()["kernel"] == "nonsense"
    est.set_params(sigma=-5)                # must not raise either
    with pytest.raises(ValueError):
        est.fit(*_xy())                     # ... and fit is where it is refused


@pytest.mark.parametrize("cls", [MapeSVR, RmspeLSSVR])
def test_positive_target_tag_and_enforcement(cls):
    from sklearn.utils import get_tags
    assert get_tags(cls()).target_tags.positive_only is True
    X, y = _xy()
    for bad, msg in ((0.0, "non-positive"), (-1.0, "non-positive"), (np.nan, "NaN"), (np.inf, "infinity")):
        y2 = y.copy(); y2[3] = bad
        with pytest.raises(ValueError, match=msg):
            cls().fit(X, y2)
    y3 = y.copy()
    cls().fit(X, y3)
    assert np.array_equal(y3, y), "fit must not modify y"


@pytest.mark.parametrize("cls", [MapeSVR, RmspeLSSVR])
def test_requires_two_samples_and_finite_x(cls):
    X, y = _xy()
    with pytest.raises(ValueError, match="1 sample"):
        cls().fit(X[:1], y[:1])
    Xn = X.copy(); Xn[0, 0] = np.nan
    with pytest.raises(ValueError):
        cls().fit(Xn, y)


def test_hyperparameter_validation():
    X, y = _xy()
    for kw in (dict(C=0), dict(C=-1), dict(C=np.inf), dict(epsilon=-1), dict(tol=0), dict(max_iter=0),
               dict(max_iter=1.5), dict(sigma=0), dict(kernel="polynomial", degree=0), dict(sym_type="x"),
               dict(block_k4_enabled="yes"), dict(C=True)):
        with pytest.raises(ValueError):
            MapeSVR(**kw).fit(X, y)
    for kw in (dict(Gamma=0), dict(Gamma=-2), dict(Gamma="scale"), dict(Gamma=None), dict(precondition="sometimes"), dict(precondition=-1.0),
               dict(precondition=True)):
        with pytest.raises(ValueError):
            RmspeLSSVR(**kw).fit(X, y)
    # kernel parameters of a kernel that is not selected are not validated (R's make_kernel does the same)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)     # linear kernel: the documented SMO non-convergence
        MapeSVR(kernel="linear", sigma=-1, degree=0).fit(X, y)


def test_non_convergence_is_a_warning_and_a_flag():
    X, y = _xy()
    with pytest.warns(ConvergenceWarning, match="max_iter"):
        est = MapeSVR(max_iter=1).fit(X, y)
    assert est.converged_ is False and est.n_iter_ == 1
    assert MapeSVR().fit(X, y).converged_ is True


def test_fitted_state_and_unfitted_predict():
    X, y = _xy()
    for cls in (MapeSVR, RmspeLSSVR):
        with pytest.raises(NotFittedError):
            cls().predict(X)
    m = MapeSVR(sym_type="even").fit(X, y)
    # alpha / alpha* kept apart and in training-row order (a future psvr_cv maps them by sample id)
    assert m.alpha_.shape == m.alpha_star_.shape == (len(y),)
    # dual_coef_ is the PRUNED beta (R's beta[sv_idx]); alpha_/alpha_star_ stay full length
    assert np.array_equal(m.dual_coef_, (m.alpha_ - m.alpha_star_)[m.support_])
    assert np.all(m.alpha_ >= 0) and np.all(m.alpha_star_ >= 0)
    assert np.all(m.alpha_ <= 100 * m.C / y * (1 + 1e-12)) and np.all(m.alpha_star_ <= 100 * m.C / y * (1 + 1e-12))
    assert abs(m.alpha_.sum() - m.alpha_star_.sum()) <= 1e-9 * (1 + (m.alpha_ + m.alpha_star_).sum())
    assert m.X_fit_.shape == X.shape and m.spectral_shift_ >= 0
    assert MapeSVR().fit(X, y).spectral_shift_ == 0.0
    r = RmspeLSSVR().fit(X, y)
    assert r.dual_coef_.shape == (len(y),) and isinstance(r.precondition_applied_, bool)


def test_precondition_auto_rule_reaches_the_estimator():
    X, y = _xy()
    lo = np.linspace(1.0, 5.0, len(y))                     # ratio 5 < 10: auto does not precondition
    hi = np.linspace(1.0, 50.0, len(y))                    # ratio 50 > 10: auto preconditions
    assert RmspeLSSVR().fit(X, lo).precondition_applied_ is False
    assert RmspeLSSVR().fit(X, hi).precondition_applied_ is True
    assert RmspeLSSVR(precondition="always").fit(X, lo).precondition_applied_ is True
    assert RmspeLSSVR(precondition="never").fit(X, hi).precondition_applied_ is False
    assert RmspeLSSVR(precondition=4.0).fit(X, lo).precondition_applied_ is True       # threshold 4 < ratio 5


def test_fit_owns_its_inputs_and_is_layout_independent():
    X, y = _xy()
    for cls in (MapeSVR, RmspeLSSVR):
        ref = cls().fit(X, y)
        for Xv in (np.asfortranarray(X), np.ascontiguousarray(X), X.astype(np.float64).copy(order="C")):
            e = cls().fit(Xv, y)
            assert np.array_equal(e.dual_coef_, ref.dual_coef_) and e.intercept_ == ref.intercept_
        Xm = X.copy()
        e = cls().fit(Xm, y)
        before = e.predict(X)
        Xm[:] = 0.0                                          # caller mutates its array after fit
        assert np.array_equal(e.predict(X), before)
        assert not np.shares_memory(e.X_fit_, Xm)


def test_clone_and_pickle_roundtrip_predicts_identically():
    import pickle
    X, y = _xy()
    for est in (MapeSVR(sym_type="odd"), RmspeLSSVR(sym_type="even")):
        est.fit(X, y)
        p0 = est.predict(X)
        assert np.array_equal(pickle.loads(pickle.dumps(est)).predict(X), p0)
        c = clone(est)
        assert not hasattr(c, "dual_coef_")
        assert np.array_equal(c.fit(X, y).predict(X), p0)       # deterministic: same bits from a clone


def test_prepared_solve_seam_for_a_future_psvr_cv():
    """``_fit_prepared`` is the entry a fold loop will drive: prepared Omega + optional projected duals.
    A cold call must reproduce ``fit`` exactly; a warm start from the solution must converge at once."""
    from psvr._kernels import kernel_matrix, prepare_omega_m1
    X, y = _xy()
    est = MapeSVR().fit(X, y)
    kw = dict(C=est.C, eps=est.epsilon, tol=est.tol, max_iter=est.max_iter,
              block_k4_enabled=True, alpha_couple=0.5)
    Om = prepare_omega_m1(kernel_matrix({"type": "rbf", "sigma": est.sigma}, np.asfortranarray(X)))
    cold = MapeSVR()._fit_prepared(Om, y, kw)
    assert np.array_equal(cold.alpha_, est.alpha_) and cold.intercept_ == est.intercept_
    warm = MapeSVR()._fit_prepared(Om, y, kw, alpha_init=est.alpha_, alpha_star_init=est.alpha_star_)
    assert warm.converged_ and warm.n_iter_ <= est.n_iter_


R_GAMMA_AUTO = 36.932827272727273     # R: var(y) * length(y), y as below


def test_gamma_auto_matches_r_and_explicit():
    """Gamma="auto" is var(y, ddof=1) * n, the quantity R's cost_psvr_ls_data() computes; value below is R's
    ``var(y) * length(y)`` printed with %.17g for this y."""
    y = np.array([0.8, 1.3, 2.9, 0.55, 4.1, 1.7, 0.92, 3.3, 2.2, 1.05, 6.4, 0.71])
    X = np.random.default_rng(3).standard_normal((len(y), 2))
    est = RmspeLSSVR().fit(X, y)
    assert RmspeLSSVR().get_params()["Gamma"] == "auto"
    assert est.Gamma_ == pytest.approx(R_GAMMA_AUTO, rel=1e-14)
    ex = RmspeLSSVR(Gamma=est.Gamma_).fit(X, y)             # auto == the explicit number it resolves to
    assert np.array_equal(est.dual_coef_, ex.dual_coef_) and est.intercept_ == ex.intercept_
    assert RmspeLSSVR(Gamma=7.5).fit(X, y).Gamma_ == 7.5
    with pytest.raises(ValueError, match="var"):
        RmspeLSSVR().fit(X, np.full(len(y), 2.0))           # constant y: Gamma = 0, refused, not coerced
