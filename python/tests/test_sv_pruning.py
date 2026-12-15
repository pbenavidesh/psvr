"""Support-vector pruning parity with R (fix/sv-pruning-parity).

R's Models 1-2 prune to ``sv_idx = which(abs(beta) > tol)`` and predict against ``X_sv``; Models 3-4 prune nothing.
The estimator now does the same for MapeSVR and keeps the full-length ``alpha_`` / ``alpha_star_`` (warm start)."""
import warnings

import numpy as np
import pytest

import agreement as ag
from psvr import MapeSVR, RmspeLSSVR
from psvr._kernels import kernel_matrix, prepare_omega_m1
from test_cross_fixture import HYPER, IDS, _case, _ref

# The two converged polynomial cases where the full-dual and pruned decision functions disagreed by 0.142 / 0.048 and
# 0.017 / 0.018 (fit / pred, relative to y). With R's rule applied they agree to 1.1e-15 (measured); 1e-12 leaves 1000x.
POLY = ["mape-none-polynomial-rho1.5-s0", "mape-none-polynomial-rho1.5-s1"]


@pytest.mark.parametrize("cid", POLY)
@pytest.mark.parametrize("path", ["functional", "estimator"])
def test_pruned_fit_and_pred_match_committed_r(cid, path):
    i = IDS.index(cid)
    c, ref = _case(i), _ref(i)
    row, fails = ag.judge_case(c, ref, HYPER, path)
    assert row["conv_py"] and row["conv_R"] and not fails
    assert row["spread_fit"] < 1e-12 and row["spread_pred"] < 1e-12, (row["spread_fit"], row["spread_pred"])


@pytest.mark.parametrize("cid", POLY)
def test_unpruned_function_would_not_match(cid):
    """Control: the full dual, evaluated as before the change, is far from R. Proves the test above can fail."""
    i = IDS.index(cid)
    c, ref = _case(i), _ref(i)
    m = MapeSVR(C=HYPER["C"], epsilon=HYPER["eps"], tol=HYPER["tol"], max_iter=HYPER["max_iter"], kernel="polynomial",
                degree=HYPER["degree"], coef0=HYPER["coef0"]).fit(c["X"], c["y"])
    spec = ag.spec_of("polynomial", degree=HYPER["degree"], coef0=HYPER["coef0"])
    full = ag.cross_kernel(spec, c["Xnew"], c["X"], None) @ (m.alpha_ - m.alpha_star_) + m.intercept_
    assert np.max(np.abs(full - np.asarray(ref["pred"])) / c["ynew"]) > 1e-3


def _fit(cid):
    c = _case(IDS.index(cid))
    kern = dict(kernel=c["kernel"], sym_type={None: "none", 1: "even", -1: "odd"}[c["a"]])
    kern.update(sigma=HYPER["sigma"], degree=HYPER["degree"], coef0=HYPER["coef0"])
    m = MapeSVR(C=HYPER["C"], epsilon=HYPER["eps"], tol=HYPER["tol"], max_iter=HYPER["max_iter"], **kern)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")            # some cases hit max_iter; irrelevant to the pruning statements
        m.fit(c["X"], c["y"])
    return m, c


@pytest.mark.parametrize("cid", POLY + ["mape-none-rbf-rho10-s0", "mape-even-rbf-rho10-s0", "mape-odd-rbf-rho10-s1"])
def test_support_state_shapes_and_consistency(cid):
    m, c = _fit(cid)
    N = len(c["y"])
    beta = m.alpha_ - m.alpha_star_
    assert m.alpha_.shape == m.alpha_star_.shape == (N,)                      # full length, never pruned
    assert np.array_equal(m.support_, np.flatnonzero(np.abs(beta) > HYPER["tol"]))
    assert np.all(np.diff(m.support_) > 0)                                    # ascending: training-row order
    assert m.dual_coef_.shape == (len(m.support_),)
    assert np.array_equal(m.dual_coef_, beta[m.support_])
    assert m.support_vectors_.shape == (len(m.support_), c["X"].shape[1])
    assert np.array_equal(m.support_vectors_, m.X_fit_[m.support_])
    assert m.support_vectors_.flags.f_contiguous
    # everything pruned away is inside the band; everything kept is outside it
    rest = np.setdiff1d(np.arange(N), m.support_)
    assert np.all(np.abs(beta[rest]) <= HYPER["tol"]) and np.all(np.abs(m.dual_coef_) > HYPER["tol"])


def test_polynomial_case_really_prunes_a_nonzero_beta():
    m, _ = _fit(POLY[0])
    beta = m.alpha_ - m.alpha_star_
    assert np.count_nonzero((beta != 0) & (np.abs(beta) <= HYPER["tol"])) == 4    # the pruned band is occupied
    assert len(m.support_) == 5


def test_alpha_stays_full_length_in_training_row_order_and_warm_start_runs():
    """alpha_/alpha_star_ are indexed by training row (python/DESIGN.md: the cross-fold warm start maps them by sample
    id). Row order is shown by permuting the rows: the full-length duals permute with them; the support indices are
    the same SET of samples. The warm-start seam still accepts them."""
    m, c = _fit("mape-none-rbf-rho10-s0")
    perm = np.random.default_rng(0).permutation(len(c["y"]))
    kern = {k: getattr(m, k) for k in ("C", "epsilon", "tol", "max_iter", "kernel", "sigma", "degree", "coef0", "sym_type")}
    p = MapeSVR(**kern).fit(c["X"][perm], c["y"][perm])
    assert np.allclose(p.alpha_ - p.alpha_star_, (m.alpha_ - m.alpha_star_)[perm], atol=1e-2)   # same dual, permuted rows
    assert set(perm[p.support_]) == set(m.support_)
    Om = prepare_omega_m1(kernel_matrix({"type": "rbf", "sigma": m.sigma}, np.asfortranarray(c["X"])))
    kw = dict(C=m.C, eps=m.epsilon, tol=m.tol, max_iter=m.max_iter, block_k4_enabled=True, alpha_couple=0.5)
    w = MapeSVR(**kern)
    w._fit_prepared(Om, c["y"], kw, alpha_init=m.alpha_, alpha_star_init=m.alpha_star_)
    assert w.alpha_.shape == (len(c["y"]),) and w.converged_
    assert np.array_equal(w.support_, np.flatnonzero(np.abs(w.alpha_ - w.alpha_star_) > m.tol))


def test_empty_support_predicts_the_intercept():
    X = np.random.default_rng(1).uniform(1, 2, (12, 2))
    y = np.random.default_rng(2).uniform(5, 6, 12)
    m = MapeSVR(tol=1e6, epsilon=50.0).fit(X, y)
    assert m.support_.size == 0 and m.support_vectors_.shape == (0, 2) and m.dual_coef_.shape == (0,)
    assert np.array_equal(m.predict(X[:3]), np.full(3, m.intercept_))


def test_rmspe_does_not_prune():
    """R's LS-SVR keeps every training row: no support_, dual_coef_ of length N, predict against X_fit_."""
    c = _case(IDS.index("rmspe-none-rbf-rho10-s0"))
    r = RmspeLSSVR(Gamma=HYPER["gamma"], sigma=HYPER["sigma"]).fit(c["X"], c["y"])
    assert r.dual_coef_.shape == (len(c["y"]),)
    assert not hasattr(r, "support_") and not hasattr(r, "support_vectors_")
