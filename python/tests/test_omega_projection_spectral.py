"""Part B functional layer: Omega assembly + jitter (B1), spectral shift (B2),
warm-start projection (B3), against the R-generated fixtures.

ASSERTED bit for bit: these are R-faithful transcriptions (same operations, same
order, R's sequential long-double sums and netlib dgemv, see psvr/_rnum.py), so the
reference is an identity, not a tolerance. Kernel-fed variants, where the input
itself carries the Part A kernel drift, are REPORTED, with a documented tripwire.
"""
import numpy as np
import pytest

import psvr
from psvr import _rnum
from psvr._kernels import (JITTER, add_to_diagonal, kernel_matrix, prepare_omega_m1,
                           prepare_omega_m2, sym_kernel_matrix)
from psvr._spectral import adaptive_spectral_shift
from psvr._warm_start import project, warm_start_init
from bounds import spec_sym_bound
from conftest import deviation, fixture_keys, ulp_distance

# Bit-identity of Algorithms 1 and 2 with R holds where numpy.longdouble is the x87 80-bit type (x86-64
# Linux / macOS-x86): R's sum() accumulates in long double. Elsewhere (MSVC, arm64) these are expected to
# differ by a few ulp, which is a platform fact and not a defect; the other tests do not depend on it.
needs_x87 = pytest.mark.skipif(not _rnum.LONGDOUBLE_IS_X87, reason="numpy.longdouble is not x87 80-bit here")
BITS = lambda a: np.ascontiguousarray(a, dtype=np.float64).view(np.int64)
KERNEL_SPECS = {
    "rbf": {"type": "rbf", "sigma": 1.5}, "lin": {"type": "linear"}, "linear": {"type": "linear"},
    "poly2": {"type": "polynomial", "degree": 2, "coef0": 1.0}, "poly2n": {"type": "polynomial", "degree": 2, "coef0": -1.0},
    "poly2m": {"type": "polynomial", "degree": 2, "coef0": -0.1}, "poly3": {"type": "polynomial", "degree": 3, "coef0": 1.0},
    "poly3n": {"type": "polynomial", "degree": 3, "coef0": -1.0}, "poly4": {"type": "polynomial", "degree": 4, "coef0": 1.0},
}


# ======================================================================= B1 ==
def test_jitter_constants_are_not_uniform():
    """Verified against R/mape_svr.R:55, mape_sym_svr.R:68, rmspe_lssvr.R:26, rmspe_sym_lssvr.R:33.
    R's own comment at mape_sym_svr.R:56 says "Same convention used by Model 4"; Model 4's 1e-6 on the same
    halved matrix is what contradicts it most directly (Model 2 applies 0.5e-6)."""
    assert JITTER == {"m1": 1e-6, "m2": 0.5e-6, "m3": 1e-6, "m4": 1e-6}
    # the effective regularisation of the symmetrised kernel differs 2x between Models 2 and 4
    assert JITTER["m4"] == 2 * JITTER["m2"]


@pytest.mark.parametrize("cn", ["m1_rbf", "m1_poly3", "m2_even_rbf", "m2_odd_rbf", "m2_even_poly2",
                                "m1_rbf_lognorm", "m2_odd_poly2neg", "m1_linear_cap", "m2_even_poly4_cap"])
@needs_x87
def test_prepare_omega_from_r_raw_is_byte_exact(fx, report, cn):
    """The library's preparation (jitter, and Algorithm 2 for Model 2) turns R's raw kernel into
    the matrix the core received, byte for byte. This includes the shift-firing case."""
    meta = fx.solver_cases[cn]
    raw, Om = fx.arr(f"solver/{cn}/Omega_raw"), fx.arr(f"solver/{cn}/Omega")
    if meta["model"] == "mape":
        got, spec = prepare_omega_m1(raw), None
    else:
        got, spec = prepare_omega_m2(raw)
        mu_ref = fx.arr(f"solver/{cn}/mu")[0]
        assert spec["mu"] == mu_ref
        assert spec["branch_taken"] == meta["preparation"]["spectral"]["branch"]
    assert np.array_equal(BITS(got), BITS(Om))
    report("Omega preparation from R's raw kernel (library functions)", case=cn,
           branch="n/a" if spec is None else spec["branch_taken"], mu=0.0 if spec is None else spec["mu"])


@pytest.mark.parametrize("name", ["rbf", "linear", "poly2", "poly3", "poly4"])
@pytest.mark.parametrize("a", [1, -1])
def test_sym_kernel_matrix_matches_r_formula_exactly(fx, name, a):
    """sym_kernel_matrix on R's own blocks reproduces R's Omega_s bit for bit (identity);
    from the binding's kernels it is within the Part A composed bound (test_fixture_kernels)."""
    X1 = fx.arr("kern/X1")
    mine = sym_kernel_matrix(KERNEL_SPECS[name], X1, a)
    assert mine.flags["F_CONTIGUOUS"]
    KR, KnR = fx.arr(f"kern/{name}/self"), fx.arr(f"kern/{name}/neg")
    ref = fx.arr(f"kern/{name}/sym_{'even' if a == 1 else 'odd'}")
    assert np.array_equal(BITS(0.5 * (KR + a * KnR)), BITS(ref))
    # ... and the PORTED function, built from X, against R's matrix within the Part A composed bound
    bound, _ = spec_sym_bound(KERNEL_SPECS[name], X1, KR, KnR)
    assert np.all(np.abs(mine - ref) <= bound), f"{name} a={a}: max use {np.max(np.abs(mine - ref) / bound):.3g}"


def test_sym_kernel_matrix_sign_of_a_is_load_bearing():
    """A flipped `a` must be caught by the same bound: it changes Omega_s by ~|K*| >> the bound."""
    X = np.asfortranarray(np.random.default_rng(0).normal(size=(30, 4)))
    for name in ("rbf", "poly2"):
        spec = KERNEL_SPECS[name]
        K, Kn = kernel_matrix(spec, X), kernel_matrix(spec, X, np.asfortranarray(-X))
        bound, _ = spec_sym_bound(spec, X, K, Kn)
        for a in (1, -1):
            wrong = 0.5 * (K + (-a) * Kn)
            assert np.any(np.abs(wrong - sym_kernel_matrix(spec, X, a)) > bound)


def test_sym_kernel_matrix_validates_a():
    with pytest.raises(ValueError, match="`a` must be 1"):
        sym_kernel_matrix(KERNEL_SPECS["rbf"], np.zeros((3, 2)), 0)


def test_add_to_diagonal_is_in_place_and_touches_only_the_diagonal():
    M = np.asfortranarray(np.arange(9, dtype=float).reshape(3, 3))
    ref = M.copy()
    out = add_to_diagonal(M, 0.25)
    assert out is M
    assert np.array_equal(M - ref, 0.25 * np.eye(3))


# ======================================================================= B2 ==
def test_spectral_every_branch_is_covered(fxb):
    cases = fxb.meta["spec_cases"]
    assert {c["branch"] for c in cases.values()} == {"no_shift", "shifted"}
    iters = {tuple(c["n_power_iterations"]) for c in cases.values()}
    assert (1, 0) in iters          # Pass-1 early return (zero matrix)
    assert any(i[1] == 1 and i[0] == 5 for i in iters)   # Pass-2 degenerate branch
    assert (20, 20) in iters        # T_pi honoured


@pytest.mark.parametrize("cn", fixture_keys("psvr_fixtures_b", "spec_cases"))
@needs_x87
def test_spectral_shift_bit_identical_to_r(fxb, report, cn):
    c = fxb.meta["spec_cases"][cn]
    Om = fxb.arr(f"spec/{cn}/Omega_in")
    out = fxb.arr(f"spec/{cn}/out")                  # mu, lambda_min_hat, lambda_max_hat (binary64)
    r = adaptive_spectral_shift(Om, **(c["args"] or {}))
    mine = np.array([r["mu"], r["lambda_min_hat"], r["lambda_max_hat"]])
    assert np.array_equal(BITS(mine), BITS(out))
    assert r["branch_taken"] == c["branch"]
    assert list(r["n_power_iterations"]) == list(fxb.arr(f"spec/{cn}/n_iter"))
    if r["mu"] != 0.0:
        chk = Om.copy(order="F")
        add_to_diagonal(chk, r["mu"])
        assert np.array_equal(BITS(r["Omega_use"]), BITS(chk))
    else:
        assert r["Omega_use"] is Om or np.array_equal(BITS(r["Omega_use"]), BITS(Om))
    report("Algorithm 2 vs R (bit-identical; mu, lambda_min_hat, lambda_max_hat)", case=cn, N=Om.shape[0],
           branch=r["branch_taken"], iters=tuple(r["n_power_iterations"]), mu=r["mu"],
           lambda_min_hat=r["lambda_min_hat"], lambda_max_hat=r["lambda_max_hat"])


def _native_spectral(Om, T=5, d=1e-8):
    """What a plain numpy transcription would do (np.sum pairwise, @ via numpy's BLAS)."""
    N = Om.shape[0]
    v0 = np.ones(N) / np.sqrt(N)
    v = v0
    for _ in range(T):
        Av = Om @ v
        v = Av / np.sqrt(np.sum(Av * Av))
    lmax = float(v @ (Om @ v))
    rho, v = abs(lmax), v0
    for _ in range(T):
        Av = rho * v - Om @ v
        v = Av / np.sqrt(np.sum(Av * Av))
    lmin = float(v @ (Om @ v))
    return lmin, lmax, (0.0 if lmin >= -d else -lmin + d)


@pytest.mark.parametrize("cn", ["rbf_even_n100", "poly3_odd_n80", "poly2n_odd_n100", "poly2m_odd_n60",
                                "poly2n_odd_scaled", "wigner_n50", "poly3n_even_n60"])
def test_spectral_ablation_native_numpy_ops(fxb, report, cn):
    """Why _rnum exists: the same algorithm with numpy's sum/@ is NOT bit-equal to R. REPORT, with a
    sanity tripwire: the estimates must still agree to 1e-12 relative to the spectral scale (power
    iteration on a fixed matrix is well conditioned; a larger gap means a logic error, not rounding)."""
    Om = fxb.arr(f"spec/{cn}/Omega_in")
    out = fxb.arr(f"spec/{cn}/out")
    lmin, lmax, mu = _native_spectral(Om)
    scale = max(abs(out[1]), abs(out[2]))
    assert abs(lmin - out[1]) <= 1e-12 * scale and abs(lmax - out[2]) <= 1e-12 * scale
    report("Algorithm 2 with native numpy ops vs R (ablation)", case=cn,
           bit_equal=bool(np.array_equal(BITS([mu, lmin, lmax]), BITS(out))),
           dlmin_over_scale=abs(lmin - out[1]) / scale, dlmax_over_scale=abs(lmax - out[2]) / scale,
           dmu_over_scale=abs(mu - out[0]) / scale)


@pytest.mark.parametrize("cn", ["rbf_odd_n100", "poly3_odd_n80", "poly2n_odd_n100", "poly2m_odd_n60",
                                "poly2n_odd_scaled", "poly3n_even_n60", "linear_odd_n50"])
def test_spectral_from_binding_kernel_does_not_amplify_drift(fxb, report, cn):
    """The estimates computed from the binding's own kernel (which carries the Part A drift) against R's.
    REPORTED; tripwire at 1e-11 of the spectral scale. No branch flips, and mu tracks the input drift
    instead of amplifying it (the Rayleigh quotients are smooth functions of Omega_s)."""
    c = fxb.meta["spec_cases"][cn]
    k = c["kernel"]
    X = fxb.arr(f"spec/{cn}/X")
    raw_py = sym_kernel_matrix(KERNEL_SPECS[k["name"]], X, k["a"])
    raw_R = fxb.arr(f"spec/{cn}/Omega_raw")
    Om = add_to_diagonal(raw_py.copy(order="F"), JITTER["m2"])
    r = adaptive_spectral_shift(Om)
    out = fxb.arr(f"spec/{cn}/out")
    scale = max(abs(out[1]), abs(out[2]))
    in_drift = float(np.abs(raw_py - raw_R).max() / np.abs(raw_R).max())
    assert r["branch_taken"] == c["branch"]
    assert abs(r["lambda_min_hat"] - out[1]) <= 1e-11 * scale
    assert abs(r["lambda_max_hat"] - out[2]) <= 1e-11 * scale
    report("Algorithm 2 fed the binding's kernel vs R (drift propagation)", case=cn, branch=r["branch_taken"],
           input_drift_rel_to_max=in_drift, dlmin_over_scale=abs(r["lambda_min_hat"] - out[1]) / scale,
           dlmax_over_scale=abs(r["lambda_max_hat"] - out[2]) / scale,
           dmu_over_scale=abs(r["mu"] - out[0]) / scale)


# ======================================================================= B3 ==
@pytest.mark.parametrize("cn", fixture_keys("psvr_fixtures_b", "proj_cases"))
@needs_x87
def test_projection_bit_identical_to_r(fxb, report, cn):
    c = fxb.meta["proj_cases"][cn]
    a0, s0, Ck = (fxb.arr(f"proj/{cn}/{n}") for n in ("alpha0", "alpha_star0", "C_k"))
    r = project(a0, s0, c["N"], Ck)
    assert np.array_equal(BITS(r["alpha"]), BITS(fxb.arr(f"proj/{cn}/alpha")))
    assert np.array_equal(BITS(r["alpha_star"]), BITS(fxb.arr(f"proj/{cn}/alpha_star")))
    assert np.array_equal(BITS([r["lambda_"], r["lambda_bisect"]]), BITS(fxb.arr(f"proj/{cn}/lambda")))
    assert (r["branch"], r["polish"], r["bisect_iters"], r["n_free"]) == (c["branch"], c["polish"], c["bisect_iters"], c["n_free"])
    out = warm_start_init(a0, s0, c["N"], Ck)          # the public path, with the feasibility check
    assert np.array_equal(BITS(out["alpha"]), BITS(r["alpha"]))
    report("Algorithm 1 vs R (bit-identical: alpha, alpha*, lambda)", case=cn, source=c["source"], N=c["N"],
           in_box=c["in_box"], branch=r["branch"], polish=r["polish"], bisect_iters=r["bisect_iters"],
           eq_resid=abs(float(np.sum(r["alpha"] - r["alpha_star"]))))


def test_projection_fixture_covers_every_branch_and_both_violation_signs(fxb):
    cs = fxb.meta["proj_cases"].values()
    assert {"lo", "hi", "bisect"} <= {c["branch"] for c in cs}
    assert {"accepted", "rejected", "n_free_0"} <= {c["polish"] for c in cs}
    assert any(c["cap200"] for c in cs)
    assert any(c["violation"] > 0 and c["in_box"] for c in cs) and any(c["violation"] < 0 and c["in_box"] for c in cs)
    assert any(not c["in_box"] for c in cs)
    assert any(c["source"] == "psvr_cv" for c in cs)


@needs_x87
def test_projection_closes_the_loop_with_the_phase1_fixture(fx, fxb):
    """Python projection of R's pre-projection vectors == the projected vectors Phase 1 stored."""
    cn = "phase1_m1_rbf_warm_pre"
    assert np.array_equal(BITS(fxb.arr(f"proj/{cn}/X")), BITS(fx.arr("solver/m1_rbf_warm/X")))
    r = project(fxb.arr(f"proj/{cn}/alpha0"), fxb.arr(f"proj/{cn}/alpha_star0"), 100, fxb.arr(f"proj/{cn}/C_k"))
    assert np.array_equal(BITS(r["alpha"]), BITS(fx.arr("solver/m1_rbf_warm/alpha_init")))
    assert np.array_equal(BITS(r["alpha_star"]), BITS(fx.arr("solver/m1_rbf_warm/alpha_star_init")))


@pytest.mark.parametrize("cn", fixture_keys("psvr_fixtures_b", "proj_cases"))
def test_r_projected_starts_pass_the_binding_feasibility_check(fxb, cn):
    """DESIGN.md noted psvr_cv() starts had never been through the binding's own check (box and
    sum equality, the latter RELATIVE: 1e-9 (1 + sum(alpha + alpha*))). R's check is ABSOLUTE
    (1e-9 max C_k). Both must accept what R's projection produces. Cases with a real y use it;
    the others rebuild y from C_k = 100 C / y with C = 10 (only the box matters here)."""
    c = fxb.meta["proj_cases"][cn]
    a, s, Ck = (fxb.arr(f"proj/{cn}/{n}") for n in ("alpha", "alpha_star", "C_k"))
    C = float(c.get("C", 10.0))
    y = fxb.arr(f"proj/{cn}/y") if fxb.has(f"proj/{cn}/y") else 100.0 * C / Ck
    N = c["N"]
    if not np.all(a <= 100.0 * C / y) or not np.all(s <= 100.0 * C / y):
        pytest.skip("synthetic C_k not reproducible from y (box compared in ulps)")
    Om = np.asfortranarray(np.eye(N))
    r = psvr.smo_fit(Om, y, C=C, eps=5.0, max_iter=1, alpha_init=a, alpha_star_init=s)
    assert r["alpha"].shape == (N,)


def test_projection_errors_and_degenerate_inputs():
    with pytest.raises(ValueError, match="`alpha_init` has length 2 but training set has N = 3"):
        project(np.zeros(2), None, 3, np.ones(3))
    with pytest.raises(ValueError, match="`alpha_star_init` has length"):
        project(None, np.zeros(2), 3, np.ones(3))
    r = project(None, None, 0, np.zeros(0))
    assert r["alpha"].size == 0
    out = warm_start_init(None, None, 4, np.full(4, 2.0))      # None -> zeros: x = 0 is feasible
    assert not out["alpha"].any() and not out["alpha_star"].any()


def test_projection_ablation_numpy_sum_is_not_bit_equal(fxb, report, monkeypatch):
    """Why rsum matters: swapping R's sequential long-double sum for numpy's pairwise double sum
    changes which cases are bit-equal. REPORT (and assert the unmodified port is exact above)."""
    import psvr._warm_start as ws
    monkeypatch.setattr(ws, "rsum", lambda x: float(np.sum(np.asarray(x, dtype=np.float64))))
    n_eq = n_tot = 0
    worst_ulp = 0
    for cn, c in fxb.meta["proj_cases"].items():
        r = ws.project(fxb.arr(f"proj/{cn}/alpha0"), fxb.arr(f"proj/{cn}/alpha_star0"), c["N"], fxb.arr(f"proj/{cn}/C_k"))
        ref = fxb.arr(f"proj/{cn}/alpha")
        n_tot += 1
        n_eq += bool(np.array_equal(BITS(r["alpha"]), BITS(ref)))
        worst_ulp = max(worst_ulp, int(ulp_distance(r["alpha"], ref).max()))
    report("Algorithm 1 with numpy float64 sums instead of R's long-double sums", cases_bit_equal=n_eq,
           cases=n_tot, worst_ulp=worst_ulp)


def test_rnum_helpers():
    x = np.array([1e16, 1.0, -1e16, 1.0])
    assert _rnum.rsum(x) == 2.0 if _rnum.LONGDOUBLE_IS_X87 else True   # long double keeps the 1.0s
    assert _rnum.rsum([]) == 0.0
    A = np.asfortranarray(np.arange(6, dtype=float).reshape(3, 2))
    assert np.array_equal(_rnum.matvec_ref(A, np.array([1.0, 2.0])), A @ np.array([1.0, 2.0]))
    assert _rnum.dot_ref(np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0])) == 32.0
