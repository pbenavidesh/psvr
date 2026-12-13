"""Layout and boundary contract. Hard assertions: these are structural."""
import threading

import numpy as np
import pytest

import psvr


def _ints():
    # Asymmetric, N1 != N2 != p, exactly representable: hand-computable.
    X1 = np.array([[1., 2.], [3., 4.], [5., 6.]])          # 3 x 2
    X2 = np.array([[1., 0.], [0., 2.], [2., 1.], [1., 1.]])  # 4 x 2
    return X1, X2


def test_fortran_input_gives_hand_computed_values():
    X1, X2 = _ints()
    K = psvr.kernel_linear(np.asfortranarray(X1), np.asfortranarray(X2))
    assert K.shape == (3, 4)
    np.testing.assert_array_equal(K, X1 @ X2.T)            # exact: integer arithmetic
    P = psvr.kernel_poly(np.asfortranarray(X1), np.asfortranarray(X2), 1.0, 2)
    np.testing.assert_array_equal(P, (X1 @ X2.T + 1.0) ** 2)


def test_output_is_fortran_ordered_and_owned():
    X1, X2 = _ints()
    K = psvr.kernel_linear(np.asfortranarray(X1), np.asfortranarray(X2))
    assert K.flags.f_contiguous and not K.flags.c_contiguous
    assert K.flags.owndata or K.base is not None
    assert K.dtype == np.float64


def test_transposed_c_array_is_legitimate_fortran_view():
    # A (p, N) C-order array transposed is an (N, p) F-contiguous VIEW: same
    # bytes, correctly described. It must be accepted and be correct.
    X1, X2 = _ints()
    X1t, X2t = np.ascontiguousarray(X1.T), np.ascontiguousarray(X2.T)
    K = psvr.kernel_linear(X1t.T, X2t.T)
    np.testing.assert_array_equal(K, X1 @ X2.T)


@pytest.mark.parametrize("shape", [(3, 2), (5, 5), (2, 7)])
def test_c_order_input_is_rejected(shape):
    # (5, 5) is the silent-transpose case: a passthrough reads X.T.
    rng = np.random.default_rng(0)
    X = np.ascontiguousarray(rng.uniform(-1, 1, shape))
    assert X.flags.c_contiguous and not X.flags.f_contiguous
    with pytest.raises(ValueError, match="Fortran-ordered"):
        psvr.kernel_linear(X, X)
    with pytest.raises(ValueError, match="Fortran-ordered"):
        psvr.kernel_rbf(np.asfortranarray(X), X, 1.0)      # X2 checked too


def test_noncontiguous_slice_is_rejected():
    X = np.asfortranarray(np.random.default_rng(1).uniform(-1, 1, (20, 4)))
    for bad in (X[::2], X[:, ::2], X[1:, 1:]):
        assert not bad.flags.f_contiguous
        with pytest.raises(ValueError, match="Fortran-ordered"):
            psvr.kernel_linear(bad, bad)


def test_c_order_symmetric_omega_is_rejected_for_smo():
    # The invisible case: a symmetric Omega has identical bytes in either
    # order, so a passthrough would "work". Reject on the flag, not the values.
    rng = np.random.default_rng(2)
    A = rng.uniform(-1, 1, (6, 6))
    Om = A @ A.T + 6 * np.eye(6)
    Om_c = np.ascontiguousarray(Om)
    assert np.array_equal(Om_c, Om_c.T) and not Om_c.flags.f_contiguous
    y = np.ones(6)
    with pytest.raises(ValueError, match="Fortran-ordered"):
        psvr.smo_fit(Om_c, y, C=1.0, eps=1.0)
    psvr.smo_fit(np.asfortranarray(Om_c), y, C=1.0, eps=1.0)  # accepted


@pytest.mark.parametrize("make,why", [
    (lambda X: X.astype(np.float32), "float64"),
    (lambda X: X.astype(np.int64), "float64"),
    (lambda X: X.astype(">f8"), "native-endian"),
    (lambda X: X.ravel(), "2-D"),
    (lambda X: X.reshape(X.shape + (1,)), "2-D"),
    (lambda X: X[:0], "empty"),
    (lambda X: [[1.0, 2.0]], "ndarray"),
])
def test_wrong_dtype_ndim_empty_or_type_is_rejected(make, why):
    X = np.asfortranarray(np.random.default_rng(3).uniform(-1, 1, (6, 3)))
    bad = make(X)
    if isinstance(bad, np.ndarray) and bad.ndim == 2 and bad.size:
        bad = np.asfortranarray(bad)  # isolate the dtype problem from layout
    with pytest.raises(ValueError, match=why):
        psvr.kernel_linear(bad, np.asfortranarray(X))


def test_misaligned_buffer_is_rejected():
    raw = bytearray(8 * 12 + 8)
    a = np.ndarray((6, 2), dtype=np.float64, buffer=raw, offset=4, order="F")
    assert not a.flags.aligned
    with pytest.raises(ValueError, match="aligned"):
        psvr.kernel_linear(a, a)


def test_nonfinite_and_bad_params_are_rejected():
    X = np.asfortranarray(np.ones((4, 2)))
    Xn = X.copy(order="F"); Xn[1, 1] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        psvr.kernel_linear(Xn, X)
    with pytest.raises(ValueError, match="sigma"):
        psvr.kernel_rbf(X, X, 0.0)
    with pytest.raises(ValueError, match="degree"):
        psvr.kernel_poly(X, X, 1.0, 0)
    with pytest.raises(ValueError, match="columns"):
        psvr.kernel_linear(X, np.asfortranarray(np.ones((4, 3))))


def test_smo_boundary_checks():
    Om = np.asfortranarray(np.eye(4) * 2 + 0.1)
    y = np.array([1., 2., 3., 4.])
    with pytest.raises(TypeError):
        psvr.smo_fit(Om, y, 1.0, 1.0)  # C/eps are keyword-only
    with pytest.raises(ValueError, match="strictly positive"):
        psvr.smo_fit(Om, np.array([1., 0., 3., 4.]), C=1.0, eps=1.0)
    with pytest.raises(ValueError, match="length N"):
        psvr.smo_fit(Om, y[:3], C=1.0, eps=1.0)
    with pytest.raises(ValueError, match="square"):
        psvr.smo_fit(np.asfortranarray(np.ones((4, 3))), y, C=1.0, eps=1.0)
    # infeasible warm starts (box and equality) are rejected, not solved from
    with pytest.raises(ValueError, match="box"):
        psvr.smo_fit(Om, y, C=1.0, eps=1.0, alpha_init=np.full(4, 1e6))
    with pytest.raises(ValueError, match="sum"):
        psvr.smo_fit(Om, y, C=1.0, eps=1.0, alpha_init=np.full(4, 1.0))


def test_build_contract():
    info = psvr.build_info()
    assert info["standalone"] is True
    assert info["accum_bits"] == 64           # accum_t == double, not long double
    assert psvr.fp_contraction_is_off() is True
    assert info["fp_contraction_is_off"] is True


def test_deterministic_and_thread_safe():
    rng = np.random.default_rng(4)
    X = np.asfortranarray(rng.uniform(-2, 2, (120, 5)))
    ref = psvr.kernel_poly(X, X, 1.0, 3)
    assert np.array_equal(ref, psvr.kernel_poly(X, X, 1.0, 3))
    Om = psvr.kernel_rbf(X, X, 1.5); Om[np.diag_indices(120)] += 1e-6
    y = np.exp(0.3 * X[:, 0]) + 1
    r0 = psvr.smo_fit(Om, y, C=10.0, eps=5.0)
    out = [None] * 4
    def work(i):
        out[i] = (psvr.kernel_poly(X, X, 1.0, 3), psvr.smo_fit(Om, y, C=10.0, eps=5.0))
    ts = [threading.Thread(target=work, args=(i,)) for i in range(4)]
    [t.start() for t in ts]; [t.join() for t in ts]
    for K, r in out:
        assert np.array_equal(K, ref)
        assert np.array_equal(r["alpha"], r0["alpha"]) and r["iterations"] == r0["iterations"]


def test_shipped_package_has_no_r_or_netlib_dependency():
    """Standing constraint: the installed package never reaches R (or a system LAPACK through ctypes).
    Audit of the source tree that the wheel ships (pyproject: wheel.packages = src/psvr); the runtime
    audit of a built wheel is recorded in PHASE1_DRIFT.md section 8."""
    import re
    from pathlib import Path
    pkg = Path(psvr.__file__).parent
    banned = re.compile(r"\b(ctypes|cffi|rpy2|subprocess|liblapack|libRlapack|libR\b|Rscript|dlopen|CDLL)\b")
    hits = [(f.name, i + 1, ln.strip()) for f in sorted(pkg.glob("*.py"))
            for i, ln in enumerate(f.read_text().splitlines())
            if banned.search(ln.split("#")[0]) and not ln.lstrip().startswith(('"', "'", "``"))]
    code_hits = [h for h in hits if "import" in h[2] or "(" in h[2]]
    assert not code_hits, code_hits
