"""Isolate the BINDING: pybind smo_fit vs a standalone C++ driver.

The driver (tools/smo_driver.cpp) is built from the same CMakeLists.txt as the
extension -- same core objects, same -ffp-contract=off, same optimisation
flags -- and is fed the same bytes. Same core + same flags + same input means
the outputs must be IDENTICAL, so this asserts bit equality (an identity, not
a tolerance). A failure here is introduced by the binding and is the Phase-1
finding that overrides everything else.
"""
import shutil
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest

import psvr
from test_fixture_solver import CASES, run_case

PYDIR = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def driver(tmp_path_factory):
    if shutil.which("cmake") is None:
        pytest.skip("cmake not available")
    bd = tmp_path_factory.mktemp("driver_build")
    try:
        subprocess.run(["cmake", "-S", str(PYDIR), "-B", str(bd),
                        "-DCMAKE_BUILD_TYPE=Release", "-DPSVR_BUILD_DRIVER=ON",
                        "-DPSVR_BUILD_MODULE=OFF"],
                       check=True, capture_output=True, text=True)
        subprocess.run(["cmake", "--build", str(bd), "-j4", "--verbose"],
                       check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as e:  # pragma: no cover
        pytest.fail(f"driver build failed:\n{e.stdout}\n{e.stderr}")
    exe = bd / "psvr_smo_driver"
    assert exe.exists()
    return exe


def run_driver(exe, tmp, Om, y, kw):
    N = y.size
    ai, si = kw.get("alpha_init"), kw.get("alpha_star_init")
    has_init = ai is not None or si is not None
    f_in, f_out = tmp / "in.bin", tmp / "out.bin"
    with open(f_in, "wb") as f:
        f.write(struct.pack("<q3d3q q d q q", N, kw["C"], kw["eps"], kw["tol"],
                            kw["max_iter"], kw["n_check"], kw["n_freeze"],
                            int(kw["block_k4_enabled"]), kw["alpha_couple"],
                            int(kw.get("trace", False)), int(has_init)))
        f.write(np.asfortranarray(Om).tobytes(order="F"))
        f.write(np.ascontiguousarray(y).tobytes())
        if has_init:
            z = np.zeros(N)
            f.write((z if ai is None else ai).tobytes())
            f.write((z if si is None else si).tobytes())
    subprocess.run([str(exe), str(f_in), str(f_out)], check=True)
    raw = f_out.read_bytes()
    conv, it, ju, kf = struct.unpack_from("<4q", raw, 0)
    (b,) = struct.unpack_from("<d", raw, 32)
    a = np.frombuffer(raw, "<f8", N, 40)
    s = np.frombuffer(raw, "<f8", N, 40 + 8 * N)
    return dict(converged=bool(conv), iterations=it, joint_updates=ju,
                k2_fallbacks=kf, b=b, alpha=a, alpha_star=s)


def assert_identical(py, cpp):
    assert np.array_equal(py["alpha"].view(np.int64), cpp["alpha"].view(np.int64))
    assert np.array_equal(py["alpha_star"].view(np.int64), cpp["alpha_star"].view(np.int64))
    assert np.float64(py["b"]).view(np.int64) == np.float64(cpp["b"]).view(np.int64)
    for k in ("converged", "iterations", "joint_updates", "k2_fallbacks"):
        assert py[k] == cpp[k], k


@pytest.mark.parametrize("cn", CASES)
def test_fixture_cases_binding_equals_driver(fx, driver, tmp_path, report, cn):
    Om, y, kw, r = run_case(fx, cn)
    d = run_driver(driver, tmp_path, Om, y, kw)
    assert_identical(r, d)
    report("binding vs standalone driver (bitwise)", case=cn,
           iterations=r["iterations"], identical=True)


@pytest.mark.parametrize("kernel,N,p,seed", [
    ("rbf", 60, 3, 0), ("poly3", 80, 6, 1), ("poly4", 80, 6, 2), ("linear", 50, 4, 3)])
def test_random_hard_problems_binding_equals_driver(driver, tmp_path, report,
                                                    kernel, N, p, seed):
    # Poly/linear fits often stop at max_iter (documented SMO limitation);
    # the iterate at the cap must be identical too.
    rng = np.random.default_rng(seed)
    X = np.asfortranarray(rng.uniform(-2, 2, (N, p)))
    Om = {"rbf": lambda: psvr.kernel_rbf(X, X, 1.5),
          "linear": lambda: psvr.kernel_linear(X, X),
          "poly3": lambda: psvr.kernel_poly(X, X, 1.0, 3),
          "poly4": lambda: psvr.kernel_poly(X, X, 1.0, 4)}[kernel]()
    Om = np.asfortranarray(Om); Om[np.diag_indices(N)] += 1e-6
    y = np.exp(0.4 * X[:, 0]) + 1 + 0.05 * rng.standard_normal(N)
    kw = dict(C=10.0, eps=5.0, tol=1e-3, max_iter=3000, n_check=-1, n_freeze=5,
              block_k4_enabled=True, alpha_couple=0.5)
    r = psvr.smo_fit(Om, y, **kw)
    d = run_driver(driver, tmp_path, Om, y, kw)
    assert_identical(r, d)
    report("binding vs standalone driver (bitwise)", case=f"hard_{kernel}",
           iterations=r["iterations"], identical=True, converged=r["converged"])


def test_negative_controls_can_fire(fx, driver, tmp_path):
    # A checker that cannot fail proves nothing. (1) assert_identical rejects a
    # one-ulp change; (2) the driver protocol is really wired to its input.
    Om, y, kw, r = run_case(fx, "m1_rbf")
    d = run_driver(driver, tmp_path, Om, y, kw)
    assert_identical(r, d)
    bad = dict(d, alpha=d["alpha"].copy())
    bad["alpha"][0] = np.nextafter(bad["alpha"][0], np.inf)
    with pytest.raises(AssertionError):
        assert_identical(r, bad)
    d2 = run_driver(driver, tmp_path, Om, y, dict(kw, eps=kw["eps"] * 4))
    with pytest.raises(AssertionError):
        assert_identical(r, d2)
