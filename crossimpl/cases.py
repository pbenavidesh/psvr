"""Case grid and input generation for the R-vs-Python end-to-end suite. Inputs are written as raw binary64 so R
and Python fit the SAME bits."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

N, P, NTEST = 80, 3, 40
SIGMA, DEG, COEF0 = 1.5, 2, 1.0
C, EPS, TOL, GAMMA, MAX_ITER = 10.0, 5.0, 1e-3, 10.0, 1_000_000
MODELS = [("mape", None), ("mape", 1), ("mape", -1), ("rmspe", None), ("rmspe", 1), ("rmspe", -1)]
KERNELS = ["rbf", "linear", "polynomial"]
RHOS = [1.5, 10.0, 100.0, 1e3, 4.9e3]      # 4.9e3 = the ratio of the fixtures where the 5.5 % appeared
SEEDS = [0, 1]


def case_id(model, a, kernel, rho, seed):
    sym = {None: "none", 1: "even", -1: "odd"}[a]
    return f"{model}-{sym}-{kernel}-rho{rho:g}-s{seed}"


def make_case(model, a, kernel, rho, seed):
    g = np.random.default_rng([seed, int(rho * 10), 7])
    X = g.standard_normal((N, P)); Xn = g.standard_normal((NTEST, P))
    w = np.array([1.0, -0.7, 0.4])
    z = X @ w + 0.3 * g.standard_normal(N)
    lo, hi = z.min(), z.max()
    u = (z - lo) / (hi - lo)
    zn = Xn @ w + 0.3 * g.standard_normal(NTEST)
    un = np.clip((zn - lo) / (hi - lo), 0.0, 1.0)
    return dict(id=case_id(model, a, kernel, rho, seed), model=model, a=a, kernel=kernel, rho=rho, seed=seed,
                X=X, y=rho ** (u - 0.5), Xnew=Xn, ynew=rho ** (un - 0.5))


def all_cases():
    return [make_case(m, a, k, r, s) for (m, a) in MODELS for k in KERNELS for r in RHOS for s in SEEDS]


def hyper():
    return dict(N=N, p=P, ntest=NTEST, sigma=SIGMA, degree=DEG, coef0=COEF0, C=C, eps=EPS, tol=TOL, gamma=GAMMA,
                max_iter=MAX_ITER)


def write_inputs(cases, d: Path):
    d.mkdir(parents=True, exist_ok=True)
    meta, buf, off = [], bytearray(), 0
    for c in cases:
        ent = {k: c[k] for k in ("id", "model", "a", "kernel", "rho", "seed")}
        for k in ("X", "y", "Xnew", "ynew"):
            b = np.asfortranarray(c[k], dtype="<f8").tobytes(order="F")
            ent[k] = dict(offset=off, shape=list(np.shape(c[k])))
            buf += b; off += len(b)
        meta.append(ent)
    (d / "inputs.bin").write_bytes(bytes(buf))
    (d / "inputs.json").write_text(json.dumps(dict(hyper=hyper(), cases=meta, bin_bytes=off)))
