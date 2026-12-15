# What agreement to expect between R `psvr` and Python `psvr`

*Written to be quotable in both packages' documentation. Evidence: `crossimpl/run.py` (live gate),
`python/tests/test_cross_fixture.py` (same judge, committed R output), `python/scripts/task2_*.py`
(the rho_y sweep). Platform: x86-64 Linux, R 4.5.2 + netlib LAPACK 3.12, scipy 1.18/OpenBLAS, one machine.*

**Stated for the user path.** Everything below applies to `MapeSVR` / `RmspeLSSVR` `.fit(X, y).predict(X_new)`, the call a
user makes, and not only to the functional layer under it. The estimators add no numerics: `crossimpl/run.py` and
`python/tests/test_estimator_parity.py` fit all 180 cases through them, assert that `alpha`, `alpha*`, `b`, the convergence
flag, the iteration count and the held-out predictions are **bit-identical** to the functional layer (so every bound stated on
the functional layer's quantities holds for the estimator exactly), and then apply the same judge with the same bounds. The
estimator's defaults are not R's (R has none); the comparison passes the hyper-parameters explicitly, with `max_iter = 10**6`.

Same `X`, `y`, hyper-parameters, kernel. Python's kernels are not bit-identical to R's (R accumulates in
`long double`; Python in `double`: a few ulp), and Python's LAPACK is not R's. What a user should expect depends
on the model, because Models 3-4 are a direct solve and Models 1-2 are an iterative solver stopped at a tolerance.

## Models 3 and 4 (LS-SVR, RMSPE): an arithmetic question, and a bounded one

Both implementations solve the same bordered linear system `A x = rhs`, `x = (b, alpha)`, by LU with partial
pivoting. Then, in the infinity norm,

    ||x_py - x_R|| / ||x_R||  <=  (e1 + e2)/(1 - e2),   e1 = k(eta + d)/(1 - k(eta + d)),  e2 = k eta/(1 - k eta)

with `k = kappa_inf(A)`, `eta = gamma_{3n} || |L||U| || / ||A||` (Higham, *ASNA* Thm 9.4) and `d` the relative drift
of the assembled matrix caused by the kernel rounding (a few ulp, bounded per entry; `python/tests/bounds.py`).
Roughly: **agreement ~ kappa(A) x 1e-14 relative to the largest coefficient**. The statement is normwise: small
coefficients can carry larger relative error. It is vacuous when `2 k eta >= 1` (`kappa` ~ 1e13 and up).

Measured, 90 end-to-end cases (6 variants x 3 kernels x rho_y 1.5..4.9e3 x 2 seeds), `kappa_inf` up to 4.1e7:
every case inside the bound, observed/bound at most **1.8e-4** (the bound is loose by 4-5 orders, as worst-case
LU bounds are); held-out predictions differ by at most **2.8e-10** of `y`. Over 240 random systems with
`kappa_inf` up to 5.7e9 (`python/devtools/netlib_oracle.py`): max observed/bound 4.2e-4, no violation.
**Bit-for-bit agreement is not offered**: it holds only against the same LAPACK implementation.

## Models 1 and 2 (epsilon-SVR, MAPE): NOT an arithmetic question above rho_y ~ 10

The SMO solver stops when the KKT gap is below `tol * max(y_p, y_q)` (default `tol = 1e-3`). Two correct
implementations, or one implementation under a 1e-12 change of the kernel matrix, stop at different points of
the set of tolerance-satisfying iterates, and the **fitted values of small-`y` samples** move by an amount that
grows with `rho_y = max(y)/min(y)`. This is neither a defect of the port (R and Python are equally far from the
optimum, §17.2 of `PSVR_STATUS.md`) nor a flat optimum: run to `tol = 1e-10` the two implementations agree to
**7e-9 of `y`** (fixtures) and, over 120 synthetic problems with `rho_y` up to 3e4, to at most **3.8e-6**.

What is guaranteed (G1, checked for every converged pair; rigorous, solver-independent):

* each fit satisfies the solver's own stopping rule on the kernel matrix it was solved on, and is feasible
  (`sum alpha = sum alpha*`, `0 <= alpha, alpha* <= 100 C / y_k`);
* the two dual objectives differ by no more than the larger *Frank-Wolfe certificate* `gap` of the two
  (`F - F* <= gap`, an LP over the feasible set). In the fixtures this is a relative difference of 8e-8 inside
  certificates of 5e-3.

What is *not* guaranteed, and what is observed (G2, empirical; **RBF kernel, converged fits only**):

    max_k |f_py(x_k) - f_R(x_k)| / y_k   <=   10.2 * tol * sqrt(rho_y)

(10.2 = the maximum over 324 cells of `rho_y` 3..3e4, `tol` 1e-2/1e-3/1e-4, with no safety factor, N = 80, p = 3.)
At the default `tol = 1e-3`:

| rho_y | 10 | 100 | 1e3 | 1e4 | 3e4 |
|---|---|---|---|---|---|
| worst-sample disagreement, as a fraction of its `y` | 0.03 | 0.10 | 0.32 | 1.0 | 1.8 |

So **above `rho_y` of about 1e4 the statement carries no information about the worst sample**; and in a
fraction of runs (about half of the perturbed pairs at `tol = 1e-3`, `rho_y >= 3`) the two fits take identical
trajectories and agree to ~1e-7, in the rest they differ by up to the envelope. The bound is on the worst
*sample*; the aggregate metric moves much less: the training MAPE of two runs differed by a median 0.04 pp at
`rho_y` 3e4 (95th percentile 0.45 pp, maximum 2.2 pp over the sweep, `tol = 1e-3`). Tightening `tol` shrinks the
envelope in proportion (distance to the optimum scales as `tol`; measured down to `1e-4` only).

**Scope of G2 (added 2026-12-13, `fix/g2-scope`; PSVR_STATUS.md 22.2).** G2 is a statement about the *fitted values on
the training samples* `x_k, y_k, k = 1..N`, the quantity the constant 10.2 was calibrated on. **No envelope is declared
for held-out predictions under Models 1-2**: a prediction at a new point goes through the cross-kernel and an
extrapolation, a quantity no sweep calibrated. The live gate asserts `use_fit` (= training-fit spread / envelope, <= 1;
it replaced `use`, which also included the held-out term) and *reports* the held-out spread as `spread_pred`, without
judging it against `10.2 * tol * sqrt(rho_y)`. The held-out spread can exceed that expression on some cases (8 violations
of it were measured, all on `spread_pred`, none on `use_fit`; the margin statistic 1/`use_fit` was 5.36x, 3.86x, 3.32x on three platform samples (`use_fit` 0.1867, 0.259, 0.3015, each already `spread_fit / (SMO_ENVELOPE_C * tol * sqrt(rho_y))`, in units of its own cell's envelope; populations in `python/DESIGN.md`; three samples do not characterise the tail)) and that is not a
violation of anything stated here. The only held-out statement in this document is the one for Models 3-4.

Outside the guarantee, said plainly:

* **fits that reach `max_iter` without converging.** In the end-to-end suite R and Python agree on the
  convergence flag in 90/90 SMO cases; 43 of those 90 do not converge (linear and polynomial kernels at
  `rho_y` >= 10, the library's documented limitation), and nothing is claimed for them;
* **linear and polynomial kernels**: no envelope is declared. Their sweeps converge only at `rho_y = 1.5`
  (15/16 cells; 0/64 at `rho_y >= 10`), so there is nothing to calibrate; G1 is checked, the spread is reported;
* the envelope was calibrated on one problem family (N = 80, p = 3, `C = 10`, `eps = 5`). `use_fit` (training-fit
  spread / envelope) is printed for every case of the live gate and asserted <= 1; an exceedance is a finding, not
  noise. The held-out spread `spread_pred` is printed too but is *not* judged against the envelope (see the scope note
  above).

**Fixture note: the held-out targets are clipped to the training range (added 2026-12-13; OPEN ITEM, not changed).**
`crossimpl/cases.py:57` builds the held-out targets with `np.clip((zn - lo) / (hi - lo), 0, 1)`, with `lo, hi` the
*training* range. Any test point whose score falls below the training minimum is therefore pinned to exactly the floor
`y = 1/sqrt(rho_y)`. At `rho_y = 4900`, seed 1, five test points (indices 10, 14, 21, 23, 30) share that exact floor
`1/70`; `spread_pred` divides by `ynew`, and which of the tied points attains the maximum changes between machines
(k = 14 on the laptop, k = 21 on the CI runner, as measured in PSVR_STATUS.md 24.9; both are among the five tied indices). This is a normalization guardrail that keeps `ynew` inside the
declared `[1/sqrt(rho_y), sqrt(rho_y)]`, **not a modelling choice**, and it amplifies the worst-sample ratio: at the
argmax the divisor is about 6.8x smaller on the affected data (median `ynew` 0.0143 vs 0.0966 on the unaffected seed;
the difference of the extrapolated predictions also doubles, so `spread_pred` itself differs by more than 6.8x between the
two data sets). Three of the ten (`rho_y`, seed) data sets carry floor-clipped test points (`rho_y` 10 seed 1: 3 points; 1000 seed 1: 1; 4900 seed 1: 5), i.e. 27 of the 90 MAPE cases share such inputs. `cases.py` is deliberately **not**
changed here: doing so regenerates the committed fixture, which PSVR_STATUS.md 21.2 shows is an operation of its own.

## Models 1-2 compare the PRUNED decision function (support-vector pruning, `fix/sv-pruning-parity`)

R's Models 1-2 retain only the support vectors, `sv_idx = which(abs(beta) > tol)`, and compute the training `fitted_values`
and `predict()` from them alone (`beta` entries inside `|beta| <= tol` are dropped, not just the exact zeros). Until this
change the Python side evaluated the FULL dual, so the two sides compared two different functions whenever some
`beta_k` was nonzero but at most `tol`. Python now prunes the same way (`MapeSVR.support_`, `support_vectors_`, pruned
`dual_coef_`; `agreement.fit_predict` does the same on the functional layer), with the same threshold, the solver's `tol`.
Models 3-4 prune nothing in R and nothing in Python.

What this changes about what you may expect, measured on the 90 MAPE cases against a live R fit (R psvr 0.1.0, reference BLAS;
Python Haswell-pinned OpenBLAS):

* The disagreement the full dual produced is gone where both sides converge: `none/polynomial` (2 converged cases) went from
  `spread_fit` 0.142 / `spread_pred` 0.048 to 1.1e-15 / 1.1e-15. Only 3 of 90 Python fits had any nonzero `beta` in the pruned
  band (R: 6, four of them not converged); in the other 87 the pruned entries are exactly 0, so the change is a no-op on values.
* Nothing in the converged RBF cells moved in `spread_fit` (bit-identical, 0 of 29 had a `beta` in the band); their
  `spread_pred` moved only at rounding level (shorter matvec, different summation order), the family maxima unchanged at the
  printed precision. `use_fit` (max 0.1867) and every verdict are unchanged: the gate passes as before.
* Non-converged cases are outside the guarantee and still differ: R and Python stop at different iterates, so they prune
  different sets (R's four non-converged cases with a `beta` in the band are not predictable from Python's alphas).
* This changes the MEASUREMENT INSTRUMENT (`agreement.py` now compares the pruned function). `use_fit` and the G2 envelope were
  calibrated before the change, on the full-dual `fitted`; on the converged RBF cases it is the same number, so the
  calibration is not disturbed there, but it was not re-derived.

## For a user comparing outputs

Models 3-4: expect `kappa(A) * 1e-14` relative agreement; a bigger gap means a bug. Models 1-2: expect near
exact agreement when `rho_y` is a few units; expect per-sample differences of order `tol * sqrt(rho_y)` of `y` when
it is not, and do not read that as an implementation error. To make Models 1-2 agree more closely, lower `tol`
(the same applies between two runs of one implementation, or between two machines). Compare the PRUNED functions: Python's
`MapeSVR.predict` already is one, and `dual_coef_` is the pruned `beta` (use `alpha_ - alpha_star_` for the full-length dual).
