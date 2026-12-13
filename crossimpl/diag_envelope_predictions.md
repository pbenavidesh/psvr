# Predictions for `diag_envelope` (written BEFORE any runner dispatch; 2026-12-13)

Failing case: `mape-none-rbf-rho4900-s1`. Gate value on the runner at HEAD inputs: use **1.179** (§21.6, two runs).

## Anchor: measured locally in this session
Platform: Ubuntu, i7-13700H (AVX2+FMA, no AVX512), glibc 2.43, R 4.5.2 with **netlib** BLAS/LAPACK 3.12.1,
numpy 2.5.5 (bundled scipy-openblas 0.3.34), `OPENBLAS_NUM_THREADS=1`, psvr R 0.1.0 + Python 0.1.0.dev0 @ 6351fb8.

| local cell | use, failing case | max use, rbf rho 4900 (6 cases) | inputs.bin sha256 | r_out.bin sha256 |
|---|---|---|---|---|
| head inputs | 0.4210 | 0.4210 | 03983179.. | 7d74f766.. |
| pre-regen inputs | 0.5483 | 0.5840 (mape-even-s1) | 3a1b933e.. | 2e124e7b.. |

Also measured (Python-side coretype sweep, R is netlib so it cannot move locally): `OPENBLAS_CORETYPE` in
{Haswell, Zen, Nehalem} at both inputs leaves `iter_py` identical in 180/180 and `r_out.bin` identical; `use` changes
only at the 1e-10 level (Nehalem, pre-regen). Python's SMO matvec is the fixed-order netlib routine (`_rnum.matvec_ref`),
not BLAS, so Python's trajectory has no BLAS in it; Python's BLAS touches only kernel/prediction arithmetic.
Two more local facts that shape the prediction: (i) the inputs alone move `use` 0.42 -> 0.55 with R and Python BLAS
held fixed, so (a) is a real mover here, not a null; (ii) R and Python iteration counts differ already locally
(296572 vs 298836 for the failing case), so the two trajectories are decoupled and `use` is a draw from a chaotic quantity.

## Predictions (point value; confidence in the last column)
Runner = ubuntu-latest, R release, OpenBLAS pthread. The runner CPU is not chosen by the workflow; if it has AVX512,
`unset` resolves to a SkylakeX kernel and the `unset` cells need not match Haswell/Zen.

| cell (inputs x coretype) | predicted `use` | confidence |
|---|---|---|
| head x unset | 1.179 | high: deterministic, 2 runs (conditional on the same CPU family) |
| head x Haswell | 1.179 | medium: equals `unset` only if `unset` already resolves to the Haswell kernel |
| head x Zen | 1.179 | medium: same kernels as Haswell for dgemv, I expect bit-equal |
| head x Nehalem | not 1.179; point guess 0.6, P(use <= 1) ~ 0.7 | low: R's non-FMA dgemv is a different draw |
| pre-regen x unset | point guess 0.7, P(use <= 1) ~ 0.6 | low: new draw; local analogue 0.55 |
| pre-regen x Haswell | = pre-regen x unset | medium |
| pre-regen x Zen | = pre-regen x unset | medium |
| pre-regen x Nehalem | point guess 0.6, P(use <= 1) ~ 0.65 | low |

Structural predictions (higher confidence than the numbers):
1. `r_out.bin` SHA-256 **varies with coretype** at fixed inputs on the runner: Haswell = Zen (= unset on an AVX2
   runner), Nehalem different. R's OpenBLAS `dgemv` (FMA vs not) is inside the SMO loop (`core_smo_solve.cpp`).
2. Python's `iter_py` and SMO trajectory do **not** vary with coretype at fixed inputs (measured locally 0/180);
   `py_sha` may, through kernel/predict BLAS, without moving `use` beyond ~1e-10.
3. `inputs.bin` SHA-256 identical across all coretypes within an inputs arm (head 03983179.., pre-regen 3a1b933e..).
4. `use` varies with inputs at fixed coretype (already true locally: 0.42 vs 0.55).

## Expected attribution
**(b), the R side**, as the primary cause: the runner's R is the only component whose SMO arithmetic changes
between the local and the runner, and 1.179 vs 0.421 is not explained by Python (Python's solver path is BLAS-free
and coretype-invariant locally). **But (a) is not excluded and I expect an interaction**: because the quantity is chaotic,
the inputs move `use` by ~30% on their own locally, so on the runner `pre-regen` will give a *different* draw,
not necessarily < 1. The most likely outcome I would defend: `use` is a function of (inputs, R's dgemv kernel)
jointly, with no clean single cause; failing of the head cell is one draw of that function.
Falsifier: if all four pre-regen cells are > 1 (or all < 1 together with head x Nehalem < 1 as well), the story changes.

---

# Second round (2026-12-13, written BEFORE the run): isolate the BLAS locally

Question: laptop passes (use 0.4210, R netlib 3.12.1, R 4.5.2, i7-13700H) and the runner fails (use 1.1792, OpenBLAS 0.3.32,
R 4.6.2, EPYC, other gcc). Four things differ at once. Put OpenBLAS 0.3.32 under the laptop's R 4.5.2 and force the
core to Haswell (the runner's Haswell/Zen cell), head inputs, nothing else changed.

Setup facts found, not assumed: `libopenblas0-pthread` is NOT installed (apt candidate 0.3.32+ds-5 = the runner's version);
`/usr/lib/x86_64-linux-gnu/openblas-pthread/` does not exist. Installing it would register an alternative and switch the
system BLAS, so it was not installed. The same .deb was `apt-get download`ed (no root) and unpacked with `dpkg-deb -x` into
a scratch dir; R alone gets `LD_PRELOAD=<that>/libblas.so.3` through a PATH shim named `Rscript` (so Python and the shell
tools do not inherit it); `diag_envelope.py` itself is unchanged. Verified before predicting: R reports BLAS = that
library, `La_library()` = `libopenblasp-r0.3.32.so` (OpenBLAS carries its own LAPACK), core = Haswell.

Command: `OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 PATH=<shim>:$PATH python crossimpl/diag_envelope.py --work W --inputs current`

## Predictions (primary: the full outcome is one of two states)
| quantity | if the BLAS alone accounts for the jump | if not |
|---|---|---|
| `r_out.bin` SHA-256 | `4b339072935b334a83ffa6ab7b8bcdb1520e2c151db0c59b4cf8ae5b0f258f16` | any other |
| R iterations, mape-none-rbf-rho4900-s1 | 282475 | not 282475 |
| `use`, same case | 1.1792 (1.179195233937315) | not 1.1792 |

Stated probability that the hash matches: **0.65**. Reasoning: with one thread, the Haswell kernels are deterministic
code and gave bit-identical output on two different EPYC models (9V74 forced, 7763 resolving to Zen), so CPU model
appears not to matter once the kernel is fixed; psvr's own C++ has no FMA contraction at baseline x86-64 flags;
glibc is 2.43 on both. The residual 0.35: R 4.5.2 vs 4.6.2 internals (e.g. how R calls LAPACK/BLAS for `solve`,
`crossprod`), gcc version differences in the compiled psvr/Rcpp code, and OpenBLAS runtime parameters I may not know about.
The three quantities move together (hash, iterations, use); I expect no partial match (hash equal but iterations not).
Also expected (high confidence): `inputs.bin` = `03983179..` (head); Python `iter_py` = 298836 and every Python
solver output bit-identical to the local netlib run (Python is unaffected by R's BLAS); both sides converge on the case.

## Interpretation rule (fixed in advance, applied as written and no further)
- hash = `4b339072...`: laptop-to-runner jump is the BLAS, pinned byte for byte; R version, CPU and compiler are excluded.
- any other hash: the BLAS alone does not account for it; R version or compiler (or something else not listed) is
  implicated; the remaining open set is stated as a set, not narrowed to one.

## Round 2, addendum written after the primary result and BEFORE the two follow-up runs
Primary result (see PSVR_STATUS section 24 addendum / results below): hash `f6f4b41f...`, not the runner's. Two follow-ups:
1. **Repeat of the identical Haswell command** (determinism control). Predict: identical `r_out.bin` hash, 298836 iterations. P = 0.97.
   If it differs, the single draw above is not a measurement and nothing below it may be interpreted.
2. **Same local setup, `OPENBLAS_CORETYPE=Nehalem`** (not asked for; one extra datum on whether a non-FMA kernel travels
   from the EPYC runner to the laptop). Predict: hash = runner's Nehalem `abbba2f9...`, R iterations 266914. P = 0.5
   (Haswell failed to travel, so CPU/R-version/compiler are live; non-FMA SSE kernels are the more portable case, but
   the remaining differences act on both). Not predictable: use, beyond "= 4.3218 iff the hash matches".

---

## Round 2: ACTUAL vs predicted (2026-12-13; local i7-13700H, R 4.5.2, psvr built locally with gcc 15.2.0 `-O2`, OpenBLAS 0.3.32 `libopenblas0-pthread` from the apt .deb, unpacked to a scratch dir and LD_PRELOADed into R only; no system change, no `update-alternatives`; head inputs `03983179..`)

Control first: same R library, plain netlib, no preload: `r_out.bin` `7d74f766..`, R iterations 296572, use 0.42104174054954874: identical to the
earlier local run, so this library/harness is equivalent to the one that produced the earlier local numbers.

| quantity (failing case `mape-none-rbf-rho4900-s1`) | predicted (if BLAS alone) | ACTUAL, local OpenBLAS Haswell | runner Haswell (reference) | verdict |
|---|---|---|---|---|
| `r_out.bin` SHA-256 | `4b339072935b...` | **`f6f4b41fb8fb69fe51b4a46040664193cc0019c29dc8d69a01e2013bc24a3f6c`** | `4b339072935b...` | **MISS** (stated P = 0.65 of a match) |
| R iterations | 282475 | **298836** (= Python's 298836) | 282475 | **MISS** |
| `use` | 1.1792 | **4.19e-09** (0 violations in 180; max MAPE use 0.2926) | 1.1792 | **MISS** |
| hash / iterations / use move together | yes | yes (all three miss) | | hit |
| `inputs.bin` | `03983179..` | `03983179..` | | hit |
| Python `iter_py`, `alpha`, `alpha*`, `b`, `fitted`, `pred` vs the netlib control | identical | identical in 180/180 (and `iter_py` 298836) | | hit |
| both sides converged on the case | yes | yes (R 298836, Python 298836, both < max_iter 1,000,000) | | hit |

Follow-ups (predicted in the addendum above, before running):

| run | predicted | ACTUAL | verdict |
|---|---|---|---|
| repeat of the identical Haswell command | same hash, 298836 (P 0.97) | `f6f4b41f..`, 298836, use 4.1876524034915195e-09, bit-identical | hit: the primary result is deterministic |
| local OpenBLAS, `OPENBLAS_CORETYPE=Nehalem` | = runner Nehalem `abbba2f9..`, 266914 (P 0.5) | **`4d09da52aeab1d6e32614adc653735245a9006344fbc6e8362ef19eba3f84847`, 296572, use 0.4210417448835546** | **MISS**; note 296572 is the same count as netlib's, and `use` differs from netlib's (0.42104174054954874) at the 4e-9 level |

Interpretation, applied as the rule was fixed (no further): the hash is not `4b339072`, so **the OpenBLAS kernel alone does not account for the
laptop-to-runner jump**. Same OpenBLAS version (0.3.32), same kernel name (Haswell), same inputs, same one thread: laptop 298836 iterations,
runner 282475. Likewise Nehalem: laptop 296572, runner 266914. What differs between the two machines and remains OPEN (not narrowed):
R 4.5.2 vs 4.6.2; the compiler and flags psvr.so was built with (local: gcc 15.2.0 with Ubuntu R's CXXFLAGS; the runner's compiler and R CXXFLAGS are
NOT recorded by `diag_envelope.py`); the CPU (i7-13700H vs EPYC 9V74) acting through anything the coretype override does not fix; glibc patch level
(2.43-2ubuntu2.8 vs .7); anything else not on this list. None of these was varied here.

---

# Third round (2026-12-13, written BEFORE any fit): trajectory divergence (Task 2) and the exponent (Task 3)

Diagnosis and analysis only. No shipped file, gate, envelope or fixture is touched. Two new files only: `crossimpl/diag_trajectory_fit.py`
and its output `crossimpl/diag_trajectory_fit.md`.

## What I have already seen (so the predictions are not read as blind)
* §24 five single draws for the failing case (|d iter| vs `use`), and Task 1's result: in the local OpenBLAS-Haswell cell the focus case
  has iter_R = iter_py = 298836 yet R's bits differ from Python's (max 7.2e6 ULP, ~1e-11 of scale); the zero/free/at-bound pattern of alpha
  and alpha* is identical (the path is the same, the arithmetic is not).
* The marginal of `spread_pred` for converged MAPE cases with d iter = 0: median 2.4e-12, max 4.8e-2, and the max is **polynomial rho 1.5**
  (two cases, identical in every cell at 22 and 25 iterations): a direct counterexample to "spread is a function of trajectory distance
  alone" for the polynomial kernel. 138 of 752 rows have `spread_pred` exactly 0.
* NOT seen: any cross-tab or fit of `spread_pred` against |d iter| for d > 0, and nothing of Task 3 beyond the printed `task2_rho_sweep.md`
  tables (so my Task-3 numbers below are anchored on those printed maxima, not blind).

## Design, fixed now
**Unit of analysis.** 16 JSONs collapse to 9 distinct (inputs sha, r_out sha) environments; duplicates (runner Haswell/Zen/unset-on-EPYC,
local netlib unset/Nehalem/control, the Haswell repeat, pre-regen local unset/Nehalem, runner pre-regen Haswell/Zen) carry no information and are
dropped. Rows = case x environment.
**Sample A (primary): RBF, converged on both sides** (29 cases/env; 28 or 29 in some). This is the envelope's own domain: the gate declares an
envelope for RBF only (linear/polynomial converged cases are G1-only), and the calibration was RBF only. **Sample B: all 47 converged MAPE** (the brief's
sample), with kernel dummies, reported second. The brief's "the envelope governs roughly half the MAPE suite" is checked in Task 4(a) against the
tier labels: 29/90, not 47/90.
**Zeros.** `spread_pred == 0` rows are dropped from the log fit and counted per sample; sensitivity: floor at 1e-16. Dropping them removes the cleanest
d = 0 evidence, so it biases c *down*; I state that rather than hide it.
**Dependence.** The same case recurs in every environment and Python's side is fixed, so rows are NOT independent. Inference by **cluster bootstrap over
cases** (B = 5000; 29 clusters is too few for a sandwich t-interval to be trusted). Naive OLS CIs are not reported as inference.
**Models.** (M1) log(spread) ~ a + b log(rho) + c log(1+|d|), the brief's form. (M2) the same on d > 0 rows only (dose-response inside the diverged mode).
(M3) M1 + 1[d>0] (the step). (M4) M1 with signed d (R stopped early vs late), because for the failing case R < Python in all four non-zero points so |d| and
"R stopped early" are confounded there. Variance share: LMG (average over the two orderings) of R^2 for the two terms in M1.
**Verdict rule fixed in advance.** "`use` is a function of trajectory divergence with rho only an amplifier" is SUPPORTED as a dose-response only if
in M2 the cluster-bootstrap CI of c excludes 0 and is positive AND the log(1+|d|) LMG share exceeds log(rho)'s. If M1's c is large but M2's c includes 0,
the data support a TWO-MODE (switch) statement, not a function of the size of d. Reported either way.

## Predictions, Task 2 (sample A, zeros dropped)
| quantity | prediction | reasoning |
|---|---|---|
| M1 c | **3** (plausible 1.5-5) | Spread is bimodal: ~1e-11 when the trajectory coincides, ~1e-2 when it does not; a gap of ~20 nats. log(1+d) is 0 on the first mode and ~6-9 on most of the second, so c ~ 20/7. It measures the gap, not a slope. |
| M1 b | **0.4** (plausible 0.1-0.8) | Conditional on c; d > 0 is likelier at large rho (longer runs), so part of rho's marginal effect is absorbed by c. Below the 0.5 of §17.2. |
| LMG share | log(1+d) ~ **70 %**, log(rho) ~ **15 %** of explained variance; R^2 of M1 ~ **0.75** | the step dominates. |
| M2 c (d > 0 only) | **0.2**, CI **includes 0** (P ~ 0.65) | inside the diverged mode the spread is a distance between two tol-stopped points, set by tol and rho, not by how many iterations apart they stopped. |
| M2 b | **0.5** | same as the sweep's dist_opt exponent. |
| verdict | **two-mode (switch), not dose-response** (P ~ 0.6) | |
| sample B | c lower than A (~2) and kernel dummies large, because polynomial rho 1.5 has d = 0 with spread ~ 1e-2. | |
| M4 (signed) | cannot be separated for the failing case; in the pool, sign coefficient CI includes 0 (P ~ 0.6) | |
**Falsifiers.** M2 c > 0.5 with a CI excluding 0 would say the brief's hypothesis (monotone dose-response) is right and mine is wrong. M1 b > 0.8 or
log(rho) share > log(1+d) share would say rho is not merely an amplifier.

## Predictions, Task 3 (calibration data = `python/results/task2_rho_sweep.json`, rho >= 3 subset)
Identification done before predicting (this is not a fit): the 324 cells are rho in {3,...,3e4} x 12 seeds x tol in {1e-2,1e-3,1e-4}; max
spread_fit/(tol sqrt(rho)) over them = **10.174** (at rho 300, tol 1e-4, seed 4), i.e. the "10.2". Not regenerated.
Regress log(spread_fit/tol) on log(rho), cluster by (rho, seed) (same problem at three tols), **unconditional** and **trajectory-changed pairs only**
(`it_changed`), plus the slope of the per-rho maximum (the envelope bounds a maximum).
| quantity | prediction |
|---|---|
| slope, changed-only | **0.6** (0.5-0.7); P(0.5 inside the 95 % CI) ~ **0.45** |
| slope, unconditional | **0.9** or more, driven by the fraction of changed pairs rising with rho (a mixture effect, not an exponent) |
| slope of per-rho max (ratio form) | ratio max/(tol sqrt rho) rises from ~2 at rho 10 to ~7-10 at rho >= 300 and is flat after; so over [3, 3e4] the max-slope is > 0.5 but the shape is a plateau, not a power law |
| consequence | if so, "wrong exponent" is only *partly* right: the sqrt form under-covers at low rho in ratio terms (ratio ~2) and over-covers nowhere; the failure at rho 4900 is NOT extrapolation (4900 lies inside [3, 3e4]). The data are from perturbed-Omega pairs of ONE solver, not R-vs-Python pairs: a different distribution from the one the gate judges. |
**Falsifier.** changed-only slope CI entirely above 0.5 -> exponent wrong inside the calibration itself; CI containing 0.5 -> the calibration data
cannot reject sqrt, and the failure comes from the sample (one machine, one solver) not the exponent.

# Round 4 (2026-12-13, fourth session): the case-level outlier, and the shipped cap measured. Written BEFORE the covariate computation and BEFORE any run at 1e5

Established before predicting (read, not measured by the new runs):
* **2(a), from source.** `max_iter` appears in `core_smo_solve.cpp` only as the loop bound (`while (iter < opts.max_iter)`), the size of
  `joint_log` (`assign(max_iter, 0)`, telemetry) and the `reserve` of the trace vectors. `n_check` = min(N, 1000) = 80, the freeze
  thresholds are `n_freeze * y_bar / y_k` (floor 5 / 1), the unshrink-rebuild fires on `Delta <= tol_pair`. Nothing reads `max_iter`. Both
  wrappers (R `.smo_solve` -> `psvr_smo_fit_rcpp`; Python `_core.smo_fit`) call the same `psvr::smo_fit` once, with no retry on
  non-convergence; the Omega ridge (`+1e-6`) is cap-independent. So a 1e5 run is the first 1e5 iterations of the 1e6 run.
* **`use` is not always the training-side term.** `use = max(spread_fit, spread_pred)/env`; `spread_pred` is over the 40 TEST points and is divided by
  `ynew`. For the focus case on runner-Haswell spread_fit = 0.185, spread_pred = 0.842 (spread_pred sets `use`). Over the 95 diverged
  MAPE-RBF rows in `diag_results/`, spread_pred sets `use` in 70. So the argmax k is a test index, "is it a support vector" has no
  meaning for it (a test point has no dual variable), and the brief's question is reframed: SV / bound status is reported for the TRAINING
  sample that attains the spread_fit argmax, and the test-side question is asked of the geometry (ynew, clipping, distance to training X).
* **`min(y)` cannot separate cases.** `cases.py` normalises `u` to [0,1] on the training z, so the training min y is exactly 1/sqrt(rho) in every
  case (1/70 at rho 4900) and the training max is sqrt(rho). It is reported but is not where I put the prediction. `ynew` is `clip`ped to [0,1] in
  u, so test points extrapolated below the training z-range sit exactly at the floor; the test-side lower tail varies by case.

## Task 1 predictions (descriptive; no model, no p-values)
| quantity | prediction | P |
|---|---|---|
| the argmax of spread_pred is `argmin(ynew)` (or tied at the clipped floor) in the diverged rho 4900 rows | holds for >= 80 % of rows | 0.6 |
| for the focus case the argmax test index is the SAME in every diverged local cell I can recompute | yes | 0.8 |
| the covariate that separates the focus case from the other five rho 4900 RBF cases: `ynew` at its argmax (lower tail of the test targets), i.e. its test sample at the argmax is smaller / more isolated | yes | 0.5 |
| the ~7x splits as: denominator (ynew at argmax) >= half of the log-ratio, the rest the absolute |df| | denominator share >= 50 % | 0.45 |
| Omega conditioning (min eigenvalue / kappa) and near-duplicate rows separate it | they do NOT (outlier inside the central 80 % of the 29) | 0.85 |
| iteration count: the focus case is at the top of the distribution | yes, but this is confounded with the outcome | 0.7 |
| no single covariate separates it cleanly (I report "not separated" and stop) | | 0.3 |
Limits stated in advance: the runner cells never uploaded `r_out.bin`, so "same k in every environment cell" is checkable only in LOCAL cells (netlib control, local OpenBLAS Nehalem, plus any further local coretypes I generate, d != 0 only); the d = 0 cell is excluded (its argmax is arithmetic noise, 3e-9). Telemetry: `k2_fallbacks`/`joint_updates` are exposed by both sides; the WSS3->WSS1 fallback and the unshrink-rebuild count are NOT exposed and will not be proxied.

## Task 2(b) predictions (exact, from `diag_results/local-netlib-control-head.json` and `runner-head-Haswell.json`, computed before the run)
If the schedule is cap-independent (2(a)), then at `max_iter` = 1e5, in BOTH cells:
| quantity | netlib control | runner Haswell |
|---|---|---|
| MAPE cases converged on both sides at 1e6 | 47 | 47 |
| of those, max(iter_R, iter_py) >= 1e5 (move to the "NOT CONVERGED" tier) | **10, all RBF** (same 10 ids in both: rho1.5-even-s0, rho10-none-s1, rho10-odd-s0/s1, rho100-odd-s0/s1, rho1000-odd-s0, rho4900-even-s1, rho4900-none-s1, rho4900-odd-s0) | **10** (same ids) |
| min(iter) < 1e5 <= max(iter) (convergence-flag disagreement) | 0 | 0 |
| capped on both sides | 43 + 10 = 53 | 53 |
| the focus case | NOT CONVERGED tier, `use` = NaN, 0 violations | same |
| survivors (converged, max iter < 1e5) | 37 (19 RBF with an envelope) | 37 (19 RBF) |
| max `use` among survivors | **0.29258** (mape-even-rbf-rho1000-s0) | **0.32520** (mape-even-rbf-rho1000-s0) |
| the 37 survivors' `r_sha` and `py_sha` vs the 1e6 run of the same cell | bit-identical (P 0.97) | bit-identical (P 0.95: the 1e6 control must run in the SAME job, the runner CPU can differ between jobs) |
| every capped case stops at exactly 1e5 on both sides | yes | yes |
| violations | 0 | 0 |
Not a prediction of this run, only arithmetic on committed data: the 38 diverged-below-1e5 rows of section 24.8.4 have max use 0.754 over the nine environments (one cell: the two maxima above).
Local OpenBLAS-Haswell/Nehalem are NOT substitutes for the runner (24.6): the runner cell is a separate run, dispatched from this branch.
