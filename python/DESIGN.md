# Phase 2 constraints imposed by Phase 1

Not a design. These are the facts about the Phase-1 binding that the Phase-2
estimator had to be built around, so that no blocker is discovered late. (The estimator now exists: see
"Estimator API"; `psvr_cv` does not.) Target
for Python 0.1.0 is full parity with the R model surface, including
`psvr_cv()`'s cross-fold warm start.

## What the binding's signatures assume

- **Stateless, pure functions.** `kernel_*(X1, X2, ...)` and
  `smo_fit(Omega, y, *, C, eps, ...)` hold no state between calls; everything a
  fit needs goes in, everything it produces (`alpha`, `alpha_star`, `b`,
  telemetry) comes back in a dict. Nothing is cached on the module.
- **Strict layout.** Every matrix must be native-endian float64, aligned and
  F-contiguous; anything else raises `ValueError`. There is no silent
  conversion. Phase 2 must call `np.asfortranarray` itself, once, at the
  estimator boundary (and say so in `fit`'s docs).
- **Validation at the boundary, not preprocessing.** The binding checks
  finiteness, `y > 0`, shapes, parameter ranges and warm-start feasibility
  (box and `sum(alpha) == sum(alpha_star)`, the latter to a relative
  `1e-9 * (1 + sum(alpha + alpha_star))`); it does not repair anything. **The
  core itself checks none of this** (see `core_smo_types.h`), so the binding is
  deliberately stricter than the R path: a Phase-2 projection must land inside
  that tolerance. (Checked since: all 30 R-projected starts, including the ones `psvr_cv()` produces,
  pass it; see "Decision for Pablo" for how its relative tolerance differs from R's absolute one.)
- **Outputs are fresh arrays.** `alpha`/`alpha_star` are length-N float64 in
  *training-row order*; kernel outputs are F-ordered.
- **GIL is released** around the kernels and `smo_fit`. Inputs are not
  snapshotted: mutating an argument from another thread mid-call is a race.

## Where Omega is prepared: the functional layer (Part B, done)

`smo_fit` still takes an Omega that is already final. The preparation Phase 1 deliberately left to
Phase 2 is now ported as plain functions (underscore modules, not exported; the estimators in `_estimators.py` compose them):

| step | R source | Python | status vs R |
|---|---|---|---|
| kernel / symmetrised kernel | `kernel.R` | `_kernels.kernel_matrix`, `sym_kernel_matrix` | within the Part A bound; symmetrisation formula bit-identical on R's blocks |
| jitter (m1 1e-6, m2 **0.5e-6**, m3 1e-6, m4 **1e-6**) | `mape_svr.R:55`, `mape_sym_svr.R:68`, `rmspe_lssvr.R:26`, `rmspe_sym_lssvr.R:33` | `_kernels.JITTER`, `prepare_omega_m1/m2` | byte-identical from R's raw kernel |
| Algorithm 2 | `kernel-spectral.R` | `_spectral.adaptive_spectral_shift` | bit-identical, 21/21 |
| Algorithm 1 | `warm_start.R:15-84` | `_warm_start.warm_start_init`, `project` | bit-identical, 30/30 |
| Models 3/4 system + solve | `rmspe_lssvr.R`, `rmspe_sym_lssvr.R`, `utils-precondition.R` | `_lssvr` | system byte-identical; solve not bitwise (scipy's LAPACK), see `PHASE1_DRIFT.md` section 6 |

New runtime dependency: **scipy >= 1.11.4** (declared; tested at 1.11.4 with Python 3.11 / numpy 1.26.4
and at 1.18.1 with Python 3.13 / numpy 2.5.5). It is only used for `dgetrf`/`dgetrs`/`dgecon` in `_lssvr` (scipy's bundled OpenBLAS; audited 2026-12-12: the installed package never reaches R or a system LAPACK).
`_rnum.py` reproduces R's arithmetic (sequential long-double `sum`, netlib `dgemv`), and the bit-identity
of Algorithms 1 and 2 is conditional on it: **R linked to netlib BLAS, x86-64 x87 `long double`** (see its
docstring). On a platform where `numpy.longdouble` is not x87 the functions still work and are within a few
ulp, but the bit-identity tests would fail there; that is a platform fact to tier those tests on, not a bug.

## What changes if `warm_start` becomes an estimator attribute

- The binding does not care: warm start is just two optional input vectors and
  two returned arrays. A warm start is carried by **the caller** holding
  `alpha`, `alpha_star` from the previous fit.
- sklearn will not carry it for free. `clone()` drops fitted attributes, and
  `GridSearchCV`/`cross_val_*` clone per fold and per parameter point (and
  with `n_jobs>1` run them in separate processes), so an attribute set during
  one `fit` never reaches the next. R's `psvr_cv()` chains folds in a loop it
  owns; Python parity therefore needs its own CV driver (or an explicit
  `fit(..., alpha_init=...)` hook), not an attribute that sklearn is expected
  to preserve. Decide this before designing `fit`'s signature.
- **Index bookkeeping.** Returned duals are length-N in the *training subset's*
  row order. Reusing them on the next fold's (different) training subset needs
  a map from sample id to dual, plus a rule for new samples (zero) — and the
  box is per-sample (`100*C/y_k`), so a changed `C` or `y` changes feasibility,
  which is what the R-side projection is for.
- **Fold subsetting vs layout.** `Omega[np.ix_(idx, idx)]` returns a
  C-order copy, which the binding **rejects**. R's `psvr_cv()` shares one
  full-data Omega across folds; the Python equivalent must
  `np.asfortranarray(...)` each fold's block (an O(n^2) copy per fold, which
  should be budgeted), or the binding gains a sub-matrix entry point.
- **Threads.** GIL release is what makes threaded `n_jobs` workable; process
  workers instead pay to pickle Omega.

## Determinism contract the estimator inherits

- `-ffp-contract=off` is set in `CMakeLists.txt` for every target and the
  import fails if the probe detects fusion. **On baseline x86-64 that probe
  cannot fail** (no FMA to fuse): verify from the build log (below), not from
  the probe. `build_info()["fp_probe_informative"]` says whether the probe
  could have caught anything on this build.
- Kernel and solver results are deterministic run to run, thread to thread,
  and (`test_binding_vs_driver.py`) bit-identical to the standalone C++ core.
  They are **not** bit-identical to the R build; Phase 2's parity gates must be
  tiered accordingly (see `PHASE1_DRIFT.md` for the derived form of the bound).
- Cross-platform: libm `exp`/`pow` differ between platforms; arm64 has FMA;
  only x86-64 Linux/gcc 15.2 has been exercised.
- **The fixtures themselves are platform-specific references.** The R build
  that produced them used gcc's default contraction (`=fast`) on a baseline
  x86-64 target, so nothing could be fused; a regeneration on arm64 or with
  `-march=native` would differ in the R reference's last bits and is not
  comparable. The provenance block says so.
- **The solver verdict is scoped to a reference-BLAS R build** (netlib
  libblas 3.12.1, whose `dgemv` loop order equals the standalone `matvec`).
  With OpenBLAS/MKL/Accelerate the matvec half of "bit-equal alpha" does not
  carry over.

Check the flag from the build log (every compile line must match):

    pip install -v -e . 2>&1 | grep -E ' -c ' | grep -vc -- '-ffp-contract=off'   # expect 0

## The committed Python baseline in CI: what it asserts, what it does not claim

(Durable statement of decisions whose local log is `PSVR_STATUS.md` 22.2.2, which is gitignored. Code: `tests/py_baseline.py`,
`tests/test_py_baseline.py`, `.github/workflows/python-tests.yaml`, `crossimpl/write_py_baseline.py`.)

**Why `python-tests.yaml` greps the build log for `-ffp-contract=off` (added beyond the original brief).** FMA contraction
changes the rounding of every `a*b+c` the compiler fuses, so it moves the SMO solver's alphas **independently of
`long double` width and independently of BLAS**: the BLAS-focused gates below would report bits moving without saying why,
and the import-time probe cannot catch it on a baseline x86-64 build (see "Determinism contract" above). The flag is the one
build property the bit-identity contract rests on, and a build-system change that drops it (a different CMake default, a
user toolchain file with `-march=native -O3`) is silent otherwise. The step fails the job if any compile line lacks the
flag, or if there are no compile lines to inspect.

**What the baseline's `scope` means (it is also the `scope` key of `psvr_py_baseline.json`'s provenance).** Bit-identity of
the committed baseline is established **across machines at a fixed toolchain**: the generating laptop and GitHub-hosted
runners (several CPU models, Intel and AMD) all with **gcc 15.2.0 and glibc 2.43**. It does **not** claim bit-identity
across toolchains: a different gcc or glibc is the likeliest thing to move `exp`/`pow` in the kernel evaluation and with it
the SMO trajectory, and none has been tried. It does not claim agreement with R (`test_cross_fixture.py`, `crossimpl/run.py`
answer that), it does not claim Python is right (only that it did not change), and it makes no statement off x86-64 Linux,
where the gates skip with a reason instead of inventing a tolerance.

**What the alien-core gate demonstrates, and for which cases.** `test_smo_channel_alien_core` runs the SMO channel in a
child forced to **Nehalem** and `test_alien_core_gate_is_not_vacuous` checks that the child really loaded Nehalem (read
back) and that BLAS-dependent output differs from the Haswell baseline. Measured on the laptop against the Haswell
baseline (MAPE `fitted`/`pred`, 90 cases):

| requested core | kernel actually loaded | cases that differ from the Haswell baseline |
|---|---|---|
| Nehalem | Nehalem | **71/90** (19 do not) |
| Prescott | **Katmai** (OpenBLAS aliases the request) | **72/90** (18 do not) |
| Zen | **Haswell** (same kernel as the baseline: the control) | **0/90** |
| SkylakeX | not runnable on that CPU (no AVX512) | no measurement |

What follows, and only this: the gate detects cores that **actually load a different kernel**; it is not a
Nehalem-specific result, because a second, independent alien kernel (Katmai) also differs, and a request that loads the
same kernel (Zen -> Haswell) differs in nothing. The two blind sets were compared case by case: 17 cases are blind under
both; Nehalem alone is blind on `mape-none-polynomial-rho1.5-s0` and `mape-odd-rbf-rho1.5-s0`; Katmai alone is blind on
`mape-none-rbf-rho1.5-s1`; so the sets (19 and 18) overlap in 17 of their 20 distinct cases and are not identical. Ten of
the 17 shared cases are the structurally blind `mape-even-linear-*` (below), blind for every kernel **by construction**,
so across the two kernels they are one fact counted twice, not independent evidence.
The runners' bit-identity on the SMO channel with their default cores (Prescott/Cooperlake/SkylakeX, ...) is **not**
evidence about the BLAS channel: the SMO channel is BLAS-free and passes on any kernel.

**The alien-core gate's count, stated as what it is.** "90/90" counts assertions **executed**, not assertions **capable
of failing**. Informative: **71/90** (Nehalem); structurally vacuous: **19/90** = the 10 `mape-even-linear-*` (whose
symmetrised kernel is exactly diagonal, so `Om @ M` is an elementwise scaling and identical across kernels) plus 9 short
converged fits at `rho_y = 1.5` (`none-linear` s0/s1, `none-polynomial` s0/s1, `odd-rbf` s0, `odd-linear` s0/s1,
`odd-polynomial` s0/s1). The liveness test's positive control is an aggregate over the 90 and is satisfied by the other
71; on the 19 the gate passes without having been shown able to fail.

**"78 of 90" and "71 of 90" are different quantities and must not be compared or differenced.** 71 is a clean
Nehalem-versus-Haswell **kernel swap** (nothing else changed). 78 comes from one **reconstructed deliberate corruption**
(a BLAS multiply inserted into the Omega preparation), run once; it is not a measured detector sensitivity, and "78 of 78"
is not used: it conditions on detection and is circular. Where a capability-based denominator is wanted, use 71, which was
measured independently of the detector. The same 10 `mape-even-linear-*` cases cannot exhibit a difference under any
corruption, for the reason above; two further cases (`mape-none-rbf-rho1.5-s1`, `mape-none-linear-rho1.5-s0`; 13 and 11
iterations) survived this particular corruption and are corruption-dependent, not structural. The corruption was
reconstructed from an earlier session, not recovered (a competing reconstruction gave 80/90; see `PSVR_STATUS.md` 22.2.2).

**The manifest (`psvr_py_baseline.manifest`).** The `.json` holds values the gate asserts against (`converged`,
`iterations`, byte offsets) and, before the manifest, nothing vouched for it: `provenance.bin_sha256` vouches only for the
`.bin`. The manifest records the SHA-256 of the **raw bytes** of both `psvr_py_baseline.bin` and `psvr_py_baseline.json`,
written in the same operation as the two files (`py_baseline.write_baseline`, the only writer; `crossimpl/
write_py_baseline.py` calls it), and verified by `py_baseline.verify_manifest` **before** any expectation is read out of
the `.json` (`load_baseline`, called at module level in `test_py_baseline.py`). Raw bytes were chosen over a canonicalised
form because the files are machine-generated and byte-stable, so there is no serialisation ambiguity; the failure mode is
that **a reformat by any other tool (re-indenting the JSON, line-ending conversion, a trailing newline) invalidates the
hash**, by design. The property it provides is narrow: any change to an asserted value yields a diff in a file whose only
purpose is integrity. It is not unforgeable: whoever can edit the `.json` can edit the manifest; the chain ends in git
history and review. `PSVR_BASELINE_DIR` can redirect the baseline and leaves no diff, so the test report and the CI gate
summary print the resolved directory and whether it is the committed default.

**Open debt: what `SMO_ENVELOPE_C` calibrates, and what it is used for (recorded 2026-12-14, not resolved here).**
(1) `SMO_ENVELOPE_C = 10.2` (10.174 rounded) is the maximum of `spread_fit/(tol*sqrt(rho_y))` over 324 cells of **one**
solver perturbed by 1e-12 (rho 300, tol 1e-4, seed 4; `python/results/task2_rho_sweep.json`, commit `135fb33`). It is a
single-solver self-sensitivity statistic. It is currently used as a bound on the difference between **two
implementations**. Those are different quantities. Consequence, stated plainly: the assertion passing does **not**
establish a cross-implementation bound; it establishes that the cross-implementation training-fit spread stays below a
threshold calibrated from single-solver sensitivity, a weaker and differently grounded claim. **Open:** either
re-calibrate the constant against measured cross-implementation differences, or restate what the assertion claims so it
matches what was calibrated.
(2) In `cross-impl` run 49159196550, R loaded **Cooperlake** and Python loaded **SkylakeX** in the same job on the same
VM: R links the system libopenblas while numpy ships its own vendored OpenBLAS, so the two sides run different builds with
different dynamic-arch tables. The cross-implementation spread therefore confounds three factors: implementation
difference, BLAS build difference and loaded-kernel difference; the current design does not separate them. **Open:** the
separating experiment is to pin both sides to the same kernel and measure the residual spread, which would be the
implementation difference proper. Not scoped here and not run.

## Floors

Declared: **Python >= 3.11, numpy >= 1.26, scipy >= 1.11.4** (build: scikit-build-core >= 0.10,
pybind11 >= 2.13, CMake >= 3.18).

- *Tested:* Python 3.13 with numpy 2.5.5 / scipy 1.18.1 / pybind11 3.1.0 / scikit-build-core
  1.2.0 (development venv) **and** Python 3.11.18 with numpy 1.26.4 / scipy 1.11.4 / pybind11
  2.13.0 / scikit-build-core 0.10.0 / pytest 8.0.0 (floor env, built with `--no-build-isolation` so the
  floor versions really are the ones used): both build and pass the full suite
  (**1650 passed** in each as of 2026-12-13 (re-measured: 1276 immediately before `tests/test_py_baseline.py` was added, +192 with it = 1468, then +181 when the baseline was split into an unpinned SMO gate, a forced-Nehalem SMO gate and the Haswell-pinned BLAS gate, then +1 for the liveness test of the forced-Nehalem gate; the 1271 here was stale), x86-64 Linux, gcc 15.2, run with no R on PATH; no `NOT_CRAN` setting applies to this suite: **0 skipped at the floor, 10 skipped at the current versions**, the array-API items of scikit-learn 1.10 that need `SCIPY_ARRAY_API`. The earlier 563 / 568 became 568 + 523 scikit-learn items + 180 estimator parity cases; the same two environments also carry scikit-learn 1.6.0 / 1.10.0 and pandas 2.2.3 / 3.1.2).
  Python 3.12, 3.14 and numpy 2.0-2.4 are untested.
- *Why these numbers:* policy = the oldest CPython still receiving upstream
  security fixes at the time of writing (2026-12: 3.10 reached end of life in
  2026-10, so 3.11), and the oldest numpy that has wheels for every Python in
  the supported range up to 3.12 (1.26). SPEC 0 would set a higher floor; the
  binding uses only the basic ndarray API (no numpy headers at build time, no
  C-API ABI coupling), so the lower floor costs nothing today. The
  estimator did NOT raise the numpy floor: scikit-learn 1.6.0 (its own floor here) needs only numpy >= 1.19.5.
- Not covered: 32-bit x86 (x87 evaluation would void the determinism
  contract and the build does not add `-msse2 -mfpmath=sse`), MSVC
  (`/fp:precise` is set but unverified), clang, macOS, Windows, arm64.

## Part C: estimator API options (a proposal; nothing here is implemented)

### What `psvr_cv()` carries, and across what (read from `R/psvr_cv.R`)

A sequential loop over folds, no parallelism. Per fold *i*:

* **kernel**: for an `rset` input it builds `Omega` (or `Omega_s`) **once over the full data** and slices
  `Omega_full[row_ids_i, row_ids_i]` per fold (O(n^2) copy per fold, the O(N^2 p) kernel work done once).
  Valid across folds *and* across any `C`/`eps` grid that shares the kernel parameters.
* **warm start**: for *i* > 1, the previous fold's `alpha`, `alpha_star` (length-N, training-row order)
  are mapped to the new fold **by row id** (`intersect(row_ids_prev, row_ids_i)`; new rows get 0), then
  Algorithm 1 projects them onto the *new* box `100 C / y_k`. Valid only inside one `(kernel, C, eps)` setting
  and only in fold order.
* it also scores each test fold (mape, rmspe, mse, r2) and returns one row per fold.

| cache | key | shared across folds | shared across a `C`/`eps` grid |
|---|---|---|---|
| full-data kernel | kernel parameters | yes | **yes** (the big saving when tuning) |
| `Omega[train, train]` as a Fortran-ordered copy | fold | no (per-fold O(n^2) copy; the binding rejects the C-order result of `np.ix_`) | n/a |
| duals (warm start) | `(kernel, C, eps)` and the fold *chain* | **yes, in order** | only along an ordered path, via the projection |

### Option A: the object owns the fold loop (sklearn's `LassoCV` / `LogisticRegressionCV` / `RidgeCV` idiom)

```python
cv = PSVRCV(kernel="rbf", sigma=[0.5, 1, 2], C=[1, 10, 100], eps=[1, 5], cv=KFold(5), loss="mape")
cv.fit(X, y)             # loops folds sequentially, warm-starting each from the previous; refits at the best
cv.best_params_, cv.cv_results_, cv.predict(Xnew)
```

* **Pros.** Exact parity with `psvr_cv()` (order, kernel reuse, row-id mapping, projection); the only option
  that can cache *both* the kernel (across folds and grid) and the duals (across the fold chain and along an
  ordered `C` path, as `LassoCV` does along `alpha`). Single place to enforce `n_jobs` over grid points (each
  worker owns a whole chain).
* **Cons.** Re-implements model selection that `GridSearchCV` already does (multi-metric scoring, refit,
  `cv_results_` schema, pruning); does not compose with `Pipeline`, `RandomizedSearchCV`, Optuna wrappers;
  two ways to do the same thing; the CV estimator is a second class to maintain for four models x symmetry.

### Option B: a precomputed-kernel estimator + a custom cv / cached kernel (the `SVR(kernel="precomputed")` idiom)

```python
K = kernel_matrix(spec, X)                                  # once; or from the same kernel params of the whole grid
GridSearchCV(PSVR(kernel="precomputed", loss="mape"), {"C": [...], "eps": [...]},
             cv=KFold(5), n_jobs=4).fit(K, y)               # sklearn slices K[train][:, train], K[test][:, train]
```

The estimator declares the input pairwise (`__sklearn_tags__().input_tags.pairwise = True`; `_pairwise` on older
sklearn), so sklearn itself slices the square kernel per fold.

* **Pros.** Composes with everything in sklearn; the kernel is computed once by the user and shared across
  folds and the whole grid (the saving that matters most); trivially parallel; small surface.
* **Cons.** **No warm start**: sklearn clones the estimator per fold, in any order, possibly in other
  processes (`n_jobs > 1`), so there is no previous fold to start from. A "cv splitter" cannot fix that: it
  yields index arrays, not state; a shared mutable cache passed as a parameter is deep-copied by `clone()`
  unless it defines `__deepcopy__` to return itself, which is a hack that still dies under process workers
  and out-of-order scheduling. The per-fold slice is a C-order copy, so `fit` pays `np.asfortranarray` (O(n^2))
  per fold; and symmetric models need `Omega_s` *and* the rectangular `K(x_new, X_train)` /
  `Ks(x_new, X_train)` at predict time, which the user must supply in the same convention.

### Option C: `Pipeline` with `memory` (joblib cache)

```python
Pipeline([("kernel", KernelMatrix(sigma=1.0)), ("svr", PSVR(kernel="precomputed"))], memory="cache_dir")
```

* **Pros.** Pure sklearn; the kernel step is cached across **grid points that vary only `C`/`eps`**
  (same transformer params, same input).
* **Cons.** Caches the wrong axis for CV: each fold's training matrix is different, so `fit_transform`
  never hits across folds; the cached object is the fold's own (n_train x n_train) kernel, not a slice of one
  full-data kernel, so the O(N^2 p) work is redone per fold. Hashing the input data on every call; no warm
  start. Strictly dominated by Option B for the kernel and gives nothing for the duals.

### Option D: `warm_start` as an estimator attribute (the `SGDRegressor` / `MLPRegressor` idiom)

```python
est = PSVR(C=1.0, warm_start=True, kernel="precomputed")
for C in [1, 3, 10, 30]:                 # a regularisation path on a FIXED training set
    est.set_params(C=C).fit(K, y)       # starts from the previous dual_coef_, projected onto the new box
```

* **Pros.** Familiar; exactly right for a `C`/`eps` path on one training set, where the projection exists to
  handle the changed box; tiny API.
* **Cons.** **Dies under `clone()`**: `GridSearchCV` / `cross_val_*` clone per fit, discarding fitted
  attributes, and separate processes share nothing. And it cannot do the *fold* warm start even in a
  hand-written loop: consecutive folds have different training *rows*, `fit` sees only an array with no row
  identity, so the id mapping that `psvr_cv()` does has nowhere to live without a `sample_ids` argument that
  sklearn's search tools will not forward.

### Recommendation

**A, implemented first as a function, not a class**, plus **B's precomputed-kernel mode on the base estimator**,
plus **D's `warm_start` only for explicit paths**:

1. `PSVR` (the estimator) supports `kernel="precomputed"` and cold-start `fit`; `GridSearchCV` works with it
   and shares the kernel (Option B), covering the common case where the kernel cost dominates.
2. `psvr_cv(est_or_params, X, y, cv=KFold(5), ...)` is a plain function that owns the fold loop, takes any
   sklearn splitter, builds the full kernel once, chains duals by sample id, and returns a `cross_validate`-shaped
   dict. This is the R function ported, with R's name, and is the **only** place the cross-fold warm start can
   live under sklearn's clone-per-fit contract. Wrapping it in a `PSVRCV` class later (Option A proper) is
   then mechanical, and costs nothing now.
3. `warm_start=True` on the estimator, for `C`/`eps` paths on a fixed set, only if a user asks for it.

**Why not C:** it caches the one thing that does not repeat. **Why not D alone:** it cannot deliver the
feature the target names. **Why not B alone:** it silently drops `psvr_cv()`'s warm start, which the 0.1.0
parity target includes. What I have *not* measured: how much the warm start buys in Python on real folds
(R's own note says block-k=4 dominates it, `psvr_cv.R:103-108`); if it is small, B alone may be the
better 0.1.0 and the function can wait.

## Estimator API (implemented, 2026-12-12): what was chosen, and what it constrains for `psvr_cv`

Two estimators in `src/psvr/_estimators.py`, exported from `psvr`: **`MapeSVR`** (Models 1-2, epsilon-SVR with MAPE) and
**`RmspeLSSVR`** (Models 3-4, LS-SVR with RMSPE); `sym_type` and `kernel` are parameters, as in R's two fitters.
*Names:* CapWords with the loss in the name, in the pattern of scikit-learn's `SVR` / `NuSVR` / `KernelRidge`; `Mape` and
`Rmspe` are R's own tokens (`psvr_mape`, `psvr_rmspe`), so the two ecosystems stay explainable against each other.
No `PSVR` prefix (the package name is already the namespace) and no `Regressor` suffix (`SVR` already says it).

| R (`psvr_mape` / `psvr_rmspe`) | Python | notes |
|---|---|---|
| `C`, `eps` | `C`, `epsilon` | **`epsilon` is a PERCENTAGE of `y_k`**, unlike scikit-learn's absolute `epsilon` |
| `gamma` (LS-SVR Gamma) | **`Gamma`**, default `"auto"` = `var(y, ddof=1) * n` resolved at `fit` (stored in `Gamma_`) | capitalised: scikit-learn's `gamma` is the RBF coefficient, a different quantity. `"auto"` is the quantity R's `cost_psvr_ls_data()` computes (there as the anchor of a search range, upper bound `log2(var(y) * n) + 4`; R has no point default). `MapeSVR.C` deliberately has NO such rule: `cost_psvr()` is not derived, so `C` stays a plain number (default 10) to be tuned |
| `make_kernel(type, sigma, degree, coef0)` | `kernel` in `rbf`/`linear`/`polynomial`, `sigma`, `degree`, `coef0` | RBF is `exp(-d^2 / 2 sigma^2)` as in R, NOT scikit-learn's `exp(-gamma d^2)`; `"poly"` is not an alias. Parameters of an unselected kernel are not validated |
| `sym_type` | `sym_type` `"none"`/`"even"`/`"odd"` | same |
| `tol`, `max_iter`, `block_k4_enabled`, `alpha_couple` | same names | `max_iter` default 100000 as in R |
| `precondition` | `precondition` | `"auto"`/`"always"`/`"never"`/positive number, via the ported `.resolve_precondition` |
| `solver = "osqp"`, `engine`, `warm_start_check`, `alpha_init`, `alpha_star_init`, `precomputed_Omega(_s)` | **not exposed** | osqp and the R engine have no Python counterpart; warm start and precomputed kernels belong to the `psvr_cv` design below |
| *(no defaults; `C`, `eps`, `gamma`, `kernel` are required)* | `C=10`, `epsilon=5`, `Gamma="auto"`, `kernel="rbf"`, `sigma=1` | scikit-learn requires a no-argument constructor, so the defaults exist only here (R divergence). RBF because linear/polynomial SMO fits mostly do not converge at `rho_y >= 10` (`PSVR_STATUS.md` 18.4) |

Other deliberate differences from R: at least **2 samples** (not an R rule; scikit-learn's `check_fit2d_1sample` accepts
either a fit or a "1 sample" error, and a one-sample regression is degenerate); non-convergence is a
`sklearn.exceptions.ConvergenceWarning` plus `converged_` / `n_iter_`; `fit` validates everything (`__init__` only stores);
`X` is finite (the binding's rule, `Decision for Pablo` below), `y` finite and `> 0`, never coerced. The positive-target
requirement is declared with `__sklearn_tags__().target_tags.positive_only = True` and enforced in `fit`.
Fitted state. **Models 1-2** (support-vector pruning, `fix/sv-pruning-parity`; before it `dual_coef_` was length N with
zeros kept and `predict` used the full dual, which R does not): `support_` (indices, `abs(alpha_ - alpha_star_) > tol`, R's
`sv_idx`), `support_vectors_` (`X_fit_[support_]`, R's `X_sv`, F-ordered), `dual_coef_` (the PRUNED `beta`, length
`n_support`, 1-D as in R; scikit-learn's `SVR.dual_coef_` is the same quantity shaped `(1, n_support)`), `alpha_`,
`alpha_star_` (FULL length, training-row order, never pruned), `intercept_`, `X_fit_` (an owned copy), `n_iter_`,
`converged_`, `spectral_shift_`, `n_features_in_`. `predict` evaluates against `support_vectors_` only. **Models 3-4**
(R prunes nothing there: `.fit_rmspe` stores all N alphas and `X_train`): `dual_coef_` (R's `alpha`, length N),
`intercept_`, `X_fit_`, `n_features_in_`, `precondition_applied_`; no `support_`.
**Open design item: the pruning threshold is the solver's `tol`.** `tol` is the SMO stopping tolerance (relative to `y`,
per pair, `tol * max(y_p, y_q)`), and it is reused here as an ABSOLUTE threshold on `abs(beta)`, because R does exactly
that (`which(abs(beta) > tol)`, `R/mape_svr.R:155`, `R/mape_sym_svr.R:179`) and the point of this change is parity. The two
quantities have different units, and no separate pruning parameter was added; whether there should be one (and whether R
should keep the reuse) is undecided. There is no `fitted_values_`: R's fitted values include the jitter
and the Algorithm 2 shift and are not `predict(X)`; the parity judge takes them from the functional layer.

**scikit-learn floor: `>= 1.6`** (declared dependency). `__sklearn_tags__` / `target_tags.positive_only` and
`sklearn.utils.validation.validate_data` first exist in 1.6; before it the tag API is `_more_tags` and `validate_data` is a
private method, so supporting both would be two code paths for a version range nobody can test here. 1.6.0 needs
only `numpy >= 1.19.5`, so the numpy floor is NOT raised (`importlib.metadata.requires('scikit-learn')` in the floor env: `numpy>=1.19.5`, `scipy>=1.6.0`) (the "Phase 2 will likely raise the numpy floor" note above is
resolved: it does not). `pandas` is a test-only dependency (`check_regressor_data_not_an_array`).

**`check_estimator` passes for every default-constructed instance since `Gamma="auto"` (2026-12-12).** Before that,
`RmspeLSSVR(sym_type="even")` and `("odd")` at the fixed default `Gamma = 10` failed `check_regressors_train` (its
`score(X, y) > 0.5` assertion; 3 items each, scikit-learn 1.10.0 and 1.6.0) and passed at `Gamma >= 100`. The default was
replaced by a rule derived from R rather than by a number picked to pass: on that check's data (n = 200, var(y) = 1.005)
`var(y) * n = 201`, which was not chosen, only measured afterwards to be on the passing side.
**What passing shows, and what it does not.** The mechanism, now measured: a fixed Gamma does not scale with `n`. The kernel
matrix grows with `n` while the added diagonal is `y_k^2 / Gamma`, so `Gamma = 10` over-regularises a 200-sample fit
(train R^2 0.53 non-symmetric, 0.25 even, 0.33 odd, versus 0.99 / 0.95 / 0.96 at `Gamma = 201`); the symmetric models,
whose kernel is halved, fell furthest below 0.5. **The check scores the model on its own TRAINING data in 10 dimensions with
`sigma = 1`, i.e. in a near-interpolation regime.** Held-out R^2 on a 150/50 split of the same data is about 0 for every
variant, symmetric or not (non-symmetric 0.02, even -0.21, odd 0.10 at `Gamma = 201`). So the symmetric instances pass for the
reason the non-symmetric one does (the training fit is no longer swamped by the ridge), NOT because they model the
target's structure, and the battery cannot tell them apart on that. See also the note on even kernels and trends in
`PSVR_STATUS.md` (even-symmetry section).
What passes, with `expected_failed_checks` empty and no `poor_score` tag: the full battery for **10 chosen configurations**
(both estimators x none/even/odd with RBF, plus linear and
non-symmetric polynomial degree 2), at scikit-learn 1.6.0 (Python 3.11, numpy 1.26.4, scipy 1.11.4; 1272 passed, 0 skipped, measured 2026-12-12) and at 1.10.0 (Python 3.13.12, numpy 2.5.5, scipy 1.18.1; 1272 passed, 10 skipped = the array-API checks).
Other points: no symmetric polynomial instance is in the battery because an even degree-2 kernel spans only even monomials and
cannot fit the check's linear trend (a property of the model, Assumption 3); `check_array_api_input` is skipped at 1.10 (10
items, `SCIPY_ARRAY_API` unset), the estimators do not claim array-API support.

### What `check_estimator` establishes, and what it does not (read this before quoting "1272 passed")

**Establishes:** the estimators are not broken in the specific ways scikit-learn's battery tests for. The API contract
(`fit` returns `self`, `get_params`/`set_params`/`clone` round-trip, no mutation of arguments, `n_features_in_`, input
validation and the error types, NaN/Inf and dtype handling, pandas and list inputs, the declared tags such as `positive_only`;
the full list is whatever the installed scikit-learn's `check_estimator` runs). Each is a statement about how the object behaves as a scikit-learn
component. A failure here would mean `GridSearchCV`, `Pipeline` or `clone()` could misuse it.

**Does not establish: that either estimator models anything.** The battery's targets are generated for API checks, not for this
loss. They are not strictly-positive, percentage-error-shaped series, and the checks that look at quality
(`check_regressors_train`) score the model on its own TRAINING data, in a near-interpolation regime where almost any flexible
kernel regressor passes. Measured on that data (`RmspeLSSVR`, RBF, 150/50 split, `Gamma = var(y) * n`): out-of-sample R^2 is
about zero for every symmetry variant (none 0.02, even -0.21, odd 0.10). It was not recorded for `MapeSVR`; do not infer it
either way. A model that predicts close to a constant on held-out data passes this battery.

**Consequences for how the number is used:**
- **1272 is not a quality signal and not a count of independent pieces of evidence.** It is the number of check invocations
  across 10 chosen configurations (roughly 127 per configuration, so the total scales with how many configurations are listed). Adding a configuration raises it;
  it says nothing about forecasting accuracy, and a higher count is not better.
- **A pass is necessary, not sufficient, for release.** Evidence that the estimators implement the paper's models is elsewhere:
  the cross-implementation gate against R (`crossimpl/`, 180 cases through the user path), the fixture-based parity tests, and
  `tests/test_py_baseline.py`, which asserts bit for bit that the port still reproduces its own committed outputs on those 180
  cases (a regression gate, not agreement with R; strict tier = x86-64 Linux with the BLAS pinned to Haswell).
  Evidence that they forecast well would need percentage-error-shaped data and a held-out metric (MAPE/RMSPE) against a
  baseline; no such test exists in this suite.
- **Nothing is waived, but that has a boundary.** `expected_failed_checks` is empty and no `poor_score` tag is set. That is
  true of the 10 configurations tested, which exclude symmetric polynomial kernels (an even degree-2 kernel cannot fit the
  battery's linear trend: a property of the model, not a defect). Untested configurations are unevidenced, not passing.
- **The `Gamma = "auto"` change illustrates the limit.** It moved the symmetric instances from failing to passing by fixing the
  over-regularisation, yet held-out R^2 at the passing `Gamma` is about zero (figures above). The battery could not tell
  "fits the structure" from "stops being swamped by the ridge".

**What this API constrains for `psvr_cv` (it should not make it harder; these are the commitments):**
1. **`fit(X, y)` stays plain.** There is no `sample_id`, `alpha_init`, `warm_start` or `groups` argument and none should be
   added: sklearn's search tools will not forward them and `clone()` drops the state. The fold loop is a function that owns
   the loop (Option A as a function, as recommended above), so nothing in the estimator has to change to host it.
2. **The solve is separable from preparation.** `MapeSVR._fit_prepared(Omega, y, kw, alpha_init, alpha_star_init)` takes a
   PREPARED Omega (jitter and, for Model 2, Algorithm 2 already applied) and optional already-projected duals; `fit` calls it
   with neither, and a test pins that the cold call reproduces `fit` bit for bit and that a warm start from the solution
   converges at once. It is private and sets attributes on `self`; a `psvr_cv` function should either use a throwaway
   instance per fold or have the body lifted into a module function. Either is a refactor, not an API change.
3. **Duals are kept apart, FULL LENGTH and in training-row order** (`alpha_`, `alpha_star_`, never only `dual_coef_`), because
   the cross-fold warm start maps them by sample id and then projects onto the new box `100 C / y_k`. This is unchanged by
   support-vector pruning: `dual_coef_` is now the pruned `beta[support_]` and so can NOT serve as a warm start; only
   `alpha_` / `alpha_star_` can, exactly as R keeps its full-length `alpha` / `alpha_star` "for warm-start" beside the pruned
   `beta`. A test (`tests/test_sv_pruning.py`) pins the shapes and runs `_fit_prepared` from them. The new state is
   `support_`, `support_vectors_` and the pruned `dual_coef_` (see "Fitted state" above).
4. **`fit` always rebuilds the kernel** and keeps no `Omega` (N^2 memory). Sharing one full-data kernel across folds and across
   a `C`/`epsilon` grid, the saving that matters most when tuning, therefore cannot go through `fit`; it is another reason the
   fold loop must be a function. **`kernel="precomputed"` (Option B / recommendation item 1) is NOT implemented.** It would be
   additive (a fourth `kernel` value) but needs a decision this session did not take: for the symmetric models the user
   would have to supply `Omega_s` and the rectangular `Ks(x_new, X_train)` in the same convention.
5. **Non-convergence warns.** A fold loop will see one `ConvergenceWarning` per non-converged fold; `psvr_cv` should record
   `converged_` per fold and suppress the warning itself, not rely on callers' filters.
6. **`fit` copies `X`** (`X_fit_`, one O(Np) copy, so a caller mutating its array cannot change predictions); `X_fit_` rows
   are the sample identity a fold map would use, so the sample-id to row map lives in `psvr_cv`, not in the estimator.

## Decision for Pablo: the validation asymmetry (re-measured 2026-12-15; the earlier version of this table was stale)

The core validates nothing, so the Phase-1 binding validates what it can. This table was **re-measured**, not
edited by hand: one R or Python process per probe, every row, all four models on the R side. "main" is `ad2b3b8`
(which already contains 88fa6f4 and 1d30750, the non-finite patch); "branch" is `fix/nonfinite-lssvr`
(`1bb4c73`, Models 3-4). Linux x86_64, R 4.5.2; Python 3.13.12 / numpy 2.5.5 / scikit-learn 1.10.0, extension
built from `python/` of `ad2b3b8`. Probe data: N = 30, p = 2 (binding probes p = 3), RBF sigma = 1, one bad entry at row 5.

| input | R on main | R on branch | Python | status |
|---|---|---|---|---|
| `y <= 0` (-1 and 0) | `stop()`, `.validate_y_positive`, all 4 models | same | `ValueError`, same rule and wording | symmetric, unchanged |
| `y = NaN` | `stop("1 target value is not finite (NA, NaN or Inf). ...")`, all 4 | same | estimator: `ValueError("Input y contains NaN.")` (scikit-learn's `validate_data`); binding: `ValueError` | **CLOSED** by 88fa6f4 (was an accidental `all(y > 0)` error); the wording differs |
| `y = Inf` | same `stop()` as NaN, all 4 (was: accepted, `[0, 0]` box, `converged = TRUE`) | same | `ValueError` (estimator and binding) | **CLOSED** by 88fa6f4 |
| `X` with NaN | Models 1, 2: `stop("The kernel matrix contains non-finite values ...")`. Models 3, 4: **returned a fit, `alpha` all `NaN`** | Models 1-4: the same `stop()` | estimator: `ValueError("Input X contains NaN ...")`; binding rejects a non-finite `Omega` | Models 1, 2 **CLOSED** by 88fa6f4 + 1d30750 (the `free(): invalid size` abort no longer occurs); Models 3, 4 **CLOSED** by 1bb4c73 |
| `X` with Inf / -Inf | Models 1, 2: the same `stop()` (was: a non-converged fit). Models 3, 4: a fit with `alpha` all `NaN` | Models 1-4: the same `stop()` | `ValueError` (estimator and binding) | as the row above |
| `X` dtype and layout | integer matrix, `data.frame` and a reversed/sliced matrix all fit, silently, on all 4 models. R has no float32 and no memory-order distinction: it coerces with `as.matrix` / `as.numeric` | same | **estimator** accepts int64, float32, Fortran-order, non-contiguous and a list of lists (casts at its boundary; measured on Models 1-4 for int, Models 1 and 3 for the rest). **Binding** `smo_fit` rejects float32 `Omega`, int `Omega`, C-order `Omega`, float32 `y` and non-contiguous `y` (5 of 5 measured) | not an asymmetry at the estimator; the binding's strictness is deliberate (a C-order buffer would otherwise be read transposed) |
| warm-start feasibility | `.warm_start_init` **projects first**, then checks with `1e-9 * max(C_k)` (absolute), `R/warm_start.R:172` | same | the binding **rejects** an unprojected start, `1e-9 * (1 + sum(alpha + alpha*))` (relative), `python/binding/_core.cpp:203`; the port's `warm_start_init` keeps R's absolute check, `python/src/psvr/_warm_start.py:94` | **OPEN: the predicates still differ.** Measured below |
| `C`, `eps`, `gamma` ranges | not re-measured in this pass | not re-measured | not re-measured | carried over from the earlier table, unverified |

**Warm-start predicates, measured.** Two starts on the same box (`max C_k` = 995 in the Python fixture, so R's
absolute tolerance is 9.95e-7): (A) `alpha = alpha* = 0.5 C_k`, plus a residual of `2 * 1e-9 max C_k` = 1.99e-6.
The binding's relative tolerance is 2.08e-5, so **the binding accepts** (converged); R's absolute tolerance is
9.95e-7, so R's predicate would reject it. (B) near-zero duals with a residual of `0.5 * 1e-9 max C_k` = 4.97e-7:
the binding's relative tolerance is 1.0e-9, so **the binding rejects** ("violate sum(alpha) == sum(alpha_star)");
R's absolute tolerance would accept it. R's predicate was *not* driven directly with these residuals, because
`.warm_start_init` projects first and the projection removes them: both starts are accepted by R, with
post-projection residuals 2.8e-13 and 9.6e-23. The R side of the comparison is therefore the formula at
`R/warm_start.R:172`, not a measured rejection. **The two predicates are different (R absolute, binding
relative) and are to be unified before the cross-fold warm-start chain ships.**

**What is left after Task 1, as found (not assumed to be zero).**

1. *Acceptance of non-finite `y` and `X` is now symmetric on all four models.* The remaining difference is
   wording: R says "The kernel matrix contains non-finite values", scikit-learn says "Input X contains NaN".
2. **Model 1 with `solver = "osqp"`** rejects non-finite `X`, but **not through the validator**: the fitter
   (`R/mape_svr.R`) never calls `.validate_omega_finite()`, so the error is OSQP's own ("OSQP setup failed with
   error code 4: KKT matrix factorization. The problem seems to be non-convex."). Same result on main and on the
   branch; not changed here (outside Models 3-4). Model 2 validates before the solver branch
   (`R/mape_sym_svr.R:75`), so it covers both solvers.
3. The warm-start predicates differ (above).
4. Not covered by any row: non-finite `newdata` at predict time, and the `C` / `eps` / `gamma` / `tol` range rows.
5. The Python column of Models 2 and 4 was probed for `y` NaN/Inf, `X` NaN/Inf and integer `X`; the other
   dtype probes were run on Models 1 and 3 only (the symmetric variants share `_validate_fit_data`).

Options: **(1)** make R match (finiteness checks in the fitters); **(2)** keep Python stricter and document it as
intentional; **(3)** loosen Python to R's behaviour. Option (1) for `y` and `X` finiteness is **now done on R** (the
patch is applied: 88fa6f4 and 1d30750 for `y` and for Models 1-2, 1bb4c73 for Models 3-4), which makes (2) and
(3) moot for finiteness. The decision that remains is the warm-start predicate (unify on one, before the
cross-fold chain) and whether Model 1 with `solver = "osqp"` should call the validator. The out-of-bounds write in the SMO core is
located and fixed (PSVR_STATUS.md section 17.1). The estimator must still not paper over a difference by adding
checks R lacks or removing ones the core needs.

## Packaging: the sdist decision (A5; recorded, NOT implemented)

**Problem.** The extension compiles `../src/core_*.cpp`, outside `python/`. An editable or wheel
build from a source tree works; an sdist contains only `python/`, so it cannot be built from.
scikit-build-core's `sdist.include` takes paths relative to the project root and cannot reach
`../src`.

**Ruled out.** Restructuring `src/` (moving the core under a shared directory): that layout is what
CRAN reviewed and what `R CMD build` expects, and the `.Rbuildignore` entry `^python$` keeps the
other direction clean. Not touched.

**Options evaluated.**

| | option | sdist builds | source of truth in git | cost |
|---|---|---|---|---|
| a | leave as is; ship wheels only, `pip install git+...#subdirectory=python` for source installs | no PyPI sdist | one | no sdist for distro/conda packagers or exotic platforms; pip's git build works because the whole checkout, `../src` included, is present |
| b | commit a copy (or symlink, or submodule) of the core under `python/` | yes | **two** (or a symlink Windows/zip tools break) | a second committed copy that can drift: exactly what the Phase-1 "do not copy or vendor" decision guarded against |
| c | **the sdist step copies the core** into `python/_core_src/` (generated, git-ignored, never committed), with a manifest; `CMakeLists.txt` uses `_core_src/` when present, `../src` otherwise | yes | **one** | listed below |

**Recommendation: (c).** It is the only option that gives a PyPI sdist without a second committed
copy. The Phase-1 rule's purpose was "no second source of truth in git"; a generated,
manifest-checked, uncommitted copy that exists only inside the sdist archive does not create one,
but the rule's wording ("do not copy") needs the exception recorded here.

**What (c) costs, concretely.**

1. **An in-tree build backend** (`backend-path = ["tools"]`, `build-backend = "_psvr_backend"`, ~30
   lines) that delegates to `scikit_build_core.build` and wraps `build_sdist` to copy the core files
   first. skbuild-core has no pre-sdist hook; this is the standard way to get one.
2. **An explicit file list**, not a glob: the core files (`core_*.cpp`, `core_*.h`) and none of the
   Rcpp-facing ones (`binding_*.cpp`, `RcppExports.cpp`). Today `CMakeLists.txt` names them; the
   backend must read the same list (one definition, not two).
3. **A manifest inside the sdist**: source git SHA, `sha256` of each copied file, and the date.
   A CI check compares it to `../src` on the release commit, so a stale copy cannot be published.
   `sdist.use-gitignore` must be turned off (or `_core_src/**` listed in `sdist.include`) because the
   generated directory is git-ignored by design.
4. **A second compile path**: when `_core_src/` exists CMake builds from it, otherwise from `../src`.
   The sdist path is only exercised if something builds it, so the release gate must do
   `python -m build --sdist`, unpack in an empty directory *outside the repo*, build that, and run the
   suite (including the `-ffp-contract=off` log check, since the compile lines are the ones that
   matter). Without that gate the sdist path is untested code.
5. **The R package is unaffected** and must stay so: `^python$` is in `.Rbuildignore`, and `_core_src/`
   lives under `python/`.
6. **Licence/attribution**: the core is MIT, same as the package; the sdist's `LICENSE` and the
   manifest should say where the files came from.

**Revisit if** the R package's file layout changes, or if the core is ever published as its own
package (then both languages depend on it and the question disappears).

**What tests an sdist today:** nothing (there is none).
