# Phase 2 constraints imposed by Phase 1

Not a design. These are the facts about the Phase-1 binding that the Phase-2
estimator must be built around, so that no blocker is discovered late. Target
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
  that tolerance, and starts projected by `psvr_cv()` have not been run
  through it yet (only the one `m1_rbf_warm` fixture has).
- **Outputs are fresh arrays.** `alpha`/`alpha_star` are length-N float64 in
  *training-row order*; kernel outputs are F-ordered.
- **GIL is released** around the kernels and `smo_fit`. Inputs are not
  snapshotted: mutating an argument from another thread mid-call is a race.

## Where Omega is prepared: not here

`smo_fit` takes an Omega that is already final. Phase 1 deliberately ports none
of the R-side preparation, so Phase 2 must port, in this order, from
`R/mape_svr.R` and `R/mape_sym_svr.R`:

1. kernel matrix (`kernel_*`), and for the symmetric models
   `Omega_s = 0.5 * (K(X,X) + a * K(X,-X))` assembled by the caller (the
   binding does not expose `sym_kernel_matrix`; the Phase-1 tests do it in
   numpy and match R's `sym_kernel_matrix()` — see `PHASE1_DRIFT.md`);
2. diagonal jitter: `+1e-6` (Model 1) / `+0.5e-6` (Model 2, after the 0.5);
3. adaptive spectral shift (Algorithm 2, `.adaptive_spectral_shift`) for
   Model 2;
4. warm-start projection (Algorithm 1, `.warm_start_init`) — `alpha_init` /
   `alpha_star_init` must arrive **already projected**; an infeasible start is
   rejected, not repaired.

What the fixtures let Phase 2 verify, and what they do not:

- **Exactly (byte for byte):** steps 2 and 3, *starting from R's own kernel*.
  Each solver case stores `Omega_raw` (R's kernel or `Omega_s`, before jitter
  and shift), the jitter, and the spectral-shift outcome, and
  `test_preparation_recipe_from_raw_kernel` shows `Omega == Omega_raw + jitter
  (+ mu)` identically in all 17 cases.
- **Not byte for byte: step 1.** A Python-built kernel is only ~59% bit-equal
  to R's at p=7 (it falls with p; `PHASE1_DRIFT.md`), so a Phase-2 Omega cannot
  match R's prepared Omega byte for byte. Test kernels to the condition-scaled
  bound, and test steps 2-3 from `Omega_raw` so the two error sources stay
  separate.
- **Algorithm 2 (spectral shift) has exactly one firing fixture:**
  `m2_odd_poly2neg` (odd symmetry, degree-2 poly with `coef0 = -1`, which makes
  `Omega_s` negative semidefinite; lambda_min_hat = -209.1). The other six
  symmetric cases took the `no_shift` branch (RBF and even/odd poly with
  `coef0 >= 0` are PSD), so a port of the no-shift branch has six references
  and the shift branch has one. R's power iteration uses `%*%` (BLAS), so `mu`
  should be compared to a tolerance, not bitwise.
- **Algorithm 1 (projection)** has one fixture (`m1_rbf_warm`, which stores the
  already-projected vectors R passed to the core) and no pre-projection input
  is stored. Add one to the fixtures before porting `.warm_start_init`.

Models 3/4 (LS-SVR) do not touch the binding (scipy direct, per the decision).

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

## Floors

Declared: **Python >= 3.11, numpy >= 1.26** (build: scikit-build-core >= 0.10,
pybind11 >= 2.13, CMake >= 3.18).

- *Tested:* Python 3.13 with numpy 2.5.5 / pybind11 3.1.0 / scikit-build-core
  1.2.0 (development venv) **and** Python 3.11.18 with numpy 1.26.4 / pybind11
  2.13.0 / scikit-build-core 0.10.0 / pytest 8.0.0 (floor env): both build and
  pass the full suite. Python 3.12, 3.14 and numpy 2.0–2.4 are untested.
- *Why these numbers:* policy = the oldest CPython still receiving upstream
  security fixes at the time of writing (2026-12: 3.10 reached end of life in
  2026-10, so 3.11), and the oldest numpy that has wheels for every Python in
  the supported range up to 3.12 (1.26). SPEC 0 would set a higher floor; the
  binding uses only the basic ndarray API (no numpy headers at build time, no
  C-API ABI coupling), so the lower floor costs nothing today. **Phase 2 will
  likely raise the numpy floor** to whatever the pinned scikit-learn requires.
- Not covered: 32-bit x86 (x87 evaluation would void the determinism
  contract and the build does not add `-msse2 -mfpmath=sse`), MSVC
  (`/fp:precise` is set but unverified), clang, macOS, Windows, arm64.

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

**What the Phase-1 sdist test covers today:** `tests/test_layout.py` checks the source-tree layout
only; nothing tests an sdist (there is none).
