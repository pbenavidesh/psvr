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
