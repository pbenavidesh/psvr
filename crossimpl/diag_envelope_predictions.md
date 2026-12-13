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
