# Deterministic bound study (binding vs R build)

`use` = max over entries of |py - R| / B_ij (B from `tests/bounds.py`). use <= 1 means the bound held on every entry of that cell; slack = 1/use. Entries examined: 1,255,500,000 (matrix entries, summed over cells x replicates x blocks counted once per row).

**Violations: 0 of 5040 (cell, replicate, kernel, block) rows.**

## Worst `use` per kernel and block (over every cell and replicate)

| kernel | block | max use | min slack | where (cell, N, p) |
|---|---|---|---|---|
| rbf | K | 0.503 | 1.99 | small_sigma unif(-2,2), N=300, p=7 |
| rbf | Kn | 0.519 | 1.93 | grid unif(-2,2), N=1000, p=7 |
| rbf | Os+1 | 0.502 | 1.99 | small_sigma unif(-2,2), N=300, p=7 |
| rbf | Os-1 | 0.502 | 1.99 | small_sigma unif(-2,2), N=300, p=7 |
| linear | K | 0.873 | 1.15 | grid unif(0,2), N=1000, p=4 |
| linear | Kn | 0.873 | 1.15 | grid unif(0,2), N=1000, p=4 |
| linear | Os+1 | 0 | inf | grid unif(-2,2), N=50, p=1 |
| linear | Os-1 | 0.582 | 1.72 | grid unif(0,2), N=1000, p=4 |
| poly2 | K | 0.637 | 1.57 | grid unif(0,2), N=1000, p=4 |
| poly2 | Kn | 0.559 | 1.79 | grid unif(-2,2), N=1000, p=4 |
| poly2 | Os+1 | 0.43 | 2.33 | unstd_x50 unif(-100,100), N=300, p=7 |
| poly2 | Os-1 | 0.331 | 3.02 | coef0=10 unif(-2,2), N=300, p=7 |
| poly3 | K | 0.526 | 1.9 | grid unif(0,2), N=1000, p=7 |
| poly3 | Kn | 0.473 | 2.12 | grid unif(-2,2), N=1000, p=4 |
| poly3 | Os+1 | 0.231 | 4.32 | grid unif(0,2), N=1000, p=4 |
| poly3 | Os-1 | 0.402 | 2.48 | poly_x30 unif(-30,30), N=300, p=7 |
| poly4 | K | 0.551 | 1.81 | grid unif(0,2), N=1000, p=4 |
| poly4 | Kn | 0.475 | 2.11 | grid unif(-2,2), N=1000, p=4 |
| poly4 | Os+1 | 0.355 | 2.82 | unstd_x50 unif(-100,100), N=300, p=7 |
| poly4 | Os-1 | 0.27 | 3.71 | coef0=10 unif(-2,2), N=300, p=7 |

## Grid cells only (the Phase-1 grid): max use by p

| kernel | p=1 | p=2 | p=4 | p=7 | p=14 | p=28 | p=56 | p=112 | p=224 |
|---|---|---|---|---|---|---|---|---|---|
| rbf | 0 | 0.293 | 0.476 | 0.485 | 0.325 | 0.258 | 0.183 | 0.125 | 0.0907 |
| linear | 0 | 0.567 | 0.873 | 0.564 | 0.4 | 0.276 | 0.163 | 0.116 | 0.0912 |
| poly2 | 0 | 0.287 | 0.637 | 0.577 | 0.338 | 0.238 | 0.156 | 0.117 | 0.0877 |
| poly3 | 0.2 | 0.194 | 0.501 | 0.526 | 0.308 | 0.249 | 0.157 | 0.113 | 0.0894 |
| poly4 | 0.166 | 0.324 | 0.551 | 0.525 | 0.321 | 0.248 | 0.155 | 0.115 | 0.0904 |

## rbf: the Phase-1 constant (max rel / (sqrt(p) u), claimed <= 6.5) per cell

| cell | N | p | sigma | max |z| | max rel / (sqrt(p) u) | use |
|---|---|---|---|---|---|---|
| small_sigma unif(-2,2) | 300 | 7 | 0.22 | 668 | 774 | 0.466 |
| unstd_x50 unif(-100,100) | 300 | 7 | 13.2 | 450 | 388 | 0.439 |
| small_sigma unif(-2,2) | 300 | 56 | 0.624 | 322 | 274 | 0.15 |
| unstd_x50 unif(-100,100) | 300 | 56 | 37.4 | 236 | 205 | 0.166 |
| grid unif(-2,2) | 1000 | 7 | 2.65 | 4.8 | 5.74 | 0.485 |
| grid unif(-2,2) | 300 | 4 | 2 | 5.4 | 4.95 | 0.361 |
| coef0=0 unif(-2,2) | 300 | 7 | 2.65 | 3.95 | 4.92 | 0.453 |
| grid unif(-2,2) | 1000 | 4 | 2 | 6.13 | 4.9 | 0.363 |
| grid unif(-2,2) | 100 | 4 | 2 | 4.53 | 4.8 | 0.391 |
| coef0=-1 unif(-2,2) | 300 | 7 | 2.65 | 4.45 | 4.77 | 0.471 |
| grid unif(-2,2) | 300 | 7 | 2.65 | 4.87 | 4.71 | 0.426 |
| grid unif(-2,2) | 100 | 7 | 2.65 | 3.96 | 4.62 | 0.397 |
| coef0=10 unif(-2,2) | 300 | 7 | 2.65 | 4.41 | 4.46 | 0.41 |
| grid unif(-2,2) | 1000 | 14 | 3.74 | 3.86 | 4.29 | 0.324 |

## Symmetric path: where the worst entries sit (max over every cell and replicate)

`cond` = |Omega_s| / kappa with kappa = (|K| + |K*|)/2: 1 means no cancellation, -> 0 means K and a K* nearly cancel. `|d|/kappa` is the ABSOLUTE error on the condition scale of the sum; plain relative error is |d|/|Omega_s| = (|d|/kappa)/cond.

| kernel | a | max use | max abs(d)/kappa | cond at that entry | max ulp | cond at the max-ulp entry | smallest cond anywhere |
|---|---|---|---|---|---|---|---|
| rbf | +1 | 0.502 | 1.99e-13 | 1 | 1,717 | 1 | 1 |
| rbf | -1 | 0.502 | 1.99e-13 | 1 | 67,108,864 | 1.06e-08 | 6.09e-09 |
| linear | +1 | 0 | 0 | 0 | 0 | 0 | 0 |
| linear | -1 | 0.582 | 2.24e-09 | 1 | 13,215,744 | 1 | 1 |
| poly2 | +1 | 0.43 | 9.93e-12 | 1 | 73,860 | 1 | 1 |
| poly2 | -1 | 0.331 | 1.89e-11 | 0.824 | 13,107,200 | 5.49e-06 | 0 |
| poly3 | +1 | 0.231 | 2.08e-11 | 1 | 171,186 | 1 | 0 |
| poly3 | -1 | 0.402 | 2.52e-11 | 0.942 | 18,874,368 | 8.91e-07 | 2.68e-07 |
| poly4 | +1 | 0.355 | 3.04e-11 | 1 | 186,963 | 1 | 1 |
| poly4 | -1 | 0.27 | 3.22e-11 | 0.982 | 13,107,200 | 1.1e-05 | 0 |

R's `sym_kernel_matrix()` equals `0.5 * (K + a * K*)` evaluated in numpy on R's own K, bit for bit: 840/840 (cell, kernel, a) cases.
