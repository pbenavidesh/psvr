## Task 2: log(spread_pred) ~ a + b log(rho_y) + c log(1+|iter_R - iter_py|)

Environments (distinct inputs sha, r_out sha): 9

- `03983179`/`7d74f766` <- local-head-Nehalem
- `03983179`/`f6f4b41f` <- local-openblas-head-Haswell-repeat
- `03983179`/`4d09da52` <- local-openblas-head-Nehalem
- `3a1b933e`/`2e124e7b` <- local-pre-regen-Nehalem
- `03983179`/`4b339072` <- runner-head-Haswell
- `03983179`/`abbba2f9` <- runner-head-Nehalem
- `3a1b933e`/`78d84bc5` <- runner-pre-regen-Haswell
- `3a1b933e`/`decadd6f` <- runner-pre-regen-Nehalem
- `3a1b933e`/`a59b8004` <- runner-pre-regen-unset

### Sample A (primary): RBF, converged on both sides

rows 261 (29 cases x environments); spread == 0: 3 dropped; d == 0: 205 rows, d != 0: 56 rows (11 distinct cases have d != 0 in at least one environment)

| rho_y | rows | d=0 | d!=0 | median spread (d=0) | median spread (d!=0) | max spread (d=0) |
|---|---|---|---|---|---|---|
| 1.5 | 54 | 54 | 0 | 7.75e-16 | - | 2.15e-11 |
| 10 | 54 | 54 | 0 | 7.69e-12 | - | 4.07e-11 |
| 100 | 54 | 43 | 11 | 2.53e-11 | 8.09e-03 | 3.06e-10 |
| 1000 | 54 | 38 | 16 | 9.60e-11 | 7.34e-02 | 6.31e-10 |
| 4900 | 45 | 16 | 29 | 2.66e-09 | 1.25e-01 | 9.62e-09 |

**zeros dropped** (n = 258 rows, 29 clusters)

- M1: a = -30.248 [-33.065, -27.164]; b(log rho) = +1.205 [+0.677, +1.696]; c(log(1+|d|)) = +2.295 [+1.943, +2.695]   (bootstrap ok 5000/5000)
- M1 R^2(rho, d) = 0.906; R^2 rho alone 0.524, d alone 0.826; LMG share of the explained variance: log(rho) 33.3%, log(1+|d|) 66.7%
- M3 (+ step d!=0): a = -30.504 [-33.233, -27.507]; b(log rho) = +1.225 [+0.711, +1.698]; c(log(1+|d|)) = -0.026 [-0.680, +0.505]; step(d!=0) = +19.009 [+14.930, +23.369]
- M4 (signed d): a = -32.552 [-35.402, -29.419]; b(log rho) = +2.592 [+1.805, +3.281]; c(signed) = -0.183 [-0.842, +0.527]
- M2 (d != 0 only; n = 56, 11 clusters): a = -9.638 [-13.235, -4.016]; b(log rho) = +0.571 [-0.017, +1.013]; c(log(1+|d|)) = +0.344 [-0.006, +0.750]; R^2 0.545; LMG log(rho) 60.4%, log(1+|d|) 39.6%
- rho among d != 0 rows: {100.0: 11, 1000.0: 16, 4900.0: 29}
- corr(log rho, log(1+|d|)) among d != 0: +0.57

**zeros floored at 1e-16** (n = 261 rows, 29 clusters)

- M1: a = -30.507 [-33.334, -27.368]; b(log rho) = +1.248 [+0.712, +1.737]; c(log(1+|d|)) = +2.287 [+1.936, +2.693]   (bootstrap ok 5000/5000)
- M1 R^2(rho, d) = 0.904; R^2 rho alone 0.533, d alone 0.818; LMG share of the explained variance: log(rho) 34.2%, log(1+|d|) 65.8%
- M3 (+ step d!=0): a = -30.756 [-33.433, -27.568]; b(log rho) = +1.267 [+0.723, +1.743]; c(log(1+|d|)) = -0.049 [-0.721, +0.515]; step(d!=0) = +19.142 [+14.884, +23.278]
- M4 (signed d): a = -32.742 [-35.494, -29.547]; b(log rho) = +2.621 [+1.815, +3.287]; c(signed) = -0.183 [-0.811, +0.559]
- M2 (d != 0 only; n = 56, 11 clusters): a = -9.638 [-13.115, -3.997]; b(log rho) = +0.571 [-0.021, +1.006]; c(log(1+|d|)) = +0.344 [+0.029, +0.738]; R^2 0.545; LMG log(rho) 60.4%, log(1+|d|) 39.6%
- rho among d != 0 rows: {100.0: 11, 1000.0: 16, 4900.0: 29}
- corr(log rho, log(1+|d|)) among d != 0: +0.57

### Sample B: all converged MAPE (the brief's 47), kernel dummies

rows 423 (47 cases x environments); spread == 0: 75 dropped; d == 0: 367 rows, d != 0: 56 rows (11 distinct cases have d != 0 in at least one environment)

| rho_y | rows | d=0 | d!=0 | median spread (d=0) | median spread (d!=0) | max spread (d=0) |
|---|---|---|---|---|---|---|
| 1.5 | 144 | 144 | 0 | 6.94e-16 | - | 4.81e-02 |
| 10 | 72 | 72 | 0 | 6.75e-12 | - | 4.07e-11 |
| 100 | 72 | 61 | 11 | 1.28e-11 | 8.09e-03 | 3.06e-10 |
| 1000 | 72 | 56 | 16 | 6.48e-11 | 7.34e-02 | 6.31e-10 |
| 4900 | 63 | 34 | 29 | 4.86e-16 | 1.25e-01 | 9.62e-09 |

**zeros dropped** (n = 348 rows, 43 clusters)

- M1: a = -29.308 [-32.129, -26.462]; b(log rho) = +0.948 [+0.490, +1.448]; c(log(1+|d|)) = +2.414 [+2.076, +2.798]; kernel=linear = -7.521 [-10.338, -4.460]; kernel=polynomial = +10.756 [-7.728, +26.615]   (bootstrap ok 4924/5000)
- M1 R^2(rho, d) = 0.602; R^2 rho alone 0.303, d alone 0.572; LMG share of the explained variance: log(rho) 27.6%, log(1+|d|) 72.4%
- M3 (+ step d!=0): a = -29.546 [-32.286, -26.831]; b(log rho) = +0.964 [+0.526, +1.459]; c(log(1+|d|)) = +0.122 [-0.481, +0.638]; step(d!=0) = +18.792 [+15.174, +22.615]; kernel=linear = -7.311 [-10.045, -4.446]; kernel=polynomial = +10.987 [-7.519, +26.748]
- M4 (signed d): a = -30.688 [-34.001, -27.118]; b(log rho) = +2.172 [+1.372, +2.934]; c(signed) = -0.208 [-0.918, +0.578]; kernel=linear = -8.317 [-13.724, -3.588]; kernel=polynomial = +11.640 [-6.946, +27.494]
- M2 (d != 0 only; n = 56, 11 clusters): a = -9.638 [-13.281, -3.706]; b(log rho) = +0.571 [-0.018, +1.024]; c(log(1+|d|)) = +0.344 [-0.016, +0.746]; R^2 0.545; LMG log(rho) 60.4%, log(1+|d|) 39.6%
- rho among d != 0 rows: {100.0: 11, 1000.0: 16, 4900.0: 29}
- corr(log rho, log(1+|d|)) among d != 0: +0.57

**zeros floored at 1e-16** (n = 423 rows, 47 clusters)

- M1: a = -28.327 [-31.061, -25.619]; b(log rho) = +0.645 [+0.249, +1.124]; c(log(1+|d|)) = +2.570 [+2.240, +2.942]; kernel=linear = -9.915 [-11.922, -7.407]; kernel=polynomial = +8.342 [-8.794, +25.596]   (bootstrap ok 4922/5000)
- M1 R^2(rho, d) = 0.560; R^2 rho alone 0.167, d alone 0.555; LMG share of the explained variance: log(rho) 15.3%, log(1+|d|) 84.7%
- M3 (+ step d!=0): a = -28.541 [-31.236, -25.807]; b(log rho) = +0.656 [+0.261, +1.124]; c(log(1+|d|)) = +0.296 [-0.225, +0.783]; step(d!=0) = +18.663 [+15.206, +22.364]; kernel=linear = -9.736 [-11.728, -7.359]; kernel=polynomial = +8.551 [-8.715, +25.928]
- M4 (signed d): a = -28.409 [-32.022, -24.796]; b(log rho) = +1.635 [+0.893, +2.429]; c(signed) = -0.240 [-1.030, +0.558]; kernel=linear = -13.158 [-17.051, -8.627]; kernel=polynomial = +8.022 [-9.311, +25.656]
- M2 (d != 0 only; n = 56, 11 clusters): a = -9.638 [-13.166, -3.972]; b(log rho) = +0.571 [-0.009, +1.049]; c(log(1+|d|)) = +0.344 [-0.005, +0.729]; R^2 0.545; LMG log(rho) 60.4%, log(1+|d|) 39.6%
- rho among d != 0 rows: {100.0: 11, 1000.0: 16, 4900.0: 29}
- corr(log rho, log(1+|d|)) among d != 0: +0.57

### The failing case across environments

| environment | iter_R | iter_py | d | spread_pred | use |
|---|---|---|---|---|---|
| 03983179/7d74f766 (local-head-Nehalem) | 296572 | 298836 | -2264 | 3.006e-01 | 0.421 |
| 03983179/f6f4b41f (local-openblas-head-Haswell-repeat) | 298836 | 298836 | 0 | 2.990e-09 | 4.188e-09 |
| 03983179/4d09da52 (local-openblas-head-Nehalem) | 296572 | 298836 | -2264 | 3.006e-01 | 0.421 |
| 3a1b933e/2e124e7b (local-pre-regen-Nehalem) | 293190 | 298836 | -5646 | 3.915e-01 | 0.5483 |
| 03983179/4b339072 (runner-head-Haswell) | 282475 | 298836 | -16361 | 8.419e-01 | 1.179 |
| 03983179/abbba2f9 (runner-head-Nehalem) | 266914 | 298836 | -31922 | 3.086e+00 | 4.322 |
| 3a1b933e/78d84bc5 (runner-pre-regen-Haswell) | 305440 | 298836 | 6604 | 9.598e-01 | 1.344 |
| 3a1b933e/decadd6f (runner-pre-regen-Nehalem) | 296984 | 298836 | -1852 | 2.050e+00 | 2.872 |
| 3a1b933e/a59b8004 (runner-pre-regen-unset) | 300817 | 298836 | 1981 | 1.402e+00 | 1.963 |

## Task 3: exponent of rho_y in the calibration data (rho >= 3: 324 cells)

max spread/(tol sqrt(rho)) over the 324 cells = 10.1740 (rho 300, tol 0.0001, seed 4); zeros: 0; changed trajectory: 150/324

- unconditional, all cells: n = 324; slope of log(spread/tol) on log(rho) = +0.829 [+0.554, +1.107] -> 0.5 OUTSIDE
- trajectory-changed cells only: n = 150; slope of log(spread/tol) on log(rho) = +0.601 [+0.560, +0.641] -> 0.5 OUTSIDE
- changed only, tol = 0.01: n = 13; slope of log(spread/tol) on log(rho) = +0.523 [+0.223, +0.782] -> 0.5 INSIDE
- changed only, tol = 0.001: n = 53; slope of log(spread/tol) on log(rho) = +0.568 [+0.506, +0.629] -> 0.5 OUTSIDE
- changed only, tol = 0.0001: n = 84; slope of log(spread/tol) on log(rho) = +0.636 [+0.592, +0.678] -> 0.5 OUTSIDE
- changed only, free tol exponent: a = -0.362 [-1.010, +0.265]; rho = +0.606 [+0.568, +0.647]; tol = +0.943 [+0.868, +1.014]
- slope of per-rho max of spread/tol over 9 rho levels: +0.684 [+0.629, +0.740] (stratified seed bootstrap)

| rho_y | max spread/(tol sqrt rho) | median of that ratio, changed cells | n changed / n |
|---|---|---|---|
| 3 | 1.67 | 0.67 | 8/36 |
| 10 | 1.92 | 1.08 | 18/36 |
| 30 | 5.09 | 1.75 | 15/36 |
| 100 | 5.61 | 2.27 | 16/36 |
| 300 | 10.17 | 4.04 | 16/36 |
| 1000 | 7.17 | 2.53 | 22/36 |
| 3000 | 8.54 | 3.32 | 17/36 |
| 10000 | 9.71 | 2.78 | 17/36 |
| 30000 | 8.71 | 2.56 | 21/36 |

Failing case (rho_y 4900, tol 1e-3): spread/(tol sqrt rho) = spread_pred / 0.07 -> see Task 2 table (spread_pred column); envelope constant 10.2 => ratio 10.2.

## Post-hoc (not pre-registered): is there a dose-response WITHIN a problem, and how unusual is the failing case?

- case fixed effects, d != 0 rows of cases seen diverged in >= 2 environments (10 cases, 55 rows): c_within = +0.126 [-0.345, +0.580] (cluster bootstrap over cases)
- failing case, 8 diverged environments: |d| = [1852, 1981, 2264, 2264, 5646, 6604, 16361, 31922]; spread = [2.05, 1.4, 0.301, 0.301, 0.391, 0.96, 0.842, 3.09]; Spearman(|d|, spread) = +0.12; concordant pairs 15/28

| rho_y | diverged rows | cases | median use | max use | rows with use > 1 |
|---|---|---|---|---|---|
| 100 | 11 | 2 | 0.081 | 0.249 | 0 |
| 1000 | 16 | 4 | 0.238 | 0.754 | 0 |
| 4900 | 29 | 5 | 0.179 | 4.322 | 5 |

Diverged rho 4900 rows, by case (use per environment):
  mape-even-rbf-rho4900-s0: 0.179, 0.179, 0.179, 0.108, 0.108, 0.0332, 0.0332, 0.0394, 0.0453
  mape-even-rbf-rho4900-s1: 0.112, 0.584, 0.175, 0.175, 0.175, 0.789, 0.789
  mape-none-rbf-rho4900-s0: 0.276, 0.276
  mape-none-rbf-rho4900-s1: 2.87, 1.96, 0.421, 0.421, 0.548, 1.34, 1.18, 4.32
  mape-odd-rbf-rho4900-s0: 0.0402, 0.0402, 0.0402

- d == 0 mode alone (n = 202): slope of log(spread) on log(rho) = +1.263 [+0.716, +1.737]

### Magnitudes the exponent would have to cover (arithmetic on measured values, not a bound)

- netlib draw: spread 0.301 -> spread/(tol sqrt rho) = 4.29 = 0.42 x the calibration maximum 10.174
- runner Haswell: spread 0.842 -> spread/(tol sqrt rho) = 12.03 = 1.18 x the calibration maximum 10.174
- runner Nehalem: spread 3.086 -> spread/(tol sqrt rho) = 44.09 = 4.33 x the calibration maximum 10.174
- (4900/300)^(0.60-0.50) = 1.32, (4900/300)^(0.68-0.50) = 1.65 (rho 300 is where the calibration maximum sits)
