# Task 2 sweep: prediction spread vs rho_y at fixed KKT tolerance

N=80, p=3, kernel=linear (RBF sigma=1.5), C=10.0, eps=5.0; 8 seeds per cell; Omega perturbed by (1 + 1e-12 z_ij) (symmetric z). `spread` = max_k |f - f'|/y_k between the two solves; `dist_opt` = max_k |f - f*|/y_k, f* from a tol=1e-10 solve on the same Omega; `opt_spread` = the same spread between the two tol=1e-10 solves (sensitivity of the OPTIMUM). `conv` = fraction of cells in which both solves converged; `KKT` = the larger Delta/tol_pair of the two (must be <= 1).


## tol = 0.001

| rho_y | conv | spread med | spread p90 | spread max | dMAPE med (pp) | dD/D med | subopt (D*-D)/D* med | dist_opt med | opt_spread max | KKT max | trajectory changed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1.5 | 0.88 | 3.44e-13 | 1.83e-03 | 2.08e-03 | 3.11e-12 | 8.0e-14 | 4.1e-05 | 1.33e-03 | 4.7e-04 | 7.67 | 2/8 |
| 10 | 0.00 | 5.13e-01 | 9.63e-01 | 1.20e+00 | 7.94e-01 | 2.6e-03 | 0.0e+00 | 0.00e+00 | 1.2e+00 | 494.71 | 0/8 |
| 100 | 0.00 | 1.37e+00 | 2.83e+00 | 2.96e+00 | 9.73e-01 | 3.0e-03 | 0.0e+00 | 0.00e+00 | 4.8e+00 | 2191.62 | 0/8 |
| 1000 | 0.00 | 5.56e+00 | 2.24e+01 | 2.41e+01 | 5.99e+00 | 7.3e-03 | 3.5e-03 | 0.00e+00 | 2.4e+01 | 6005.06 | 0/8 |
| 10000 | 0.00 | 8.39e+00 | 4.52e+01 | 5.98e+01 | 1.69e+01 | 7.3e-03 | 0.0e+00 | 0.00e+00 | 6.0e+01 | 10849.85 | 0/8 |

log-log slope of median spread vs rho_y over [10, 1000]: **0.52**

log-log slope of median spread vs rho_y over [10, 30000]: **0.42**
