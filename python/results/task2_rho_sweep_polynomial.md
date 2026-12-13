# Task 2 sweep: prediction spread vs rho_y at fixed KKT tolerance

N=80, p=3, kernel=polynomial (RBF sigma=1.5), C=10.0, eps=5.0; 8 seeds per cell; Omega perturbed by (1 + 1e-12 z_ij) (symmetric z). `spread` = max_k |f - f'|/y_k between the two solves; `dist_opt` = max_k |f - f*|/y_k, f* from a tol=1e-10 solve on the same Omega; `opt_spread` = the same spread between the two tol=1e-10 solves (sensitivity of the OPTIMUM). `conv` = fraction of cells in which both solves converged; `KKT` = the larger Delta/tol_pair of the two (must be <= 1).


## tol = 0.001

| rho_y | conv | spread med | spread p90 | spread max | dMAPE med (pp) | dD/D med | subopt (D*-D)/D* med | dist_opt med | opt_spread max | KKT max | trajectory changed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1.5 | 1.00 | 8.94e-13 | 2.41e-12 | 2.85e-12 | 2.45e-12 | 1.9e-14 | 5.8e-05 | 1.83e-03 | 1.6e-12 | 0.97 | 0/8 |
| 10 | 0.00 | 6.24e-01 | 1.07e+00 | 1.15e+00 | 1.50e+00 | 2.6e-03 | 1.6e-03 | 0.00e+00 | 1.1e+00 | 661.57 | 0/8 |
| 100 | 0.00 | 5.37e+00 | 9.50e+00 | 1.03e+01 | 9.26e+00 | 4.5e-03 | 0.0e+00 | 0.00e+00 | 1.0e+01 | 2272.89 | 0/8 |
| 1000 | 0.00 | 5.78e+00 | 1.77e+01 | 2.20e+01 | 1.15e+01 | 2.4e-02 | 8.4e-03 | 0.00e+00 | 2.2e+01 | 4963.79 | 0/8 |
| 10000 | 0.00 | 1.22e+01 | 1.22e+02 | 1.42e+02 | 2.15e+01 | 1.1e-02 | 0.0e+00 | 0.00e+00 | 1.4e+02 | 7952.14 | 0/8 |

log-log slope of median spread vs rho_y over [10, 1000]: **0.48**

log-log slope of median spread vs rho_y over [10, 30000]: **0.39**
