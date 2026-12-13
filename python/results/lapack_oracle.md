# netlib LAPACK oracle (development)

netlib 3.12.0 via ctypes (/usr/lib/x86_64-linux-gnu/lapack/liblapack.so.3.12.1), scipy 1.18.1.

* R's bordered-system solutions reproduced bit for bit by netlib dgesv: **14/14**; scipy (OpenBLAS) pivots equal netlib's: 14/14.
* Ensemble (240 bordered systems, n in 30..400, rho_y 1..1e4, gamma 1e-2..1e4, rbf/linear/poly2/poly3, sym and not): kappa_inf 9.9e+01..5.7e+09; scipy bit-equal to netlib in 0; vacuous bound 0.
* use = observed / declared bound: max **4.23e-04**, median 4.16e-06, violations **0**.
