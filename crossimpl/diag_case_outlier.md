# diag_case_outlier.py output (PSVR_STATUS.md section 24.9; descriptive, no model, no p-values)

Environments: 7 local (netlib; OpenBLAS 0.3.32 under R 4.5.2 with coretype Nehalem/Core2/Prescott/Sandybridge/Zen/Haswell; 1e6 cap, except netlib/Nehalem/Haswell from round 2) and 2 runner cells (EPYC 7763 / 9V74, Haswell and Nehalem coretype, run 49139999787, r_out.bin uploaded this time). Inputs sha 03983179 in all.

```
env netlib: layout verified against r_out.json; inputs_bin_sha 03983179; r_out sha 7d74f766
env ob-Nehalem: layout verified against r_out.json; inputs_bin_sha 03983179; r_out sha 4d09da52
env ob-Core2: layout verified against r_out.json; inputs_bin_sha 03983179; r_out sha 919b5bea
env ob-Prescott: layout verified against r_out.json; inputs_bin_sha 03983179; r_out sha 6f2ebc5c
env ob-Sandybridge: layout verified against r_out.json; inputs_bin_sha 03983179; r_out sha 3f8c201d
env ob-Zen: layout verified against r_out.json; inputs_bin_sha 03983179; r_out sha f6f4b41f
env ob-Haswell: layout verified against r_out.json; inputs_bin_sha 03983179; r_out sha f6f4b41f
env runner-Haswell: no r_out.json (layout derived, unchecked); inputs_bin_sha 03983179; r_out sha 4b339072
env runner-Nehalem: no r_out.json (layout derived, unchecked); inputs_bin_sha 03983179; r_out sha abbba2f9

RBF MAPE cases: 30;  converged on both sides in every env: 29  (dropped: ['mape-odd-rbf-rho4900-s1'])

Python SMO rerun reproduces iter_py in all 29/29 cases

=== static covariates: min/25/50/75/max over the 29 converged RBF cases; the focus case's value and rank (1 = smallest) among all 29 and among the 5 rho 4900 cases ===
covariate              all 29: min/q25/med/q75/max                        focus  rank/29 rho4900 values (focus marked *)
y_min                  0.01429/0.03162/0.1/0.3162/0.8165                0.01429        1   0.01429  0.01429  0.01429  *0.01429  0.01429
y_ratio12              0.5631/0.7916/0.8986/0.9469/0.9959                0.7916        7   0.5631  0.7916  0.5631  *0.7916  0.5631
yn_min                 0.01429/0.03162/0.189/0.3789/0.8545              0.01429        1   0.02569  0.01429  0.02569  *0.01429  0.02569
yn_over_floor          1/1/1.151/1.662/1.89                                   1        1   1.798  1  1.798  *1  1.798
yn_ratio12             0.4945/0.6408/0.9022/0.9939/1                          1       25   0.5104  1  0.5104  *1  0.5104
n_test_floor           0/0/0/1/5                                              5       28   0  5  0  *5  0
n_test_clipped         0/0/0/1/5                                              5       28   0  5  0  *5  0
depth_argmin_yn        -1.042/-0.7428/-0.4003/0.0955/0.5956              0.5956       28   -0.4003  0.5956  -0.4003  *0.5956  -0.4003
dist_argmin_yn         0.1868/0.4911/0.6041/0.8869/0.9888                0.8976       25   0.6041  0.8976  0.6041  *0.8976  0.6041
dist_median_test       0.2607/0.2974/0.3154/0.3726/0.3983                0.3154       16   0.2607  0.3154  0.2607  *0.3154  0.2607
ev_min                 5e-07/5.001e-07/5.004e-07/1.055e-06/1.478e-06   1.017e-06       20   5.002e-07  5e-07  1.123e-06  *1.017e-06  5.002e-07
kappa                  1.803e+07/2.068e+07/3.306e+07/6.643e+07/7.572e+07   3.609e+07       19   7.572e+07  7.319e+07  3.437e+07  *3.609e+07  1.936e+07
max_offdiag_corr       0.9891/0.9916/0.9973/0.9994/1                     0.9985       19   0.9994  0.9994  0.9961  *0.9985  0.9909
min_pair_dist_sigma    0.01765/0.05549/0.08809/0.1076/0.141             0.05422        4   0.08809  0.05422  0.08809  *0.05422  0.08809
iter_py                12/3.153e+04/5.787e+04/1.228e+05/4.989e+05     2.988e+05       28   5.699e+04  4.989e+05  3.153e+04  *2.988e+05  1.643e+05
n_bound                0/12/27/38/51                                         15       11   51  32  31  *15  46
n_free                 6/30/39/47/64                                         64       29   29  45  42  *64  30
n_sv                   6/65/73/76/80                                         79       28   80  77  73  *79  76
k2_fallbacks           0/73/328/838/5.645e+04                              5181       24   3.43e+04  8039  792  *5181  5469
fallback_rate          0/0.001232/0.01671/0.03329/0.9755                0.01734       16   0.6019  0.01611  0.02512  *0.01734  0.03329
  rho4900 order: ['mape-even-rbf-rho4900-s0', 'mape-even-rbf-rho4900-s1', 'mape-none-rbf-rho4900-s0', 'mape-none-rbf-rho4900-s1', 'mape-odd-rbf-rho4900-s0']

=== per (case, env): rows with iter_R != iter_py (diverged). d == 0 rows are excluded from the argmax analysis ===
env                        case                             d     use   by  kp    yn@kp  rk  min?   |df|@kp  dist  kf  min?  kf py a/a*   kf R a/a*
netlib                     mape-none-rbf-rho4900-s1     -2264   0.421 pred  14   0.0143   1  True   0.00429  0.74  24 False      0/free      0/free
netlib                     mape-even-rbf-rho100-s1        821  0.0909  fit  12   0.5980   9 False   0.00366  0.95  63 False      0/free      0/free
netlib                     mape-even-rbf-rho1000-s0     -7448   0.293 pred  37   0.0364   1  True   0.00344  0.69  11  True      free/0      free/0
netlib                     mape-even-rbf-rho4900-s0     -4806  0.0332  fit  20   0.0966   3 False    0.0021  0.78  57  True      0/free      0/free
ob-Nehalem                 mape-none-rbf-rho4900-s1     -2264   0.421 pred  14   0.0143   1  True   0.00429  0.74  24 False      0/free      0/free
ob-Nehalem                 mape-even-rbf-rho100-s1        821  0.0909  fit  12   0.5980   9 False   0.00366  0.95  63 False      0/free      0/free
ob-Nehalem                 mape-even-rbf-rho1000-s0     -7448   0.293 pred  37   0.0364   1  True   0.00344  0.69  11  True      free/0      free/0
ob-Nehalem                 mape-even-rbf-rho1000-s1       526  0.0679  fit  32   0.0316   1  True  0.000527  0.89  74 False      0/free      0/free
ob-Nehalem                 mape-even-rbf-rho4900-s0     -4806  0.0332  fit  20   0.0966   3 False    0.0021  0.78  57  True      0/free      0/free
ob-Core2                   mape-none-rbf-rho4900-s1     -2264   0.421 pred  14   0.0143   1  True   0.00429  0.74  24 False      0/free      0/free
ob-Core2                   mape-even-rbf-rho100-s1        821  0.0909  fit  12   0.5980   9 False   0.00366  0.95  63 False      0/free      0/free
ob-Core2                   mape-even-rbf-rho1000-s0     -7448   0.293 pred  37   0.0364   1  True   0.00344  0.69  11  True      free/0      free/0
ob-Core2                   mape-even-rbf-rho4900-s0     -4806  0.0332  fit  20   0.0966   3 False    0.0021  0.78  57  True      0/free      0/free
ob-Prescott                mape-none-rbf-rho4900-s1     -2264   0.421 pred  14   0.0143   1  True   0.00429  0.74  24 False      0/free      0/free
ob-Prescott                mape-even-rbf-rho100-s1        821  0.0909  fit  12   0.5980   9 False   0.00366  0.95  63 False      0/free      0/free
ob-Prescott                mape-even-rbf-rho1000-s0     -7448   0.293 pred  37   0.0364   1  True   0.00344  0.69  11  True      free/0      free/0
ob-Prescott                mape-even-rbf-rho4900-s0     -4806  0.0332  fit  20   0.0966   3 False    0.0021  0.78  57  True      0/free      0/free
ob-Sandybridge             mape-none-rbf-rho4900-s1     -2264   0.421 pred  14   0.0143   1  True   0.00429  0.74  24 False      0/free      0/free
ob-Sandybridge             mape-even-rbf-rho100-s1        821  0.0909  fit  12   0.5980   9 False   0.00366  0.95  63 False      0/free      0/free
ob-Sandybridge             mape-even-rbf-rho1000-s0     -7448   0.293 pred  37   0.0364   1  True   0.00344  0.69  11  True      free/0      free/0
ob-Sandybridge             mape-even-rbf-rho4900-s0     -4806  0.0332  fit  20   0.0966   3 False    0.0021  0.78  57  True      0/free      0/free
ob-Zen                     mape-even-rbf-rho100-s1        821  0.0909  fit  12   0.5980   9 False   0.00366  0.95  63 False      0/free      0/free
ob-Zen                     mape-even-rbf-rho1000-s0     -7448   0.293 pred  37   0.0364   1  True   0.00344  0.69  11  True      free/0      free/0
ob-Zen                     mape-even-rbf-rho4900-s0     -4925  0.0394 pred  38   0.0257   1  True  0.000723  0.60  79 False      0/free      0/free
ob-Zen                     mape-even-rbf-rho4900-s1     26468   0.112 pred  14   0.0143   1  True   0.00114  0.74  16 False      0/free      0/free
ob-Haswell                 mape-even-rbf-rho100-s1        821  0.0909  fit  12   0.5980   9 False   0.00366  0.95  63 False      0/free      0/free
ob-Haswell                 mape-even-rbf-rho1000-s0     -7448   0.293 pred  37   0.0364   1  True   0.00344  0.69  11  True      free/0      free/0
ob-Haswell                 mape-even-rbf-rho4900-s0     -4925  0.0394 pred  38   0.0257   1  True  0.000723  0.60  79 False      0/free      0/free
ob-Haswell                 mape-even-rbf-rho4900-s1     26468   0.112 pred  14   0.0143   1  True   0.00114  0.74  16 False      0/free      0/free
runner-Haswell             mape-none-rbf-rho100-s1      -1666   0.249 pred  23   0.1662   1  True   0.00423  0.52  39 False      0/free      0/free
runner-Haswell             mape-none-rbf-rho1000-s0      -644   0.225  fit  37   0.0364   1  True   0.00123  0.69  11  True      free/0      free/0
runner-Haswell             mape-none-rbf-rho4900-s1    -16361    1.18 pred  21   0.0143   1  True     0.012  0.83  24 False      0/free      0/free
runner-Haswell             mape-even-rbf-rho100-s1       -177   0.081  fit  15   0.1842   2 False  0.000411  0.81  63 False      0/free      0/free
runner-Haswell             mape-even-rbf-rho1000-s0     -5793   0.325 pred  37   0.0364   1  True   0.00382  0.69  41 False      0/free      0/free
runner-Haswell             mape-even-rbf-rho4900-s0      3435   0.108 pred  38   0.0257   1  True   0.00197  0.60  57  True      0/free      0/free
runner-Haswell             mape-even-rbf-rho4900-s1     85481   0.789 pred  21   0.0143   1  True   0.00805  0.83  16 False      0/free      0/free
runner-Nehalem             mape-none-rbf-rho100-s1      -1666   0.249 pred  23   0.1662   1  True   0.00423  0.52  39 False      0/free      0/free
runner-Nehalem             mape-none-rbf-rho1000-s0      2279   0.754 pred  37   0.0364   1  True   0.00886  0.69  72 False      free/0      free/0
runner-Nehalem             mape-none-rbf-rho4900-s1    -31922    4.32 pred  21   0.0143   1  True    0.0441  0.83  16 False      free/0      free/0
runner-Nehalem             mape-even-rbf-rho100-s1       -177   0.081  fit  15   0.1842   2 False  0.000411  0.81  63 False      0/free      0/free
runner-Nehalem             mape-even-rbf-rho1000-s0     -6328   0.252 pred  37   0.0364   1  True   0.00296  0.69  41 False      0/free      0/free
runner-Nehalem             mape-even-rbf-rho4900-s0      1976   0.108 pred  38   0.0257   1  True   0.00199  0.60  57  True      0/free      0/free
runner-Nehalem             mape-even-rbf-rho4900-s1     85481   0.789 pred  21   0.0143   1  True   0.00805  0.83  16 False      0/free      0/free

diverged rows with rho >= 100: 43;  use set by spread_pred: 27;  argmax test point is argmin(ynew) (incl. ties at the floor): 29;  argmax test point sits at the y floor: 12;  argmax train sample is argmin(y): 15
rho 4900 diverged rows: 20;  argmax test = argmin(ynew): 15;  argmax train = argmin(y): 7
  mape-even-rbf-rho4900-s0   rows  9  kp set [20, 38]  kf set [57, 79]  use median 0.0332  yn@kp median 0.0966  |df|@kp median 0.0021  maxabs|df| median 0.00215
  mape-even-rbf-rho4900-s1   rows  4  kp set [14, 21]  kf set [16]  use median 0.45  yn@kp median 0.0143  |df|@kp median 0.00459  maxabs|df| median 0.00508
  mape-none-rbf-rho4900-s1   rows  7  kp set [14, 21]  kf set [16, 24]  use median 0.421  yn@kp median 0.0143  |df|@kp median 0.00429  maxabs|df| median 0.00429

decomposition at rho 4900 (medians over diverged rows in these envs): spread_pred = |df|@kp / yn@kp
  focus   n= 7  spread_pred 0.3006  |df|@kp 0.004295  yn@kp 0.01429  max|df| 0.004295
  others  n=13  spread_pred 0.02815  |df|@kp 0.002098  yn@kp 0.02569  max|df| 0.002151
  ratio of medians: spread 10.7 = |df| factor 2.05 x 1/yn factor 1.8  (product of the two medians' ratios 3.68; medians do not multiply exactly)
  log shares: |df| 0.30, 1/yn 0.25

diverged rows by DATA (rho 4900), medians; n_test_floor = test points clipped to the y floor 1/sqrt(rho):
  seed 0: n_test_floor 0  rows 9  cases ['mape-even-rbf-rho4900-s0']
          use median 0.0332 (min 0.0332, max 0.108);  yn@kp median 0.0966;  |df|@kp median 0.0021;  argmax test at the floor: 0/9
  seed 1: n_test_floor 5  rows 11  cases ['mape-even-rbf-rho4900-s1', 'mape-none-rbf-rho4900-s1']
          use median 0.421 (min 0.112, max 4.32);  yn@kp median 0.0143;  |df|@kp median 0.00429;  argmax test at the floor: 11/11

cases with n_test_floor > 0 (of the 29), and their diverged rows' use (any rho):
  mape-none-rbf-rho10-s1     rho 10      n_test_floor 3  diverged rows 0  use []
  mape-none-rbf-rho1000-s1   rho 1000    n_test_floor 1  diverged rows 0  use []
  mape-none-rbf-rho4900-s1   rho 4900    n_test_floor 5  diverged rows 7  use [0.421, 0.421, 0.421, 0.421, 0.421, 1.179, 4.322]
  mape-even-rbf-rho10-s1     rho 10      n_test_floor 3  diverged rows 0  use []
  mape-even-rbf-rho1000-s1   rho 1000    n_test_floor 1  diverged rows 1  use [0.068]
  mape-even-rbf-rho4900-s1   rho 4900    n_test_floor 5  diverged rows 4  use [0.112, 0.112, 0.789, 0.789]
  mape-odd-rbf-rho10-s1      rho 10      n_test_floor 3  diverged rows 0  use []
  mape-odd-rbf-rho1000-s1    rho 1000    n_test_floor 1  diverged rows 0  use []
diverged rows rho >= 100: with floor-clipped test points n=12 median use 0.421 max 4.32;  without n=31 median 0.0909 max 0.754

focus case, per env: kp, kf, d
  netlib                     d   -2264 use 0.421 by pred  kp 14 (yn 0.01429, rank 1)  kf 24 (y 0.02235) kf py ('0', 'free') R ('0', 'free')
  ob-Nehalem                 d   -2264 use 0.421 by pred  kp 14 (yn 0.01429, rank 1)  kf 24 (y 0.02235) kf py ('0', 'free') R ('0', 'free')
  ob-Core2                   d   -2264 use 0.421 by pred  kp 14 (yn 0.01429, rank 1)  kf 24 (y 0.02235) kf py ('0', 'free') R ('0', 'free')
  ob-Prescott                d   -2264 use 0.421 by pred  kp 14 (yn 0.01429, rank 1)  kf 24 (y 0.02235) kf py ('0', 'free') R ('0', 'free')
  ob-Sandybridge             d   -2264 use 0.421 by pred  kp 14 (yn 0.01429, rank 1)  kf 24 (y 0.02235) kf py ('0', 'free') R ('0', 'free')
  runner-Haswell             d  -16361 use 1.179 by pred  kp 21 (yn 0.01429, rank 1)  kf 24 (y 0.02235) kf py ('0', 'free') R ('0', 'free')
  runner-Nehalem             d  -31922 use 4.322 by pred  kp 21 (yn 0.01429, rank 1)  kf 16 (y 0.02041) kf py ('free', '0') R ('free', '0')
focus: argmin(ynew) index 10

focus case, all envs incl. d == 0 (for reference; argmax of a d == 0 row is arithmetic noise):
  netlib                     iter R/py 296572/298836  spread_pred 0.301  use 0.421
  ob-Nehalem                 iter R/py 296572/298836  spread_pred 0.301  use 0.421
  ob-Core2                   iter R/py 296572/298836  spread_pred 0.301  use 0.421
  ob-Prescott                iter R/py 296572/298836  spread_pred 0.301  use 0.421
  ob-Sandybridge             iter R/py 296572/298836  spread_pred 0.301  use 0.421
  ob-Zen                     iter R/py 298836/298836  spread_pred 2.99e-09  use 4.188e-09
  ob-Haswell                 iter R/py 298836/298836  spread_pred 2.99e-09  use 4.188e-09
  runner-Haswell             iter R/py 282475/298836  spread_pred 0.842  use 1.179
  runner-Nehalem             iter R/py 266914/298836  spread_pred 3.09  use 4.322
```
