# Gate predictions — written BEFORE the gate is run (2026-12-13)
Baseline in this session (HEAD = 50dadca, psvr 0.1.0, Linux x86_64 i7-13700H, netlib BLAS 3.12.1, R 4.5.2):
probe1.R, seed 2026, N=300, warm_start=TRUE, bk4=TRUE, 10 folds -> per-fold 2270 2316 2306 2208 2182 2229 1983 2422 1913 2374, sum 22203, all converged.
(This is the in-session baseline; status-file figures such as 22173 are NOT baselines.)

## Anchor gates (seed 2026, N=300, RBF sigma=1, C=10, eps=5; 4 cells warm{F,T} x bk4{F,T})
G-A0  HEAD rerun reproduces probe1 exactly (per-fold, B3 cell). Predict: IDENTICAL (iteration counts deterministic given problem+arithmetic).
G-A1  Cold cells (warm=FALSE, both bk4) under 1d76e9d vs HEAD: predict IDENTICAL per fold (the src/ changes in between are non-finite guards / accum_t / header; status 21.x says corpus bit-identical).
G-A2  Warm cells under 1d76e9d vs HEAD: predict IDENTICAL per fold (R/psvr_cv.R and smo_solve.R changed by 89+8 lines; I have not read them; if they differ this is a surprise worth reporting).
G-A3  9008 vs HEAD, cold cells: predict IDENTICAL per fold.
G-A4  9008 vs HEAD, warm cells: predict DIFFERENT in folds 2..10 and IDENTICAL in fold 1 (9008 predates the exact-projection fix ab155fe/1d76e9d, so every warm fold i>=2 starts from a different point). Direction not predicted.

## ANCHOR RESULTS (run after the predictions above; anchor-{head,1d76e9d,9008}.rds)
G-A0 CONFIRMED (HEAD rerun identical). G-A1 CONFIRMED. G-A2 CONFIRMED (1d76e9d == HEAD in all 40 folds).
G-A3 CONFIRMED (9008 cold == HEAD, 20/20 folds).
G-A4 PARTLY WRONG: 9008 warm differs from HEAD in 17 of 18 warm folds (2..10 x 2 bk4 settings); fold 7 of warm+bk4 is identical (1983). Fold 1 identical in both cells, as predicted.
Sums (seed 2026, N=300): HEAD B0 43462 B1 39702 B2 23363 B3 22203 ; 9008 B1 37961, B3 25595 (cold cells identical).

## PILOT (10 seeds 2026..2035, N=300, iteration pass; written before running)
Seed-2026 local baseline, warm/cold over folds 2..10: bk4=OFF 35450/39210 = 0.904 ; bk4=ON 19933/21093 = 0.945 (from anchor-head.rds).
P-1  Pilot mean warm/cold ratio (folds 2-10): bk4=OFF about 0.90 (range of per-seed values 0.80-1.05); bk4=ON about 0.95 (0.85-1.10).
P-2  Pilot sample SD of the ratio: bk4=OFF about 0.06, bk4=ON about 0.07 (interval 0.03-0.12 for either). Derived S for half-width 0.04 therefore about 8-30; I expect <= 30.
P-3  Every reference solve (tol 1e-10, N=300) converges: 3000/3000 (100 refs). All cells at tol 1e-3 converge: 400/400 folds.
P-4  Seed 2026 inside the pilot reproduces anchor-head.rds per-fold iteration counts exactly in the 4 cells at tol 1e-3.
P-5  Runtime of the 10-seed N=300 iter pass with 10 cores: under 3 minutes.

## PILOT RESULTS N=300 (10 seeds)
P-1 PARTLY WRONG: mean warm/cold (folds 2-10) 0.867 (bk4 off; predicted ~0.90, per-seed range 0.814-0.932 inside predicted range) and 0.905 (bk4 on; predicted ~0.95: MISSED by 0.045).
    Seed 2026 (the published draw) is the MAXIMUM of the 10 per-seed ratios in the bk4-on cell (0.945) and the 3rd highest in bk4-off.
P-2 WRONG: SD 0.0364 (bk4 off; predicted ~0.06) and 0.0204 (bk4 on; predicted ~0.07, below my own stated floor of 0.03). Chaos is smaller in aggregate over nine folds than the 4-fold §21.1(5) range suggested.
P-3 CONFIRMED: 100/100 references converged; 400/400 cell-folds converged at tol 1e-3; ALL tolerances converged.
P-4 CONFIRMED: seed 2026 reproduces anchor-head.rds in all four cells.
P-5 CONFIRMED: 5.2 s wall (10 cores).

## PILOT N=1000 (10 seeds 2026..2035; iteration pass; written before running)
Q-1  SD of warm/cold (folds 2-10) at N=1000: of the same order as N=300, 0.015-0.05 for both bk4 settings. Mean warm/cold below 1 (published 10-fold B1/B0 = 0.834, B3/B2 = 0.968 at seed 2026).
Q-2  All tol-1e-10 references converge at N=1000 (rho_y up to ~1.6e4; 18.2 saw 4/360 non-converged at N=80 and rho >= 3e3): predict at least 1 of 100 does NOT converge.
Q-3  Runtime of the iter pass at N=1000 with 10 cores: 5-30 min.

## INSTRUMENT B validity gates (written before running)
Scratch core = src-head/src with ONE patch to core_smo_solve.cpp: PSVR_TOLRULE {max|uniform|min} at the tol_pair site, PSVR_FREEZERULE {asym|uniform} at the n_freeze_*_per site; unset env == shipped. (diff saved as scratch_core.diff)
B-G1 (python scratch build, harness python/scripts/task2_rho_sweep.py logic, env UNSET): reproduces python/results/task2_rho_sweep.json it1/it2 in 240/240 cells for tol in {1e-3,1e-4} (rho 1.5..3e4 x 12 seeds), i.e. also 360/360 including tol 1e-2. Predict: 360/360 identical iteration counts, since the scratch compiles the same HEAD core with the same flags on the same machine that produced the JSON (assuming that machine was this one; if the committed JSON was produced elsewhere, a mismatch is a platform finding).
B-G2 (explicit PSVR_TOLRULE=max, PSVR_FREEZERULE=asym): identical to env-unset, 360/360.
B-G3 (R scratch install, env unset): per-fold iterations of psvr_cv on seed 2026 N=300, 4 cells, identical to anchor-head.rds (the HEAD build): 40/40 folds.
B-G4 (R scratch, PSVR_TOLRULE=uniform or min, or PSVR_FREEZERULE=uniform): MUST differ from shipped in iteration counts on at least some cells (switch is live; a switch that changes nothing is not an instrument). Predict: min and uniform change iterations in >= 90% of rho>=10 cells; freeze=uniform changes iterations on N=200 het fixtures in >= 90% of seeds.

## PILOT RESULTS N=1000 (10 seeds)
Q-1 CONFIRMED: SD of warm/cold (folds 2-10) 0.0350 (bk4 off) and 0.0396 (bk4 on), inside the predicted 0.015-0.05; mean 0.846 / 0.867.
Q-2 WRONG: 100/100 references converged at N=1000 (ref iterations 213k-819k; rho_y 6309..74285). I predicted >= 1 failure. All cells at all four tolerances converged. (At tol 1e-3 max per-fold iterations 125741 > the shipped cap 1e5: published N=1000 figures could have hit the cap; campaign uses max_iter 5e6 and reports `converged`.)
Q-3 CONFIRMED: iter pass 355 s wall (44.9 CPU-min) for 10 seeds, 10 cores.

## TIMING PILOT N=300 (10 seeds, taskset -c 4, 5 reps, 4 cells interleaved; written before running; other processes are running on other cores during this pilot, so it is a pilot, not the campaign)
T-1  Determinism gate: iteration counts identical across all 5 reps and identical to the iter pass in 200/200 (rep x cell x seed) cases.
T-2  Wall-time ratio cold/warm (B0/B1, 10-fold psvr_cv wall, median of 5 reps) per seed: mean within 0.05 of the iteration ratio 1.137 (same pass, same fixtures).
T-3  Within-seed rep-to-rep relative spread (max-min)/median of wall time: below 10% in 90% of (seed, cell).
T-4  Runtime of the pilot timing pass: under 5 minutes.

## TIMING PILOT RESULTS N=300
T-1 CONFIRMED: 200/200 (rep x cell x seed) iteration vectors identical to the iter pass (and across reps).
T-2 WRONG BY A LOT: wall cold/warm (B0/B1) per-seed mean 1.004 (sd 0.040), iteration ratio 1.137; difference -0.133, predicted within +-0.05. Median wall per 10-fold pass is 0.19 s in ALL FOUR cells (0.195 / 0.197 / 0.189 / 0.194): at N=300 wall time is not governed by iteration count.
    Decomposition (lm over 400 passes x 10 folds): per-fold psvr_mape time = 13.3 ms + 1.47 us x iterations (R2 0.37); median per-fold 18 ms at 2927 iterations. The fixed 13 ms (setup, fitted values, Omega slice) swamps the 4 ms of iteration time.
T-3 CONFIRMED: rep-to-rep spread (max-min)/median < 10% in 40/40 (seed,cell); median 1.1 %, max 3.1 %.
T-4 CONFIRMED: 53 s.
Consequence: any N=300 wall-clock speedup claim (published 1.12x / 1.14x single draws) is not supported by this machine's data; the iteration ratio is the measurable quantity at N=300. N=1000 pending.

## SIZING DECISION (from the two 10-seed pilots; sizing.R output kept in sizing_pilot.txt)
Per-quantity S = (1.96 s / hw)^2 with hw = one third of the effect claimed (hw 0.04 for the 1.13x warm claim, as briefed):
 warm/cold ratio, 9 folds: N=300 s=0.036/0.020 -> S 3 / 1 ; N=1000 s=0.035/0.040 -> S 3 / 4 (upper 95% bound on s: 10-13)
 warm alone B0/B1 (1.13x claim, hw .04): N=300 S 4.4 (hi 14.6); N=1000 S 4.9 (hi 16.2)
 warm marginal on bk4 B2/B3 at the PUBLISHED effect 0.054 (hw .018): N=300 S 5.6 (hi 18.5); at the published N=1000 effect 0.032 (hw .0107): S 74 -- but the pilot mean there is 0.139 (published seed-2026 draw is rank 2/10 from the bottom), effect-based S 4.
 non-multiplicativity gap at the published -3.84% (hw .0128): N=300 S 22.0 (hi 73); N=1000 published -13.9% (hw .046): S 6 (hi 20).
Binding quantity: the N=300 gap, S=22 on the point SD, 73 on the pessimistic SD. DECISION: S = 30 seeds (2026..2055), which (a) exceeds every point-estimate S above, (b) keeps one convention with one-ring/scratch/timing-followup's Ch. 7 campaign (30 seeds, as briefed), (c) is NOT claimed to meet the pessimistic-SD S of 73 for the gap: achieved half-widths are reported per quantity after the run and any quantity that misses its target is labelled as such.

## CAMPAIGN PREDICTIONS (iter pass, S=30, N in {300,1000}, tol ladder 1e-2..1e-5; written before running)
C-1  The 10 seeds shared with the pilots (2026..2035) reproduce the pilot iteration vectors exactly (determinism across processes/invocations): 100%.
C-2  N=300 warm/cold, folds 2-10: bk4 OFF mean 0.87 (90% interval for the 30-seed mean 0.85-0.89), sd 0.02-0.05; bk4 ON mean 0.90 (0.88-0.92), sd 0.015-0.04.
C-3  N=1000 warm/cold, folds 2-10: bk4 OFF mean 0.85 (0.82-0.87), bk4 ON mean 0.87 (0.84-0.89).
C-4  2x2 B0/B3 10-fold cumulative: N=300 mean 2.00 (1.94-2.06), N=1000 mean 1.85 (1.80-1.90); both ABOVE the published 1.949 / below it? -> N=300: the published value is inside the interval; N=1000: published 1.755 is BELOW the 30-seed interval.
C-5  Gap (B0/B3)/((B0/B1)(B0/B2))-1: N=300 mean -0.035 (sd ~0.03); N=1000 mean -0.02 (sd ~0.06): at N=1000 the published -13.9% lies outside the 30-seed 95% interval for the mean.
C-6  All tol-1e-10 references converge in >= 99% of 300 (N=300) + 300 (N=1000) folds; all cell-folds at tol 1e-3 converge in 100%.
C-7  Block-k4 reduces iteration count at both N (B0/B2 > 1.5 at N=300 and N=1000) with accuracy dist at tol 1e-3 NOT worse than bk4 off by more than 3x (median over folds).
C-8  Runtime of the iter pass: 15-25 min wall, 10 cores.

## INSTRUMENT B GATE RESULTS (first two)
B-G1 CONFIRMED: python scratch build, env UNSET: 360/360 cells (it1 and it2) identical to python/results/task2_rho_sweep.json (120/120 at each of tol 1e-2, 1e-3, 1e-4). The scratch _core was loaded from the scratch dir (asserted in the script).
B-G3 CONFIRMED: R scratch install, env unset: 40/40 folds identical to the HEAD build on the anchor fixture.
B-G2 (explicit max/asym) pending at time of writing. B-G4 (switch is live) tested in the B-freeze pilot below.

## B-FREEZE PILOT (S=3 seeds, N=200, p=10; written before running)
F-1  Shipped arm (asym,max) tol 1e-3 iterations per seed of the order of 10^2-10^4 (F3->F4 archive: 372 -> 280 on one fit), converged in 3/3.
F-2  Switches are live: each of the 5 non-shipped arms differs from the shipped arm in iteration count in at least 2 of 3 seeds (B-G4).
F-3  The (uniform,uniform) -> (asym,max) reduction is positive in 3/3 seeds but with spread across seeds larger than +-10 points.

## B-FREEZE PILOT RESULTS (S=3, N=200)
F-1 CONFIRMED at the low edge: shipped arm iterations 161 / 162 / 171 (all converged); ref (tol 1e-10) 468-497.
F-2 WRONG: the freeze switch is LIVE (the code path changes counts: uniform vs asym differ by 1 iteration, 201 vs 202 and 212 vs 213, in seed 2026) but nearly INERT here: with tolrule max, uniform and asym freeze give IDENTICAL counts in 3/3 seeds. Mechanism (read from the code, not tested separately): n_check = min(N,1000) = 200 and each whole solve is ~160-210 iterations, i.e. at most one shrinking check, so per-sample freeze counters are essentially never exercised at tol 1e-3, N=200.
F-3 PARTLY WRONG: reduction (uniform,uniform)->(asym,max) is positive in 3/3 (19.9%, 15.6%, 13.2%), but its spread is +-3 points, not > +-10. ALL of it comes from the tolerance rule (Theorem 8): (uniform,uniform)->(uniform,max) gives the same 19.9/15.6/13.2%, while (uniform,uniform)->(asym,uniform) gives -0.5/0/0%.
Accuracy at tol 1e-3 (dist to tol-1e-10 optimum): uniform tolrule 0.0197/0.0375/0.0190; MAX rule 0.111/0.0938/0.106 (3-6x worse); min 0.0188/0.0355/0.0202.
rho_y of the seed-2026 N=200 fixture is 2388 (y drawn first), NOT the archive's 1273: the published fixture is not reproduced by `set.seed(2026); rlnorm(200, sdlog = 1.5)`.
Design change made after seeing this: the freeze driver's tolerance ladder is extended to 1e-5 and 1e-6 so that freeze is exercised where iterations exceed n_check; the freeze-live gate is then a test at those tolerances.

## B-FREEZE S=30, N=200 RESULTS (tol ladder 1e-2..1e-6)
B-G3b CONFIRMED: scratch (env unset) vs HEAD build on the 30 N=200 fixtures: iterations identical 30/30 and fitted values BIT-identical 30/30.
Converged: 42 fits x 30 seeds all converged; 30/30 references converged.
Freeze switch liveness (B-G4, freeze half) CONFIRMED but effect negligible: asym != uniform in 10/30 seeds at tol <= 3e-4 (tolrule uniform) and by exactly +0.1 % iterations (asym needs ~1 more); 0/30 at tol 1e-3 with tolrule max. Whole fits last 120-340 iterations = 1-2 shrinking checks (n_check = 200).
## N=1000 extension of the freeze grid (written before running; the point is to test where shrinking engages: ~10^5 iterations, ~100 checks)
F-4  At N=1000 (p=10, y first then X, same family) the asym-vs-uniform freeze effect on iterations at tol 1e-3 is also small: |mean change| < 5 % (asym vs uniform, tolrule max). I do not predict its sign.
F-5  The tolerance rule remains the dominant effect: (uniform,uniform)->(uniform,max) reduces iterations by > 10 % at N=1000 and increases dist by > 2x.

## CAMPAIGN iter pass (S=30) vs C-predictions, and freeze N=200/N=1000 vs F-4/F-5
C-1 not separately tested (pilot seeds are a subset; pilot summary rows agree to 4 digits). C-2: N=300 warm/cold bk4 OFF 0.874 (CI .858-.890) CONFIRMED; bk4 ON 0.910 (.896-.924) CONFIRMED (just above my .88-.92? inside). C-3 N=1000: 0.847 (.832-.861) and 0.877 (.863-.890) CONFIRMED. C-4: N=300 B0/B3 1.970 (1.934-2.005), published 1.949 inside CONFIRMED; N=1000 1.841 (1.811-1.871), published 1.755 BELOW the interval CONFIRMED. C-5: gap N=300 -3.5% (-4.3..-2.7) CONFIRMED; N=1000 -2.9% (-4.8..-1.1); published -13.9% outside CONFIRMED. C-6 CONFIRMED (references and cell-folds 100%). C-7: bk4 reduction 1.81 / 1.64 (>1.5) CONFIRMED; dist ratio bk4 on/off 0.77 / 0.82 (better, not worse) CONFIRMED. C-8: iter pass took 914 s = 15.2 min, CONFIRMED.
F-4 CONFIRMED trivially: asym vs uniform freeze changes iterations by 0.000% (tolrule max) at N=1000 p=10; F-5 PARTLY: tolerance rule reduces iterations 20.2% (>10% ok) and dist x6.4 (>2 ok).
DISCOVERED: at p=10, sigma=1 the RBF kernel is near-diagonal and a whole N=1000 fit takes ~840 iterations (< n_check=1000, zero shrinking checks) versus ~86,000 per fold in the p=5 CV fixture. The F4 bench fixture (p=10) cannot exercise the freeze rule. Rerun at p=5 (CV fixtures' dimension) below.
## p=5 freeze grid (written before running)
F-6  At p=5, N=1000: fits last 10^4-10^5 iterations; asym-vs-uniform freeze changes iterations by a few percent either sign (|mean| < 10%), and the tolerance rule effect (max vs uniform) is a smaller relative reduction than at p=10 (< 20%), with accuracy cost >2x.

## FULL TIMING PASS (S=30, N in {300,1000}, 5 reps, taskset -c 4, machine otherwise idle; written before running)
TT-1 determinism gate: 100% of (seed,cell,rep) iteration vectors identical to the iter pass (1200 at N=300 and 1200 at N=1000... 30 seeds x 4 cells x 5 reps = 600 per N).
TT-2 N=300: wall ratios B0/B1, B0/B2, B0/B3 within 1.00 +- 0.06 (wall not governed by iterations; pilot 1.004/1.039/1.018).
TT-3 N=1000: wall B0/B2 (bk4 alone) clearly above 1.2 (per-iteration cost matters more), wall B0/B1 below the iteration ratio 1.16 or equal within 0.05.
TT-4 runtime 45-90 min.
