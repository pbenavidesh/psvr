# Phase 1 measured drift

Subject: this binding over the **standalone** core (`accum_t = double`, gcc 15.2
`-O3 -ffp-contract=off`, x86-64 Linux). Reference: the **R build** of psvr 0.1.0
(git `c287c46`, R 4.5.2, `long double` accumulators, reference libblas 3.12.1,
glibc 2.43, i7-13700H). Provenance is recorded inside the fixture
(`tests/fixtures/psvr_fixtures.json`). Reproduce:
`pytest -s` (fixtures), `scripts/scaling_study.py` (needs R),
`scripts/attribution.py`, `scripts/attribute_b.py`.

u = 2^-53. "ulp" = distance in float64 order. Full scaling tables:
`results/scaling_study.md` / `.json`.

## 1. The solver is reproducible; all divergence is in kernel construction

Same Omega bytes, same opts, **17 cases**: Models 1 and 2 (even/odd), rbf /
poly3 / poly2 / poly2 with `coef0 < 0` (the one case where Algorithm 2's
spectral shift fires, lambda_min_hat = -209), block-k4 on/off, trace, warm
start, three different `y` distributions (smooth; lognormal 0.05..~15;
extreme 0.01..~100) at N = 80, 100, 150, and **four that stop at their cap**
(40 and 3000 iterations, and two at the default `max_iter = 100000`: linear,
and even-symmetric poly4 — the regime where the core header predicts
different iterates). Up to 100 000 iterations.

| quantity | R build vs binding |
|---|---|
| `alpha`, `alpha_star` | **bit-equal in 17/17** |
| `iterations`, `joint_updates`, `k2_fallbacks`, `converged` | **identical in 17/17** |
| `delta_history` (values), `active_history` | identical (trace case) |
| `b` | 0–4 ulp (0 x5, 1 x9, 2, 3, 4 once each) |

Why this is not a vacuous result: the quantities that could change *iterates*
are the long-double `y_bar = mean(y)` (-> `tol_eff`) and the `ceil/floor`
freeze thresholds computed from it. Recomputed in numpy (sequential x87
long double vs float64), `y_bar` differs by 1 ulp between the two flavours in
the twelve `ds1` cases and is bit-equal in the five lognormal/extreme cases; **no `ceil/floor`
threshold flips in any case** (column `freeze_flips`). So the 1-ulp `tol_eff`
difference was present and did not move any iterate. What is *not* exercised
is a `y` for which `n_freeze*y_bar/y_k` lands on an integer boundary; for
generic `y` that needs a 1e-16-wide coincidence, so a flip would need a
contrived `y`. "Bit-equal" is therefore evidence on these 17, not a proof.

Binding isolation (`test_binding_vs_driver.py`): the binding vs a standalone
C++ driver built from the same CMake project (same objects and flags), fed the
same bytes: **bit-identical on 21/21** (17 fixture cases + 4 hard problems,
incl. one at `max_iter = 3000`): alpha, alpha_star, b, iterations,
joint_updates, k2_fallbacks. Negative controls (a 1-ulp change and a changed
`eps`) are detected. **The binding introduces no divergence.**

The `b` difference is fully explained (`scripts/attribute_b.py`): recomputing
`b` from the (bit-equal) duals with a `double` bias sum reproduces the
binding's `b` bit for bit, and with a `long double` sum reproduces R's `b` bit
for bit, **in 17/17** cases. It is the `accum_t` bias sum.

**Scope: reference BLAS only.** R here links netlib `libblas` 3.12.1, whose
`dgemv` loop order equals the standalone `matvec`; that is why the matvec
"did not matter". With an OpenBLAS / MKL / Accelerate R build, the matvec
half of this result does not carry over. Also: one machine, one compiler
(gcc 15.2), x86-64.

## 2. Kernels: source = accumulator width (confirmed), and it is not what the 9e-12 figure measures

### Attribution (`scripts/attribution.py`, N=80, p=7, fixture inputs)

The unmodified `core_kernel_*.cpp` compiled *without* `PSVR_STANDALONE_BUILD`
(accum_t = long double), outside R, reproduces the R fixtures **bit for bit
(100% of entries, 0 ulp) for rbf, linear, poly 2/3/4** — so libm, compiler and
language are ruled out as sources. A 2x2 factorial for poly (my shim, not the
core):

| degree | acc=ld, pow=ld | acc=ld, pow=dbl | acc=dbl, pow=ld | acc=dbl, pow=dbl (shipped) |
|---|---|---|---|---|
| 2 (no pow) | 100% / 0 ulp | — | 58.9% / 3617 ulp | = acc=dbl |
| 3 | 100% / 0 | 99.83% / 1 ulp | 58.9% / 4790 ulp | 58.8% / 4790 ulp |
| 4 | 100% / 0 | 99.94% / 1 ulp | 58.9% / 5638 ulp | 58.8% / 5638 ulp |

(bit-equal fraction / max ulp). The accumulator is the entire material drift;
`pow(double)` vs `powl` costs <= 1 ulp on 0.06–0.17% of entries.

### Scaling (3 replicates per cell; N in {50,100,300,1000}, p in {1,...,224})

Input distribution is decisive, because the plain relative error divides by a
result that cancellation can make arbitrarily small.

**(a) Same-sign inputs, uniform(0,2) — no cancellation.** Accumulator error
grows with p as a random walk, independent of N:

| p | 4 | 7 | 14 | 28 | 56 | 112 | 224 |
|---|---|---|---|---|---|---|---|
| linear: mean \|d dot\|/sum\|x x'\| (units u), N=300 | 0.36 | 0.51 | 0.71 | 1.00 | 1.41 | 1.98 | 2.81 |
| poly2 mean \|dK\|/(S+1)^2 (x1e-16) | 0.61 | 0.98 | 1.46 | 2.15 | 3.08 | 4.36 | 6.21 |

Log-log slope vs p: **0.50** (linear mean), 0.56 (poly mean, all degrees),
0.40–0.44 (p99 / max); vs N: ~0.00–0.08. So: **grows with p, as ~sqrt(p), not
as p.** Max relative error stays at 1e-15–8e-15 (a few ulp) everywhere.

**(b) Signed inputs, uniform(-2,2) (the setting of the 9e-12 figure).**

| | slope vs p (p>=4) | slope vs N (p=7) |
|---|---|---|
| accumulator error / condition scale (linear mean) | **0.05** (flat, ~0.29u) | -0.01 |
| relative error, p99 over entries (linear, poly2) | 0.57 / 0.56 (~sqrt(p)) | 0.03 / -0.04 |
| **max** relative error (linear/poly) | erratic (0.4–0.8, non-monotone) | **2.4–2.8** |

Relative to the summation's condition scale the error does not grow with p
(partial sums random-walk about zero); the *typical* relative error still
grows ~sqrt(p) because |dot|/sum|x x'| shrinks like 1/sqrt(p). The **max**
relative error is a cancellation tail: it grows ~N^2 (the minimum |base| over
N^2 entries shrinks like 1/N^2), is non-monotone in p, and varies ~20x
between neighbouring cells at fixed N (poly2, N=300: 2.9e-11 at p=4, 1.4e-12 at
p=7, 5.1e-11 at p=14, 2.9e-10 at p=112). My replicate at N=300, p=7 gives
1.4e-12 / 2.2e-12 / 2.9e-12 (poly 2/3/4) vs the quoted 5.9e-12 / 8.9e-12 /
7.8e-12: the same order, a different draw from a heavy tail.

**Verdict on the hypothesis.** *Source is the accumulator:* confirmed
(attribution above). *It should grow with p:* confirmed only in the
normalised/same-sign sense (~sqrt(p), not p); the headline max-relative number
does **not** scale with p, it scales with N^2 through cancellation and is
seed-noise-limited. **A max-relative-error threshold is therefore the wrong
shape**: no constant bounds it, and a passing value is a lucky draw.

### Why the sqrt(p) envelopes were replaced

The Phase-1 envelopes (`1.8 sqrt(p) u S`, `1.9 d sqrt(p) u (S+|c|)^d`, `6.5 sqrt(p) u`) were
fitted to maxima over <= 3 x N^2 entries per cell. They rested on the probabilistic result
(Higham & Mary: error concentrates near sqrt(p) u S under a mean-zero independent-rounding
model), which describes typical behaviour, is not a bound, fails with nonzero probability, and
fails more often the more entries one examines. Every N-dependence reported above (max
relative error "~N^2", envelope maximum "slope 0.1 in N") is an order-statistic artifact of
taking a max over N^2 entries. A per-entry deterministic bound has none of those dependencies:
it does not care how many entries are tested. The rbf constant 6.5 also silently absorbed the
|z| range of the Phase-1 grid (|z| <~ 6); see below for what happens outside it.

### 2b. Deterministic bounds (tests/bounds.py; asserted in the suite)

**What is bounded.** The *difference* between two implementations of one formula, not the
binding's error against the exact value. The binding (accum_t = double) and R (long double,
result cast to double) share the products x*x', the differences x - x' and the squares d*d (all
plain double operations in both builds); those roundings cancel. What remains, for a length-p sum
of the shared double products t_k with S = sum|x_k x'_k|:

    py accumulation   <= gamma_{p-1}(u)    * sum|t_k|        (Higham Thm 3.1, p-1 additions, u  = 2^-53)
    R accumulation    <= gamma_{p-1}(u_ld) * sum|t_k|        (u_ld = 2^-64)
    R cast to double  <= u * |s_ld|
    sum|t_k| <= (1+u) S

    |dot_py - dot_R| <= eps_dot(p) * S,   eps_dot(p) = (gamma_{p-1}(u) + gamma_{p-1}(u_ld) + u(1+gamma_{p-1}(u_ld))) (1+u)

**This is not gamma_p S.** Thm 3.1's gamma_p bounds one implementation against the exact value;
the cast on the R side is an extra term, so gamma_p alone does not cover the difference. eps_dot(p)
sits between gamma_{p-1} and gamma_{p+1} for every p tested (1..2000; `test_eps_dot_vs_gamma`),
so `gamma_{p+1} * S` is the simple form that dominates it. The module evaluates the exact expression.

**Linear:** B = eps_dot(p) * S.

**Poly, K = (dot + c)^d.** Mean value theorem on b -> b^d. I kept the derivative form
(d * b^(d-1)) rather than the Phase-1 (S+|c|)^d, and the two are *not* equivalent: the Phase-1
form multiplies the whole of (S+|c|)^d by sqrt(p) u, which over-weights c; the derivative form puts
the dot error on S only. It also adds what the Phase-1 form lacked, because it is not negligible
when c dominates: the base `dot + c` itself rounds on each side (2 u T_m), and the square / pow rounds.

    T_m  = (S + |c|)(1 + gamma_{p+3})
    |db| <= eps_dot S + 2 u T_m
    |dK| <= d T_m^(d-1) |db| + c_d u T_m^d,        c_1 = 0, c_2 = 2, c_d = 4 (d >= 3)

The d >= 3 constant is the libm term: **assumption A1**, glibc `pow` <= 1 ulp on the binding side
and R's `powl` rounded to double <= 1 ulp on the other (1 ulp <= 2u relative). Measured: the two
disagree by <= 1 ulp on 0.06-0.17% of entries. This is *an assumption about documented accuracy*. Checked 2026-12-12 against glibc's own source comments (not the manual table, which
was not retrievable; see PSVR_STATUS.md section 17.4): `e_pow.c` "Worst-case error: 0.54 ULP", `e_exp.c` "0.509 ULP (0.511 without fma)". So the
double `pow` and `exp` halves hold with room. **`powl` (what R uses) is x87 assembly with no documented accuracy figure that I could find**: its
half remains supported only by the measurement above, not by a citation.

**RBF, with |z| explicit.** The accumulator sums squares: no cancellation, S = s = ||x - x'||^2 and
|ds| <= eps_dot s. With z = -s / (2 sigma^2) (one division) and exp rounding <= 1 ulp (A1):

    eta = (eps_dot + 2u) |z| (1 + 2 eps_dot)
    |dK| <= K_R ( expm1(eta)(1+2u) + 4u ) / (1 - 2u)  +  2^-1073

The additive floor handles subnormal / underflowing K (K_R = 0 on both sides is routine once
|z| > 745). The relative form |dK|/K <= gamma_p |z| + O(u) in the brief is this with the O(u) made
explicit: 4u / (1-2u) plus the expm1 correction.

**Computed S and |z|** carry their own rounding and are inflated by (1 + gamma_{p+2}); the bound
is evaluated with a 1 + 1e-12 safety factor because it is itself a floating-point expression.

#### Result (scripts/bound_study.py, results/bound_study.md)

Grid: both input distributions, N in {50, 100, 300, 1000}, p in {1, 2, 4, 7, 14, 28, 56, 112, 224}, 3
replicates, five kernels, blocks K and K* (and the symmetric blocks, below) = **5,040 (cell,
replicate, kernel, block) rows, 1.26e9 entry comparisons; 0 violations.** Plus stress cells the
Phase-1 constants never saw: small sigma (|z| up to ~670, so underflow to subnormals and 0),
unstandardised features (x50), coef0 in {0, -1, 10}, features x30.

`use` = max_ij |py - R| / B_ij (1 = at the bound). Worst over everything:

| kernel | max use (K) | min slack | where |
|---|---|---|---|
| rbf | 0.503 | 1.99x | small sigma, N=300, p=7 |
| linear | 0.873 | **1.15x** | unif(0,2), N=1000, p=4 |
| poly2 / 3 / 4 | 0.637 / 0.526 / 0.551 | 1.57x / 1.90x / 1.81x | unif(0,2), p=4..7 |

The slack is **small at small p** and grows with p (grid maxima at p = 224: use 0.09, i.e. 11x):
at p <= 7 the worst-case alignment of a handful of roundings is not rare among 1e6 entries, and
that is the sense in which this is a bound and the sqrt(p) envelopes were typical values. For
linear at p = 4 a real entry reached 87% of the bound, which is evidence the bound is not padded.

**The old rbf constant, outside its range.** `max rel / (sqrt(p) u)` was claimed <= 6.5:

| cell | max abs z | max rel / (sqrt(p) u) | use of the derived bound |
|---|---|---|---|
| grid, N=1000, p=7 | 4.8 | 5.7 | 0.49 |
| small sigma (sigma = sqrt(p)/12), p=7 | 668 | **774** | 0.47 |
| features x50, sigma = 5 sqrt(p), p=7 | 450 | **388** | 0.44 |

Carrying |z| in the bound is what fixes it: the relative error genuinely grows ~ gamma_p |z|, and the
derived bound tracks it with the same slack as on the in-range grid.

#### Mutation check (scripts/bound_mutation.py; also in the suite, no R needed, tests/test_bounds.py)

*Interpretation, flagged: the brief says a reverted accumulator "produces 3,617-5,638 ulp by your
own 2x2 factorial". In that factorial those figures are the SHIPPED double accumulator against R
(the acc=dbl column), which the gate must accept (they are at cancelled entries and are within
eps_dot * S). So the mutants here are defects the gate must reject, plus rounding-level variants it
must accept.* If you meant something else by "reverted accumulator", say so.

Each mutant is the core's own loop with one edit, compiled in a shim whose unmodified mode is
checked bit-for-bit against the binding, then scored over 7 cells (p = 7, 56, 224; both input
distributions; one small-sigma cell) against R:

| mutant | rbf | linear | poly2 | poly3 | poly4 |
|---|---|---|---|---|---|
| **must pass:** reversed summation | pass | pass | pass | pass | pass |
| pairwise summation | pass | pass | pass | pass | pass |
| 4-way unrolled partial sums | pass | pass | pass | pass | pass |
| long double accumulator | pass | pass | pass | pass | pass |
| FMA-contracted accumulate (outside assumption A3) | pass | pass | pass | pass | pass |
| **must fail:** float32 accumulator | rejected (2e8 x) | rejected | rejected | rejected | rejected |
| last term dropped | rejected | rejected | rejected | rejected | rejected |
| inputs cast through float32 | rejected | rejected | rejected | rejected | rejected |
| sigma^2 instead of 2 sigma^2 | rejected | - | - | - | - |
| sign of coef0 flipped | - | - | rejected | rejected | rejected |

(The FMA variant passes here but is *outside* the model: A3 assumes the products are rounded
separately; a fused build has p roundings instead of 2p and additionally rounds the product
only once, so the bound is not a theorem for it. It passed on this data; do not read that as a
guarantee. The determinism contract requires -ffp-contract=off regardless.)

**Detection floor.** A relative perturbation theta applied to the accumulated sum is first seen at
theta ~ 0.7-2.3 x eps_dot(p) (swept in steps of 10^0.25): at p = 224, eps_dot = 2.5e-14 and the
floor is 3.2e-14; at p = 7, 7.8e-16 and 5.6e-16-1.8e-15. **Anything below ~eps_dot(p) * S is
invisible to this gate by construction** - including a defect that costs one rounding. The gate
separates a different accumulator *width* from a different accumulator *order*, which is what it
was built for; it does not separate a correct kernel from one with, say, a single dropped
sub-ulp correction. The 15x looseness of gamma_p against sqrt(p) u (at p = 224) is real and costs exactly
that much sensitivity at p = 224; float32 is still 8 orders above the floor.

### 2c. The symmetric path, Omega_s = (K + a K*) / 2

The Phase-1 fixture snapshot recorded 2048 ulp at one entry of a = -1 rbf (K - K* cancels) against
1-8 ulp elsewhere, with no envelope covering Omega_s. Composing the bound (tests/bounds.py::bound_sym)
in two stages:

1. **Kernels keep their own scales.** B_K and B_K* are the bounds above, each in terms of its own S
   (S* = S because |-x| = |x|). For poly this matters: K can be ~0 while S is large, so an
   S-free (K-scaled) first stage fails exactly where base ~ 0.
2. **The add rounds on the sum's scale.** fl(K + aK*) rounds at u |K + aK*| on each side; the 0.5
   and a = +-1 are exact. With kappa = (|K_R| + |K*_R|)/2 (the condition scale *of the sum*):

        |dOs| <= 0.5 (B_K + B_K*)(1 + u) + 2 u kappa

   This is ABSOLUTE: a relative error divides by |Os|, which the cancellation drives toward 0.
   kappa only scales stage 2; using it for stage 1 would be the "swap scales" error.

**Result.** 0 violations over all 5,040 rows (blocks Os+1 and Os-1 for all five kernels); worst
use 0.58 (linear, a = -1), 0.50 (rbf). R's `sym_kernel_matrix()` equals `0.5 * (K + a * K*)`
evaluated in numpy on R's own K *bit for bit* in 840/840 (cell, kernel, a) cases, so the numpy
assembly in the Phase-1 tests is a faithful copy of R's operation order.

**Where the worst entries sit** (every cell and replicate; `cond` = |Os| / kappa):

| kernel | a | max abs(d)/kappa | max ulp | cond at the max-ulp entry |
|---|---|---|---|---|
| rbf | +1 | 2.0e-13 | 1,717 | 1 |
| rbf | -1 | 2.0e-13 | **67,108,864** | **1.1e-8** |
| linear | +1 | 0 (K* = -K bitwise, Os = 0 exactly) | 0 | - |
| linear | -1 | 2.2e-9 | 13,215,744 | 1 (the kernel's own sum cancels) |
| poly2 / 3 / 4 | -1 | 1.9e-11 / 2.5e-11 / 3.2e-11 | 1.3e7 - 1.9e7 | 5e-6 - 1e-5 |
| poly2 / 3 / 4 | +1 | 1.0e-11 / 2.1e-11 / 3.0e-11 | 7e4 - 2e5 | 1 |

The "2048 ulp" of Phase 1 was a small-N figure: at N = 1000 the same entry type reaches 6.7e7 ulp.
It sits where cond ~ 1e-8, i.e. where x.x' ~ 0 and K ~ K*, and it is an order-statistic artifact:
the absolute error there is unchanged (2e-13 of kappa) while |Os| shrinks as 1/N^2. The ulp count
was never the right unit for Omega_s. For a = -1 with linear/poly kernels the large abs(d)/kappa
is the *first-stage* cancellation (the dot product itself, not the symmetrisation), already inside
B_K.

Predicted and confirmed: for the linear kernel K(X, -X) = -K(X, X) holds bitwise on both sides, so
even Omega_s is *exactly zero* (use 0, 0 ulp) and odd Omega_s is exactly K.

### Fixture-level snapshot (N1=80, N2=37, p=7, uniform(-2,2); `pytest -s`)

Self kernel, binding vs R: bit-equal fraction rbf 0.69, linear 0.50, poly2/3/4 0.59; max |d|/max|K|
1.1e-16 - 4.2e-16; max relative 3.7e-15 (rbf) to 1.0e-12 (poly4); median relative 0. The suite now
*asserts* the bound on every block (self, cross, neg, sym even, sym odd) and prints `use` beside
the old columns.

## 3. Probe and build checks

- `-ffp-contract=off` appears on 6/6 compile lines of the real build (checked
  from the log). Hostile caller flags (`CXXFLAGS="-mfma -ffp-contract=fast"`)
  are overridden: the compile line ends `... -mfma -ffp-contract=fast ... -ffp-contract=off`,
  and the module imports.
- Negative control: the same CMakeLists with the flag removed, built with
  `-mfma -ffp-contract=fast`, **fails to import**
  (`fp_contraction_is_off()` is false). This CPU has FMA (13th-gen Intel), so
  this is the one place the probe was seen to flip. On a baseline-x86-64 build
  it cannot (`build_info()["fp_probe_informative"] == False` there).

## 4. What resisted being wrapped

1. **`FitOptions::warm_start_check` is dead in the core.** Declared in
   `core_smo_types.h:141`, read nowhere in `core_*.cpp` (grep). The R wrapper
   passes it, it does nothing, and the binding does not expose it.
2. **The core validates nothing.** No `y > 0`, no finiteness, no
   feasibility of `alpha_init`, no shape/layout check. The binding had to add
   all of these (y > 0, finite, square, parameter ranges, warm-start box and
   sum equality), so the Python layer is stricter than the R path; Phase 2
   inherits that.
3. **Layout is a convention, not a checkable property.** The core takes bare
   `double*` with an implicit leading dimension; only the binding can enforce
   it, and a symmetric `Omega` hides the error entirely.
4. **`-1` sentinels** for the three decoupling rates (R maps to `NA`); mapped
   to `NaN` here. A caller could never distinguish a real `-1`, but none is
   possible (rates are in [0, 1]).
5. **`FitOptions` mixes jobs.** `warm_start_check`, `trace` and the init
   vectors live in one struct with no marking of which the core honours;
   `alpha_init` / `alpha_star_init` are accepted independently (one-sided =
   zeros), unlike R, which always supplies both after projecting.
6. **`../src` outside `python/`.** Works for source-tree builds; **an sdist
   cannot build** (see `DESIGN.md`).
7. **`fp_contraction_is_off()` is a one-expression probe** that cannot fail on
   non-FMA targets; the real guarantee had to be the CMake flag, verified from
   the build log.
8. Nothing in the core needed modification, and nothing was copied.

## 5. Part B (functional layer): drift per component

Subject: `psvr/_kernels.py`, `_spectral.py`, `_warm_start.py`, `_lssvr.py`, `_rnum.py` (functions, no
classes; not exported from `psvr`). Reference: R psvr 0.1.0 at git `80957b5`, reference BLAS/LAPACK 3.12.
Fixtures `tests/fixtures/psvr_fixtures_b.*` (generator `generate_fixtures_b.R`, guarded against a stale R
library: the default library here holds psvr 0.0.2.9009, which predates the exact projection and would have
encoded the shift-then-clip algorithm). Regenerating the fixtures reproduces the `.bin` byte for byte.

| component | against R | evidence |
|---|---|---|
| kernel matrix (Part A) | within the derived bound; **not** bitwise | 0 violations / 5,040 rows / 1.26e9 entries |
| symmetrisation `0.5 (K + a K*)` | **bit-identical on R's own K blocks** (840/840 cells); within the composed bound from the binding's K | section 2c |
| jitter + preparation recipe (m1, m2) | **byte-identical** from R's raw kernel (17/17 Phase-1 cases, incl. the shift case) | `test_pipeline_from_x_vs_r` (asserts `prepare(raw_R) == Omega_R` byte for byte in all 17), `test_prepare_omega_from_r_raw_is_byte_exact` |
| Algorithm 2, spectral shift | **bit-identical**: `mu`, `lambda_min_hat`, `lambda_max_hat`, branch, iteration counts, 21/21 cases (7 shifted, 14 `no_shift`; both early-return branches; `T_pi` and `delta_stab` overridden) | `test_spectral_shift_bit_identical_to_r` |
| Algorithm 1, projection | **bit-identical**: `alpha`, `alpha*`, `lambda` (bisection and polished), branch, iteration count, polish outcome, 30/30 cases; and it reproduces the projected vectors Phase 1 stored for `m1_rbf_warm` from the pre-projection vectors | `test_projection_*` |
| assembly of the bordered LS-SVR system (m3, m4) | **byte-identical** `A`, `rhs`, 14/14 cases (both preconditioning branches) | `test_assembly_is_byte_exact_from_r_raw` |
| LU solve (m3, m4) | **not bitwise** with scipy; bitwise with netlib LAPACK; see section 6 | |
| SMO solution from a drifted Omega | **not bounded**; chaotic for extreme `y`; see below | `test_pipeline_from_x.py` |

### Does the spectral shift or the projection introduce divergence?  No.

Both are bit-identical to R *when they are given the same bits* and deterministic; they add nothing. That
holds only because the port reproduces R's arithmetic, not just its algorithm:

* R's `sum()` is a **sequential long-double** sum; numpy's `sum` is pairwise. Swapping them in the
  projection makes **14 of 30 cases** differ from R, by up to 256 ulp (`test_projection_ablation_numpy_sum_is_not_bit_equal`).
* R's `Omega_s %*% v` is netlib `dgemv('N')`, a column-wise axpy; numpy's `@` uses its own OpenBLAS.
  The spectral port needs `matvec_ref`; with plain numpy ops (7 cases tested) the estimates differ from
  R's by 0-5.5e-16 of the spectral scale (`lambda_min_hat`/`lambda_max_hat`/`mu`; no branch flips) and
  none of the 7 is bit-equal.
* `crossprod(v, w)` for two vectors is a sequential double dot (netlib `dgemv('T')`); confirmed by the
  bit-identity on 21 matrices, not by reading `array.c`.

**Scope of that identity: R linked against netlib BLAS, and an x87 `long double`** (numpy's `longdouble`
has a 64-bit significand only on x86-64 Linux/macOS-x86; elsewhere `rsum` falls back to float64 and parity
with an x87 R is lost). With OpenBLAS/MKL in R, the matvec and thus `mu` need a tolerance, not bits.

**Drift propagation through the spectral shift.** Fed the *binding's* kernel (input drift up to 3e-14 of
max|K|, the unstandardised-features case), the estimates move by <= 3.1e-16 of the spectral scale, and
`mu` by <= 3.1e-16: the Rayleigh quotients of a fixed number of power steps are smooth in the matrix, so
input drift passes through, it is not amplified. No branch flipped. What is **not** tested is a matrix
whose `lambda_min_hat` sits within the drift of `-delta_stab`: that decision would flip and change the
problem solved (mu = 0 vs mu ~ 1e-8). I could not construct one deliberately (the 5-step estimate is not
the eigenvalue), so that risk is unexercised, not absent.

### Where Part B did produce a finding: the solver, not the ports

With the preparation stages bit-exact, the only remaining divergence in Models 1-2 from `X` is the kernel
drift, and on two of 17 cases it is amplified by SMO (`tests/test_pipeline_from_x.py`):

| case | `y` ratio | iterations R / py | max abs(d alpha) / C_max | dual objective rel. diff | max abs(f_R - f_py)/y |
|---|---|---|---|---|---|
| m1_rbf_extreme | 4.9e3 | 16,583 / 16,619 | 4.9e-6 | 8.3e-8 | **0.055** |
| m2_odd_rbf_extreme | 4.9e3 | 26,280 / 26,700 | 6.2e-5 | 3.1e-7 | **0.019** |
| the other 15 | <= 84 | equal | <= 4.2e-10 | <= 8.7e-13 | <= 3.6e-10 |

It is **not** specific to the kernel drift: with R's own Omega bytes and ONE symmetric pair of entries moved
by ONE ulp (30 random positions), the two extreme-`y` fixture problems change trajectory in 25/30 and 27/30
trials (iteration count differs by up to 323 and 4,591) while the four benign fixture problems change in
0/30 (`test_solver_sensitivity_to_one_ulp_in_one_entry`).

**What that does and does not establish.** Both sensitive fixtures are RBF fits on the *same* extreme-`y`
data set, so the fixtures alone cannot separate "extreme `y`" from "that data set". A follow-up (scratch
script, not a committed test; 20 one-ulp trials per cell, RBF sigma 1.5, N = 80, p = 3, C and the other
options those of `m1_rbf_extreme`) on three NEW random data sets:

| data set | y ratio | iterations | trajectory changed (of 20) | max iteration difference |
|---|---|---|---|---|
| seed 1, extreme | 4.2e3 | 68,190 | 20 | 8,187 |
| seed 2, extreme | 2.7e3 | 54,539 | 16 | 6,188 |
| seed 3, extreme | 4.5e3 | 23,057 | 9 | 2,271 |
| seed 1, benign | 4.9 | 7,441 | 0 | 0 |
| seed 2, benign | 4.8 | 6,728 | 0 | 0 |
| seed 3, benign | 4.5 | 13,548 | **2** | 638 |

So the sensitivity reproduces on RBF with a wide `y` range, **and a benign-`y` data set also changed in 2/20
trials**: the `y` ratio is associated with it, not shown to be the governing variable (the same mistake the
CLAUDE.md "Known limitation" note records for kernels). Poly3 and linear on the same data all reach the
100,000-iteration cap, so their iteration count cannot show a trajectory change at all (0/20 means nothing
there). **The mechanism is not established.** The conjecture that fits the data is that a rounding-level
change flips the choice of working pair among near-ties and the iterates follow a different, equally
tolerance-satisfying path (tol = 1e-3); it has not been tested (it would need the pair trace). The two
solutions the fixtures produce are both "converged" and differ in fitted value by up to 5.5% of `y`.

**Consequence for Phase 2 gates.** Bitwise `alpha` parity is attainable only from identical Omega bytes
(already demonstrated, 17/17, Phase 1). From a Python-built Omega it is not attainable for this problem
class by any implementation, so parity there must be stated on solution quality (dual objective, KKT
violation, fitted values), not on `alpha`. I did not invent a threshold for it: the suite reports the
quantities and asserts only the structural outcome (`converged`).

## 6. LAPACK for Models 3 and 4 (B4)

The bordered system `[0 b^T; b Omega + D]` has a zero leading diagonal entry (the border), so it is symmetric
**indefinite**: no Cholesky. R's `solve()` is `dgesv` (LU, partial pivoting) with a `dgecon` singularity test.

**1. `scipy.linalg.solve(A, b)` with default arguments does not call gesv on this matrix at scipy 1.18.1.**
`assume_a=None` autodetects structure there (measured at 1.11.4 and 1.18.1 only; the version in between where it
changed is not established); on the (symmetric) bordered matrix the result equals
`assume_a="sym"` bit for bit in 14/14 cases, i.e. the symmetric-indefinite LDL^T route the brief says
not to take. At scipy 1.11.4 (the declared floor) the default is `"gen"` and the two agree. `assume_a="gen"`
is required, and `dgetrf` + `dgetrs` reproduce `solve(assume_a="gen")` bit for bit at **both** scipy
versions (reported, not asserted: `test_solve_bordered_pivots_equal_netlib`, column `gen_equals_port`). The port calls
`dgetrf`/`dgetrs`/`dgecon` directly: one factorisation gives the solution and R's singularity test, which
`scipy.linalg.solve` does not (it warns; R raises "computationally singular: reciprocal condition number").

**2. The pivot sequences equal netlib's; the solutions do not.** 14/14 pivot vectors match R's dgetrf.
scipy's solution differs from R's by 185 ulp to 5.8e7 ulp (the latter on `kappa_inf = 4.5e8`) at 1.18.1,
and by different amounts at 1.11.4 (the bundled OpenBLAS differs between releases): **not bit-reproducible
across scipy versions either.**

**3. The system netlib LAPACK reproduces R exactly.** `liblapack.so.3.12.1` (R's own) called through ctypes
on R's captured `A` returns R's solution bit for bit in 14/14 cases. So the break is the **LAPACK library
(scipy wheels bundle OpenBLAS, whose getrf is a different blocked/recursive implementation), not the
driver, the pivoting or the algorithm.** Reproducing R's bits from Python would require linking netlib
LAPACK; I did not do that and recommend against putting it in the library (it would be the only
non-wheel dependency); it is in the tests, as the evidence for this paragraph.

**4. Bounding it.** A LU solution is only bounded through the conditioning. For two backward-stable
solves of the same `A`: `||x_py - x_R|| / ||x_R|| <= 2 kappa eta / (1 - kappa eta)`, `eta = gamma_{3n} ||
|L||U| ||_inf / ||A||_inf` (Higham Thm 9.4), with `kappa`, `L`, `U` computed. Asserted wherever
`kappa eta < 0.5` (14/14). The bound is **loose**: the observed errors sit 1e-6 to 6.5e-5 of it (kappa
between 70 and 4.5e8, observed forward error 1.5e-16 to 5e-10). It is a valid gate, not a sharp one.
End to end from `X` (kernel drift enters `A`, <= 1.3e-16 of `||A||`), the solution differs from R's by
1.5e-16 to 1.1e-9 relative, amplified by `kappa` as the same theory predicts; the fitted values by up to
1.1e-9 of `y`.

**5. Other things the port had to keep.** `np.outer(P, P) * Omega` (R: `(P %o% P) * Omega`), `y * y`
for R's `y^2`, the order `1e-6 + y^2 / Gamma`, the jitter applied *before* the `P Omega P` scaling.
Model 4's jitter is 1e-6 on the halved `Omega_s`; Model 2's is 0.5e-6 on the halved matrix; the comment at
`R/mape_sym_svr.R:65-67` explains the 0.5e-6 as a bit-compatibility carry-over, and the one at line 56 says
"Same convention used by Model 4", which Model 4's un-halved 1e-6 contradicts; so the effective regularisation of the symmetrised kernel differs 2x between them. Ported as is; `R/`
untouched.

## 7. What resisted porting (Part B)

1. **The R algorithms are specified by their arithmetic, not by their algebra.** Both Algorithm 1 and
   Algorithm 2 are exact transcriptions only because `sum`, `%*%` and `crossprod` are reproduced operation
   by operation (section 5); a port written from the paper's pseudo-code would not be bit-equal.
2. **The 200-halving cap of Algorithm 1 is reachable only for a start far outside the box.** It never
   binds for an in-box or feasible start (those converge in 54-109 halvings); it binds at 200 for
   `alpha0 = 1e60`. A fixture exists for it (`cap200_huge_outside_box`).
3. **Odd-degree polynomial / odd-symmetry RBF do not trigger Algorithm 2** (Schur product theorem: odd
   powers of a Gram matrix and sinh-type series are PSD), contrary to what one would guess. The natural
   shift cases are `coef0 < 0`: even-degree with odd symmetry, and degree 3 with even symmetry
   (`Omega_s = -(6 d^2 + 2)/2`). The suggested "linear even-symmetric Model 2" case does what was expected: `K* = -K`
   bitwise, `Omega_s = 0 + 0.5e-6 I`, and Pass 2 takes its degenerate branch (`n_power_iterations = (5, 1)`);
   covered by `linear_even_n50`.
4. **`warm_start_check` semantics differ between R and the binding**: R's projection check is absolute
   (`1e-9 max C_k`), the binding's start check is relative (`1e-9 (1 + sum(alpha + alpha*))`). Both accept
   everything R's projection produces (all 30 projected starts, including the psvr_cv ones, were passed
   through the binding: `test_r_projected_starts_pass_the_binding_feasibility_check`).

## 8. Batch 3 (2026-12-12): what changed here

* **The bound for the LU solve was corrected** (section 6.4): `2 kappa eta/(1 - kappa eta)` omitted a factor; the form is now
  `(e1 + e2)/(1 - e2)`, `e = k eta/(1 - k eta)`, with the assembled-matrix drift added to `e1` (`tests/bounds.py::lu_forward_bound`). Fixtures: observed/bound
  max 6.5e-5; 240-system ensemble against netlib (`devtools/netlib_oracle.py`): 4.2e-4; float32 LU rejected for kappa >= 1e3.
* **The ctypes-to-netlib experiment left the test suite** (it skipped when the library was absent). It is `devtools/netlib_oracle.py`
  (a development oracle, not in the wheel); its netlib pivots are committed data (`tests/fixtures/ls_netlib_pivots.json`).
* **The 5.5 % (section 5) is the stopping tolerance, not a defect**: PSVR_STATUS.md section 17.2, `scripts/task2_*.py`, `results/task2_rho_sweep*.md`.
  Sentence in section 5, "the mechanism is not established": the mechanism is now established as far as that section asked (both
  solutions are equally far, 5e-6, from the unique optimum; tolerance-limited; distance ~ tol * rho_y^0.5). The *trajectory* conjecture (near-tied pairs) is still untested.
* **Shipped-path audit**: nothing reaches R; m3/m4 use scipy's OpenBLAS LAPACK (PSVR_STATUS.md section 17.3).
* The suite is now **563 passed, 0 skipped** at floor and current (x86-64 Linux, gcc 15.2), with no R on PATH.
* End-to-end R-vs-Python: `../crossimpl/` and `../crossimpl/CROSS_IMPL.md`.
