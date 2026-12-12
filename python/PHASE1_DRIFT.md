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

### Derived form of the Phase-2 kernel threshold (not asserted anywhere yet)

Normalise by the summation's condition scale. Over the whole grid (both input
distributions, N<=1000, p in [4,224], 3 replicates) the observed maxima satisfy

    |dot_py - dot_R|     <= 1.8 * sqrt(p) * u * S_ij                  (linear)
    |dK_ij|              <= 1.9 * d * sqrt(p) * u * (S_ij + |c|)^d     (poly, d=2,3,4)
    |dK_ij| / K_ij (rbf) <= 6.5 * sqrt(p) * u                         (rbf; includes exp amplification)

with S_ij = sum_k |x_ik x_jk|. (poly maxima / (sqrt(p) u) = 3.76, 5.14, 6.77 =
1.88, 1.71, 1.69 x d.) These are empirical envelopes over <= 3 x N^2 entries
per cell, not proofs; max grows slowly with N (slope ~0.1), so leave headroom
(e.g. 2x) and re-measure if Phase 2 admits N >> 1000 or a different input
scale. The rbf constant is the least settled.

### Fixture-level snapshot (N1=80, N2=37, p=7, uniform(-2,2); `pytest -s`)

Self kernel, binding vs R: bit-equal fraction rbf 0.69, linear 0.50, poly2/3/4
0.59; max |d|/max|K| 1.1e-16 – 4.2e-16 (all kernels); max relative 3.7e-15
(rbf) to 1.0e-12 (poly4); median relative 0. Symmetric `Omega_s` assembled in
numpy matches R's `sym_kernel_matrix()` to the same level (a=-1 rbf shows 2048
ulp at one entry where `K - K*` cancels).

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
