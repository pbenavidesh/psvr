# psvr 0.1.1

* Non-finite input is now refused instead of fitted. A non-finite target
  (`Inf`, `NaN` or `NA`) stops all four fitters with an error, and a
  non-finite entry in `X` (hence in the kernel matrix) stops all four fitters
  with an error before the solver runs (see the next item for the two RMSPE
  fitters). Previously `psvr_mape()` on a target
  containing `Inf` returned a fit with `converged = TRUE` whose dual
  variables were all zero, and a `NaN` or `Inf` in `X` could make the SMO
  solver index outside its working arrays. That aborts the R session on
  builds that check array bounds and is undefined behaviour on builds that do
  not. Fits on finite, strictly positive data are unchanged: on the 180 cases
  of the package's cross-implementation fixture set (all four models, `rbf`,
  `linear` and `polynomial` kernels, target ratio `max(y) / min(y)` from 1.5
  to 4.9e3, N = 80), `alpha`, `alpha*`, `b`, the fitted values and the
  predictions are bit-identical to 0.1.0 (checked on one machine). A finite
  target whose `max(y) / min(y)` exceeds about 1e18 made the SMO core convert
  an out-of-range floating-point value to an integer, which was undefined
  behaviour; the value is now saturated, so results for such a target may
  differ from 0.1.0.
* `psvr_rmspe()` (both the plain and the symmetric model) now refuses a
  non-finite entry in `X`, or a kernel that overflows, with the same error as
  `psvr_mape()`. Previously it returned a fit whose dual variables and bias
  were all `NaN`, because `solve()` does not fail on a non-finite system, and
  `predict()` then returned `NaN` everywhere. Fits on finite input are
  unchanged.
* The "Getting started" vignette now draws the Model 1 plot title with
  plotmath, so the plots render on graphics devices that cannot convert
  non-ASCII characters. No change to the package's functions or results.

# psvr 0.1.0

Initial CRAN release.

`psvr` fits support vector regression models that optimise percentage-error
losses directly, for problems where targets are strictly positive and relative
accuracy matters more than absolute accuracy. Classical SVR minimises
absolute-error losses, which weight a fixed error equally at every scale. The
derivations are in Benavides-Herrera et al. (2026)
<doi:10.3390/math14101679>.

* Two fitters: `psvr_mape()`, an epsilon-SVR with MAPE loss, and
  `psvr_rmspe()`, a least-squares SVR with RMSPE loss. On either,
  `sym_type = "even"` or `"odd"` selects the symmetric-kernel variant, giving
  four models in total. All require `y > 0`, which is validated at fit time.
* MAPE fits are solved by a built-in SMO algorithm implemented in C++, with the
  'osqp' quadratic-programming backend available through `solver = "osqp"`.
  RMSPE fits solve an augmented linear system in base R.
* `make_kernel()` builds RBF, linear and polynomial kernels, evaluated by
  compiled code; `sigma_heuristic()` supplies a median-distance bandwidth.
  User-written kernel closures are also accepted.
* `predict()`, `fitted()`, `residuals()`, `coef()`, `summary()` and `print()`
  methods for all four fit classes.
* tidymodels integration: six parsnip specifications — `psvr_mape_rbf()`,
  `psvr_mape_poly()`, `psvr_mape_linear()` and the three `psvr_rmspe_*()`
  counterparts — registered under the `"psvr"` engine, with `sym_type` as a
  tunable argument rather than a separate specification.
* dials parameters calibrated for percentage-error models, whose useful ranges
  differ from the absolute-error defaults: `cost_psvr()`,
  `cost_psvr_ls_data()`, `margin_percentage()`, `rbf_sigma_psvr()`,
  `rbf_sigma_psvr_data()` and `sym_type_param()`; plus `psvr_option_add()` and
  `psvr_option_add_cost_ls()` to apply data-driven ranges across a workflow set.
* `psvr_cv()` runs fold-wise MAPE fits, reusing the kernel matrix across folds
  and warm-starting each fold from the previous one.

Known limitation: on some problems the built-in SMO solver reaches `max_iter`
without converging; it warns, and `converged` on the returned fit is `FALSE`.
This was first observed with linear and polynomial kernels, but it also occurs
with the RBF kernel, so the kernel does not determine the behaviour and no
other predictor of it has been established. Check `converged` on the returned
fit, and use `solver = "osqp"` where the SMO loop does not converge.

## Relationship to the archived v0.0.2

This is the first CRAN release, but not the first published version. Version
0.0.2 is archived on Zenodo (<doi:10.5281/zenodo.19935781>) and is the version
the accompanying *Mathematics* paper was computed against. The user-facing API
has changed since then. Readers reproducing the paper should install the
archived v0.0.2 rather than this release.
