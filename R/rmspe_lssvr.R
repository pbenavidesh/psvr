#' Fit LS-SVR with RMSPE loss (Model 3) — internal
#'
#' Internal fitter for the RMSPE LS-SVR family. Use [psvr_rmspe()] instead.
#' Returns the `psvr_rmspe` shape, which is what [psvr_rmspe()] and the parsnip
#' engine fit wrappers both return.
#'
#' @param X,y,kernel,gamma,precondition See [psvr_rmspe()] for the full
#'   semantics of each argument, including the `diag(1/y)` preconditioner that
#'   flattens the target-weighted diagonal to a constant before the solve.
#'
#' @return A list of class `"psvr_rmspe"`.
#'
#' @keywords internal
.fit_rmspe <- function(X, y, kernel, gamma, precondition = "auto") {
  X <- as.matrix(X)
  y <- as.numeric(y)
  .validate_y_positive(y)
  if (gamma <= 0) stop("`gamma` must be positive")

  use_precond <- .resolve_precondition(precondition, y)

  N <- nrow(X)
  .warn_large_n(N)

  Omega <- kernel_matrix(kernel, X)
  # base::solve() does not fail on NaN / Inf: it returns an all-NaN solution.
  .validate_omega_finite(Omega)
  diag(Omega) <- diag(Omega) + 1e-6           # Tikhonov jitter for PD-ness

  if (use_precond) {
    P     <- 1 / y
    Omega <- (P %o% P) * Omega                # PΩP
    diag(Omega) <- diag(Omega) + 1 / gamma    # constant-diagonal regularization
    border <- P                               # (P 1) in border / row
    rhs_y  <- P * y                           # = rep(1, N)
  } else {
    diag(Omega) <- diag(Omega) + y^2 / gamma  # add YΓ to diagonal in place
    border <- rep(1, N)                       # legacy 1ᵀ borders
    rhs_y  <- y
  }

  # Augmented (N+1)×(N+1) bordered system
  A <- matrix(0.0, N + 1L, N + 1L)
  A[1L, 2L:(N + 1L)] <- border        # top row:    [0, borderᵀ]
  A[2L:(N + 1L), 1L] <- border        # left col:   [0; border]
  A[2L:(N + 1L), 2L:(N + 1L)] <- Omega

  rhs <- c(0.0, rhs_y)

  sol <- solve(A, rhs)

  alpha <- sol[2L:(N + 1L)]
  if (use_precond) alpha <- alpha / y         # recover α = ᾱ / y

  # ---- Training fitted values ----
  # The solved system is (Ω + 1e-6·I + YΓ)α + b·1 = y, so
  #   f(xk) = (Ωα)[k] + b = yk - (1e-6 + yk²/Γ)·αk
  # by KKT stationarity. O(N), and no matvec: `Omega` has been destructively
  # modified above (jitter, YΓ, and the PΩP rescaling under preconditioning),
  # so it is no longer the raw kernel matrix predict() uses. The identity
  # holds unchanged in the preconditioned branch — see .fit_rmspe docs.
  fitted_values <- y - (1e-6 + y^2 / gamma) * alpha

  structure(
    list(
      alpha                = alpha,
      b                    = sol[1L],
      X_train              = X,
      y_train              = y,              # length N — for fitted()/residuals()
      fitted_values        = fitted_values,  # length N
      kernel               = kernel,
      gamma                = gamma,
      n_train              = N,
      p_train              = ncol(X),
      precondition_applied = use_precond
    ),
    class = "psvr_rmspe"
  )
}

#' Predict from a fitted LS-SVR with RMSPE model
#'
#' Method dispatched on the `"psvr_rmspe"` class, which both [psvr_rmspe()] and
#' the parsnip engine fit wrappers return.
#'
#' @param object An object of class `"psvr_rmspe"`, as returned by
#'   [psvr_rmspe()] with `sym_type = "none"` or by the parsnip engine fit
#'   wrappers (see [psvr-fit-wrappers]; `sym_type = "even"` or `"odd"` yields
#'   `"psvr_rmspe_sym"` instead). Unwrap a parsnip fit with
#'   [parsnip::extract_fit_engine()] to obtain it.
#' @param newdata Numeric matrix of new inputs, one observation per row
#'   (\eqn{M \times p}{M x p}).
#' @param ... Ignored.
#'
#' @return Numeric vector of length M with predicted values.
#'
#' @export
predict.psvr_rmspe <- function(object, newdata, ...) {
  newdata <- as.matrix(newdata)
  p <- ncol(newdata)
  if (p != object$p_train)
    stop(sprintf("newdata has %d column%s but model was trained on %d",
                 p, if (p == 1L) "" else "s", object$p_train))
  Kb <- kernel_matrix(object$kernel, object$X_train, newdata)
  as.numeric(colSums(object$alpha * Kb) + object$b)
}

#' Print method for psvr_rmspe objects
#'
#' @param x An object of class `"psvr_rmspe"`.
#' @param ... Ignored.
#'
#' @return `x`, invisibly.
#'
#' @export
print.psvr_rmspe <- function(x, ...) {
  ki    <- attr(x$kernel, "kernel_info")
  kdesc <- .kernel_desc(ki)
  cat(sprintf(
    "\nLS-SVR with RMSPE loss  [psvr_rmspe]\n\n  Kernel:        %s\n  Gamma:         %g\n  Training obs.: %d\n",
    kdesc, x$gamma, x$n_train
  ))
  if (isTRUE(x$precondition_applied)) {
    cat("  Preconditioner: applied (diag(1/y) symmetric rescaling)\n")
  }
  cat("\n")
  invisible(x)
}

#' Extract coefficients from a psvr_rmspe model
#'
#' @param object An object of class `"psvr_rmspe"`.
#' @param ... Ignored.
#'
#' @return A named list with components:
#'   \describe{
#'     \item{`alpha`}{Dual variables / Lagrange multipliers (length N).}
#'     \item{`b`}{Bias term.}
#'     \item{`support_data`}{Training input matrix (all N observations).}
#'   }
#'   Three components, against five for the MAPE classes ([coef.psvr_mape()]):
#'   LS-SVR has no `alpha_star` and no pruned `beta`, and they are **not**
#'   materialised as `NULL`. So `names(coef(fit))` depends on the model family,
#'   which is a decision rather than an oversight -- each class is
#'   family-specific, and inventing empty slots to make the two agree would add
#'   structure with nothing to inherit it from. `$alpha_star` and `$beta` yield
#'   `NULL` on both, so every accessor still agrees.
#'
#' @section Renamed in 0.0.2.9011:
#' `support_data` was named `X_sv`. LS-SVR performs no pruning — every training
#' point contributes to `f(x)` — so there are no support vectors to name: it was
#' an epsilon-SVR name on an LS-SVR value. The value is unchanged.
#'
#' @export
coef.psvr_rmspe <- function(object, ...) {
  list(alpha = object$alpha, b = object$b, support_data = object$X_train)
}
