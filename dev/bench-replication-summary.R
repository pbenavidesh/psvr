## Analysis of the replication campaign (instruments A and B).  Reads the raw
## .rds / .json outputs, writes dev/bench_replication.rds (everything, with the
## platform record) and a human-readable table (dev/bench_replication_summary.md).
##
## Usage: Rscript dev/bench-replication-summary.R --iter A_iter.rds [--time A_time.rds]
##          [--freeze B_freeze.rds] [--tolrule B_tolrule.json] [--out dev/bench_replication.rds]
##          [--md dev/bench_replication_summary.md]
##
## Conventions (fixed before the run, see PSVR_STATUS.md):
##  * warm/cold ratios are over the NINE folds 2..10 on both sides; the ten-fold
##    cumulative form is also given and labelled, because the published 1.949 /
##    1.755 are ten-fold figures.
##  * dispersion = sd over seeds; interval = t-interval of the mean over seeds
##    (S = n seeds); for ratios the mean of per-seed ratios is used.
##  * "pass accuracy" = geometric mean over the evaluated folds of per-fold
##    dist = max_k |f - f*| / y_k; matched-accuracy iterations are read off a
##    cell's tolerance ladder by log-log linear interpolation at the accuracy the
##    reference arm reaches at the shipped tol 1e-3.

a <- commandArgs(trailingOnly = TRUE)
o <- list(iter = NULL, time = NULL, freeze = NULL, tolrule = NULL, out = "dev/bench_replication.rds",
          md = "dev/bench_replication_summary.md")
for (i in seq(1, length(a), by = 2)) o[[sub("^--", "", a[i])]] <- a[i + 1L]

options(width = 260)
TOL0 <- 1e-3
ci <- function(x) {
  x <- x[is.finite(x)]; n <- length(x); m <- mean(x); s <- if (n > 1) sd(x) else NA_real_
  h <- if (n > 1) qt(0.975, n - 1) * s / sqrt(n) else NA_real_
  c(n = n, mean = m, sd = s, lo = m - h, hi = m + h, halfwidth = h, median = median(x))
}
key <- function(id, tol) sprintf("%s_t%g", id, tol)
cellget <- function(r, id, tol = TOL0) r$cells[[key(id, tol)]]
fsel <- function(v, nine) if (nine) v[2:10] else v
isum <- function(r, id, tol = TOL0, nine = FALSE) sum(fsel(cellget(r, id, tol)$iter, nine))
gacc <- function(r, id, tol = TOL0, nine = FALSE) exp(mean(log(pmax(fsel(cellget(r, id, tol)$dist, nine), 1e-16))))

## iterations of cell `id` at the accuracy target `target` (log-log interpolation along the ladder)
iter_at_acc <- function(r, id, target, tols, nine) {
  it <- vapply(tols, function(t) isum(r, id, t, nine), 0)
  ac <- vapply(tols, function(t) gacc(r, id, t, nine), 0)
  o <- order(ac); ac <- ac[o]; it <- it[o]
  if (target < min(ac) || target > max(ac)) return(NA_real_)
  exp(approx(log(ac), log(it), xout = log(target), ties = mean)$y)
}

summ_A <- function(d) {
  it <- d$iter; tols <- d$grid$tols; out <- list()
  for (N in d$grid$N) {
    R <- Filter(function(r) r$N == N, it)
    add <- function(name, f) { v <- vapply(R, f, 0); out[[length(out) + 1L]] <<- data.frame(N = N, quantity = name, t(ci(v)), check.names = FALSE) }
    ## --- iteration ratios at matched TOLERANCE (shipped tol 1e-3)
    add("warm/cold iters, folds 2-10, bk4 OFF", function(r) isum(r, "w1_b0", nine = TRUE) / isum(r, "w0_b0", nine = TRUE))
    add("warm/cold iters, folds 2-10, bk4 ON",  function(r) isum(r, "w1_b1", nine = TRUE) / isum(r, "w0_b1", nine = TRUE))
    add("cold iters: bk4 OFF / bk4 ON (block-k4 reduction factor), 10 folds", function(r) isum(r, "w0_b0") / isum(r, "w0_b1"))
    add("2x2 B0/B1 (warm alone), 10-fold cum.",       function(r) isum(r, "w0_b0") / isum(r, "w1_b0"))
    add("2x2 B0/B2 (bk4 alone), 10-fold cum.",        function(r) isum(r, "w0_b0") / isum(r, "w0_b1"))
    add("2x2 B0/B3 (combined), 10-fold cum.",         function(r) isum(r, "w0_b0") / isum(r, "w1_b1"))
    add("2x2 B2/B3 (warm marginal on bk4), 10-fold",  function(r) isum(r, "w0_b1") / isum(r, "w1_b1"))
    add("2x2 B0/B3 nine-fold form (folds 2-10)",      function(r) isum(r, "w0_b0", nine = TRUE) / isum(r, "w1_b1", nine = TRUE))
    add("gap: (B0/B3)/((B0/B1)(B0/B2)) - 1, 10-fold",  function(r) (isum(r, "w0_b0") / isum(r, "w1_b1")) /
                                                        ((isum(r, "w0_b0") / isum(r, "w1_b0")) * (isum(r, "w0_b0") / isum(r, "w0_b1"))) - 1)
    ## --- accuracy at the shipped tolerance
    add("dist (geo-mean over 10 folds), cell w0_b0, tol 1e-3", function(r) gacc(r, "w0_b0"))
    add("dist, cell w0_b1 (bk4 ON, cold) / dist w0_b0",        function(r) gacc(r, "w0_b1") / gacc(r, "w0_b0"))
    add("dist, folds 2-10, warm bk4 OFF / cold bk4 OFF",       function(r) gacc(r, "w1_b0", nine = TRUE) / gacc(r, "w0_b0", nine = TRUE))
    add("dist, folds 2-10, warm bk4 ON / cold bk4 ON",         function(r) gacc(r, "w1_b1", nine = TRUE) / gacc(r, "w0_b1", nine = TRUE))
    add("dist, B0 / B3 (combined arm), 10 folds",              function(r) gacc(r, "w0_b0") / gacc(r, "w1_b1"))
    ## --- iteration ratios at matched ACCURACY (reference arm at tol 1e-3)
    mm <- function(name, num_id, den_id, nine) add(name, function(r) {
      tgt <- gacc(r, num_id, TOL0, nine)
      isum(r, num_id, TOL0, nine) / iter_at_acc(r, den_id, tgt, tols, nine) })
    mm("MATCHED-ACC warm/cold iters, folds 2-10, bk4 OFF (cold/warm speedup, cold = reference)", "w0_b0", "w1_b0", TRUE)
    mm("MATCHED-ACC warm/cold iters, folds 2-10, bk4 ON  (cold/warm speedup, cold = reference)", "w0_b1", "w1_b1", TRUE)
    mm("MATCHED-ACC block-k4 reduction factor (cold; bk4 OFF is the reference)", "w0_b0", "w0_b1", FALSE)
    mm("MATCHED-ACC 2x2 B0/B3 combined (B0 is the reference)", "w0_b0", "w1_b1", FALSE)
    add("rho_y of the fixture", function(r) r$rho_y)
    add("ref solves converged (share of 10 folds)", function(r) mean(r$ref_conv))
    add("cell-folds converged, tol 1e-3 (share of 40)", function(r) mean(unlist(lapply(c("w0_b0", "w1_b0", "w0_b1", "w1_b1"), function(i) cellget(r, i)$conv))))
    add("max per-fold iterations at tol 1e-3 (cap shipped = 1e5)", function(r) max(unlist(lapply(c("w0_b0", "w1_b0", "w0_b1", "w1_b1"), function(i) cellget(r, i)$iter))))
  }
  do.call(rbind, out)
}

summ_time <- function(dt, di) {
  out <- list(); runs_all <- list()
  for (N in unique(vapply(dt$time, `[[`, 0L, "N"))) {
    R <- Filter(function(x) x$N == N, dt$time)
    med <- function(x, id) median(vapply(Filter(function(o) o$cell == id, x$runs), `[[`, 0, "wall"))
    add <- function(name, f) { v <- vapply(R, f, 0); out[[length(out) + 1L]] <<- data.frame(N = N, quantity = name, t(ci(v)), check.names = FALSE) }
    add("wall (s), cold bk4 OFF (w0_b0), median of reps",   function(x) med(x, "w0_b0"))
    add("wall (s), warm bk4 OFF (w1_b0)",                   function(x) med(x, "w1_b0"))
    add("wall (s), cold bk4 ON  (w0_b1)",                   function(x) med(x, "w0_b1"))
    add("wall (s), warm bk4 ON  (w1_b1)",                   function(x) med(x, "w1_b1"))
    add("wall B0/B1 (warm alone)",       function(x) med(x, "w0_b0") / med(x, "w1_b0"))
    add("wall B0/B2 (bk4 alone)",        function(x) med(x, "w0_b0") / med(x, "w0_b1"))
    add("wall B0/B3 (combined)",         function(x) med(x, "w0_b0") / med(x, "w1_b1"))
    add("wall B2/B3 (warm marginal on bk4)", function(x) med(x, "w0_b1") / med(x, "w1_b1"))
    add("max rep spread (max-min)/median over cells", function(x) max(vapply(c("w0_b0", "w1_b0", "w0_b1", "w1_b1"), function(id) {
      w <- vapply(Filter(function(o) o$cell == id, x$runs), `[[`, 0, "wall"); (max(w) - min(w)) / median(w) }, 0)))
    ident <- unlist(lapply(R, `[[`, "iter_identical"))
    out[[length(out) + 1L]] <- data.frame(N = N, quantity = sprintf("DETERMINISM gate: iteration vectors identical across reps and to iter pass: %d / %d", sum(ident), length(ident)),
                                          n = length(ident), mean = mean(ident), sd = NA, lo = NA, hi = NA, halfwidth = NA, median = NA, check.names = FALSE)
    ## per-iteration cost decomposition: per-fold seconds = a + b * iterations
    runs <- unlist(lapply(R, `[[`, "runs"), recursive = FALSE)
    fs <- unlist(lapply(runs, `[[`, "fold_sec")); itn <- unlist(lapply(runs, `[[`, "iter"))
    f <- lm(fs ~ itn)
    out[[length(out) + 1L]] <- data.frame(N = N, quantity = sprintf("per-fold solver sec = a + b*iter : a = %.4f s, b = %.3f us/iter, R2 = %.2f", coef(f)[1], coef(f)[2] * 1e6, summary(f)$r.squared),
                                          n = length(fs), mean = NA, sd = NA, lo = NA, hi = NA, halfwidth = NA, median = NA, check.names = FALSE)
  }
  do.call(rbind, out)
}

summ_freeze <- function(d) {
  rows <- do.call(rbind, lapply(d$res, function(r) do.call(rbind, lapply(r$cells, function(c)
    data.frame(seed = r$seed, rho_y = r$rho_y, freeze = c$freeze, tolrule = c$tolrule, tol = c$tol, iter = c$iter, conv = c$conv, dist = c$dist)))))
  g <- function(s, fr, tr, t, col = "iter") rows[[col]][rows$seed == s & rows$freeze == fr & rows$tolrule == tr & rows$tol == t]
  seeds <- unique(rows$seed); out <- list()
  add <- function(name, v) out[[length(out) + 1L]] <<- data.frame(quantity = name, t(ci(v)), check.names = FALSE)
  red <- function(fr0, tr0, fr1, tr1, t = TOL0, col = "iter") vapply(seeds, function(s) 1 - g(s, fr1, tr1, t, col) / g(s, fr0, tr0, t, col), 0)
  add("iteration reduction, F3->F4 bundle: (uniform,uniform) -> (asym,max), tol 1e-3  [published 24.7%]", red("uniform", "uniform", "asym", "max"))
  add("  Theorem 3 alone (freeze uniform -> asym), tolrule = uniform", red("uniform", "uniform", "asym", "uniform"))
  add("  Theorem 3 alone (freeze uniform -> asym), tolrule = max",     red("uniform", "max", "asym", "max"))
  add("  Theorem 8 alone (tolrule uniform -> max), freeze = uniform",  red("uniform", "uniform", "uniform", "max"))
  add("  Theorem 8 alone (tolrule uniform -> max), freeze = asym",     red("asym", "uniform", "asym", "max"))
  ## accuracy of the same contrasts: ratio of dist (new / old)
  dr <- function(fr0, tr0, fr1, tr1, t = TOL0) vapply(seeds, function(s) g(s, fr1, tr1, t, "dist") / g(s, fr0, tr0, t, "dist"), 0)
  add("dist ratio at tol 1e-3: bundle (asym,max) / (uniform,uniform)", dr("uniform", "uniform", "asym", "max"))
  add("dist ratio at tol 1e-3: freeze asym / uniform, tolrule max",   dr("uniform", "max", "asym", "max"))
  add("dist ratio at tol 1e-3: tolrule max / uniform, freeze asym",   dr("asym", "uniform", "asym", "max"))
  tols <- sort(unique(rows$tol))
  ## matched accuracy: iterations of the NEW arm at the accuracy the OLD arm reaches at 1e-3 (per seed, log-log along ladder)
  at_acc <- function(s, fr, tr, target) {
    it <- vapply(tols, function(t) g(s, fr, tr, t), 0); ac <- vapply(tols, function(t) g(s, fr, tr, t, "dist"), 0)
    o <- order(ac); if (target < min(ac) || target > max(ac)) return(NA_real_)
    exp(approx(log(ac[o]), log(it[o]), xout = log(target), ties = mean)$y)
  }
  mred <- function(fr0, tr0, fr1, tr1) vapply(seeds, function(s) 1 - at_acc(s, fr1, tr1, g(s, fr0, tr0, TOL0, "dist")) / g(s, fr0, tr0, TOL0), 0)
  add("MATCHED-ACC iteration reduction, bundle (uniform,uniform) -> (asym,max)", mred("uniform", "uniform", "asym", "max"))
  add("MATCHED-ACC iteration reduction, Theorem 3 alone (tolrule max)",           mred("uniform", "max", "asym", "max"))
  add("MATCHED-ACC iteration reduction, Theorem 8 alone (freeze asym)",           mred("asym", "uniform", "asym", "max"))
  add("rho_y of the fixtures", vapply(d$res, `[[`, 0, "rho_y"))
  add("shipped arm (asym,max) tol 1e-3: iterations", vapply(seeds, function(s) g(s, "asym", "max", TOL0), 0))
  add("references converged (share)", as.numeric(vapply(d$res, `[[`, NA, "ref_conv")))
  add("all arms converged at tol 1e-3 (share of seeds)", vapply(seeds, function(s) as.numeric(all(rows$conv[rows$seed == s & rows$tol == TOL0])), 0))
  do.call(rbind, out)
}

summ_tolrule <- function(j) {
  rows <- do.call(rbind, lapply(j$rows, as.data.frame)); rows$it <- rows$it1 + rows$it2   # both perturbed solves pooled, as in 18.2
  rhos <- sort(unique(rows$rho)); out <- list()
  for (rho in rhos) {
    R <- rows[rows$rho == rho, ]
    seeds <- sort(unique(R$seed))
    for (rule in c("uniform", "min")) {
      gg <- function(s, ru, t, col) R[[col]][R$seed == s & R$rule == ru & R$tol == t]
      itr <- vapply(seeds, function(s) gg(s, rule, 1e-3, "it") / gg(s, "max", 1e-3, "it"), 0)            # > 1: costs more than shipped
      dr  <- vapply(seeds, function(s) gg(s, rule, 1e-3, "dist") / gg(s, "max", 1e-3, "dist"), 0)         # < 1: more accurate than shipped
      ## matched accuracy: iterations the rule needs to reach the shipped rule's accuracy at 1e-3, relative to shipped's iterations
      tols <- sort(unique(R$tol))
      mt <- vapply(seeds, function(s) {
        it <- vapply(tols, function(t) gg(s, rule, t, "it"), 0); ac <- vapply(tols, function(t) gg(s, rule, t, "dist"), 0)
        o <- order(ac); tgt <- gg(s, "max", 1e-3, "dist")
        if (tgt < min(ac) || tgt > max(ac)) return(NA_real_)
        exp(approx(log(ac[o]), log(it[o]), xout = log(tgt), ties = mean)$y) / gg(s, "max", 1e-3, "it") }, 0)
      out[[length(out) + 1L]] <- data.frame(rho = rho, rule = rule, quantity = "iters(rule)/iters(max) at tol 1e-3", t(ci(itr)), check.names = FALSE)
      out[[length(out) + 1L]] <- data.frame(rho = rho, rule = rule, quantity = "dist(rule)/dist(max) at tol 1e-3 (median per seed ratio, mean over seeds)", t(ci(dr)), check.names = FALSE)
      out[[length(out) + 1L]] <- data.frame(rho = rho, rule = rule, quantity = "MATCHED-ACC iters(rule at shipped accuracy)/iters(max at 1e-3)", t(ci(mt)), check.names = FALSE)
    }
  }
  do.call(rbind, out)
}

res <- list(call = commandArgs(trailingOnly = TRUE), when = format(Sys.time(), tz = "UTC", usetz = TRUE))
md <- c("# Replication campaign: summary (generated by dev/bench-replication-summary.R)", "")
fmt <- function(df) {
  df[] <- lapply(df, function(c) if (is.numeric(c)) signif(c, 4) else c)
  capture.output(print(df, row.names = FALSE, right = FALSE))
}
if (!is.null(o$iter)) {
  d <- readRDS(o$iter); res$A_iter <- d; res$A_iter_summary <- summ_A(d)
  md <- c(md, "## Instrument A, iteration/accuracy pass", "", "```", sprintf("platform: %s", paste(names(d$platform), unlist(d$platform), sep = "=", collapse = " | ")), "```", "", "```", fmt(res$A_iter_summary), "```", "")
}
if (!is.null(o$time)) {
  dt <- readRDS(o$time); res$A_time <- dt; res$A_time_summary <- summ_time(dt, d)
  md <- c(md, "## Instrument A, timing pass (pinned, serial)", "", "```", sprintf("platform: %s", paste(names(dt$platform), unlist(dt$platform), sep = "=", collapse = " | ")), "```", "", "```", fmt(res$A_time_summary), "```", "")
}
if (!is.null(o$freeze)) {
  df <- readRDS(o$freeze); res$B_freeze <- df; res$B_freeze_summary <- summ_freeze(df)
  md <- c(md, "## Instrument B, freeze rule x tolerance rule, N = 200 (R scratch core)", "", "```", fmt(res$B_freeze_summary), "```", "")
}
if (!is.null(o$tolrule)) {
  j <- jsonlite::fromJSON(o$tolrule, simplifyVector = FALSE); res$B_tolrule <- j; res$B_tolrule_summary <- summ_tolrule(j)
  md <- c(md, "## Instrument B, per-pair tolerance rule (Python scratch core, 18.2 harness)", "", sprintf("gate: %s", jsonlite::toJSON(j$gate, auto_unbox = TRUE)), "", "```", fmt(res$B_tolrule_summary), "```", "")
}
saveRDS(res, o$out); writeLines(md, o$md)
cat(md, sep = "\n")
