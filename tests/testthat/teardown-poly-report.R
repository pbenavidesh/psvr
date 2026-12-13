# One line per test run: the largest polynomial-parity deviation observed and the bound it is judged by.
# Recorded by expect_poly_parity() (helper-fp-tiers.R); this file only reports, it asserts nothing, so PASS / SKIP
# counts are unaffected. Silent when no poly parity case ran (every skip_on_cran() job, i.e. NOT_CRAN != "true").
#
# Two channels, because a PASSING `R CMD check` discards test output: message() reaches the local console and a
# failing CI log; the GitHub step summary (GITHUB_STEP_SUMMARY, set by Actions) is the one that shows on a green job.
local({
  o <- .psvr_poly_obs
  if (o$calls > 0L) {
    line <- sprintf(
      "poly parity headroom [%s; %s]: max element-wise relative deviation %.3e (%.2f ULP at 2^-52) vs bound %.1e (%.0f%% used), %d comparisons, %.0f elements, worst: %s",
      R.version$platform, R.version.string, o$max_rel, o$max_rel / 2^-52, PSVR_POLY_TOL,
      100 * o$max_rel / PSVR_POLY_TOL, o$calls, o$elements, o$worst)
    message(line)
    sm <- Sys.getenv("GITHUB_STEP_SUMMARY", "")
    if (nzchar(sm)) try(cat("\n", line, "\n", file = sm, append = TRUE, sep = ""), silent = TRUE)
  }
})
