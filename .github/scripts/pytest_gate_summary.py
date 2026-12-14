#!/usr/bin/env python
"""Turn a pytest junit-xml into a job summary, and fail the job if the Python baseline gates did not RUN.

Why this exists (PSVR_STATUS.md 22.2.2): `test_py_baseline.py` SKIPS, loudly, off its tier (non-x86-64, no AVX2/FMA)
instead of inventing a tolerance. A skip is green. A green job that skipped the regression gate and a green job that ran
it must be distinguishable, so this script (a) writes the per-gate passed/skipped/failed counts and every skip reason
into $GITHUB_STEP_SUMMARY, and (b) exits non-zero when any baseline gate has a skipped, failed or absent test, or when
there are fewer than the expected number of tests. A runner that moves to a host where the gate cannot run goes RED here,
with the reason in the summary, rather than quietly green.

    pytest_gate_summary.py JUNIT_XML --tier floor|current [--expect-skipped N]

--expect-skipped N: fail unless the whole suite skipped exactly N tests (used at the pinned floor tier, where nothing
may skip; at the unpinned current tier the count moves with scikit-learn, so it is only reported).
"""
from __future__ import annotations

import argparse
import collections
import os
import sys
import xml.etree.ElementTree as ET

# The baseline gates and the minimum number of tests each must have RUN (= passed). 90 MAPE cases, 180 cases; the one
# liveness test of the alien-core gate (loaded core read back, BLAS components differ from Haswell). These are counts of
# assertions EXECUTED, not of assertions CAPABLE of failing: of the 90 MAPE cases, 19 show no fitted/pred difference between
# Nehalem and Haswell (10 structurally blind + 9 short fits), so the alien-core gate is shown capable of failing on 71.
GATES = {"test_smo_channel_unpinned": 90, "test_smo_channel_alien_core": 90, "test_alien_core_gate_is_not_vacuous": 1,
         "test_blas_channel_pinned": 180}
FILE = "test_py_baseline"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("junit")
    ap.add_argument("--tier", required=True)
    ap.add_argument("--expect-skipped", type=int, default=None)
    a = ap.parse_args()

    cases = list(ET.parse(a.junit).getroot().iter("testcase"))
    tot = collections.Counter()
    per = {g: collections.Counter() for g in GATES}
    reasons = collections.Counter()
    for c in cases:
        out = ("skipped" if c.find("skipped") is not None else
               "failed" if (c.find("failure") is not None or c.find("error") is not None) else "passed")
        tot[out] += 1
        if out == "skipped":
            reasons[((c.find("skipped").get("message") or "").strip(), c.get("classname", "").split(".")[-1])] += 1
        base = c.get("name", "").split("[")[0]
        if c.get("classname", "").split(".")[-1] == FILE and base in per:
            per[base][out] += 1

    problems = []
    for g, need in GATES.items():
        p = per[g]
        if p["passed"] < need or p["skipped"] or p["failed"]:
            problems.append(f"{g}: passed {p['passed']} (need {need}), skipped {p['skipped']}, failed {p['failed']}")
    if a.expect_skipped is not None and tot["skipped"] != a.expect_skipped:
        problems.append(f"suite skipped {tot['skipped']} tests, expected exactly {a.expect_skipped} at the {a.tier} tier")

    # The baseline can be redirected with PSVR_BASELINE_DIR, which leaves no diff: say where it came from, always.
    redirect = os.environ.get("PSVR_BASELINE_DIR")
    src = (f"**REDIRECTED by env PSVR_BASELINE_DIR = `{redirect}`**" if redirect else "committed default (python/tests/fixtures)")
    md = [f"### Python suite, {a.tier} tier", "", f"Baseline directory: {src}", "",
          f"**{tot['passed']} passed, {tot['failed']} failed, {tot['skipped']} skipped** "
          f"({len(cases)} tests)", "",
          "| baseline gate (test_py_baseline.py) | passed | skipped | failed | needed |", "|---|---|---|---|---|"]
    md += [f"| `{g}` | {per[g]['passed']} | {per[g]['skipped']} | {per[g]['failed']} | {need} |" for g, need in GATES.items()]
    md += ["", "**Skip reasons (all files):**" if reasons else "**No test skipped.**"]
    md += [f"- {n} x `{f}`: {m}" for (m, f), n in reasons.most_common()]
    md += ["", ("**GATE DID NOT RUN, or failed:**\n" + "\n".join(f"- {p}" for p in problems)) if problems
           else "**The baseline gates all ran (none skipped, none failed).**"]
    text = "\n".join(md) + "\n"
    print(text)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as fh:
            fh.write(text)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
