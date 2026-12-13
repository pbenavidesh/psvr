#!/usr/bin/env python
"""DIAGNOSTIC (PSVR_STATUS.md section 24, round 4, Task 2b). Compares a diag.json at max_iter 1e6 with one at a smaller cap
(same inputs, same environment) and reports what the cap moves. Reads two files, writes nothing, asserts nothing.
    python crossimpl/diag_maxiter.py REF_1e6.json CAP.json"""
import json
import sys

ref = json.load(open(sys.argv[1])); cap = json.load(open(sys.argv[2]))
M = cap.get("max_iter") or 100000
R = {r["id"]: r for r in ref["cases"] if r["model"] == "mape"}
C = {r["id"]: r for r in cap["cases"] if r["model"] == "mape"}
print(f"ref: {sys.argv[1]}  (max_iter {ref.get('max_iter', 'n/a (1e6, pre-flag)')}, inputs {ref['inputs_bin_sha256'][:8]})")
print(f"cap: {sys.argv[2]}  (max_iter {M}, inputs {cap['inputs_bin_sha256'][:8]})   MAPE cases {len(R)} / {len(C)}")
conv_both = [i for i, r in R.items() if r["converged_R"] and r["converged_py"]]
movers = [i for i in conv_both if max(R[i]["iter_R"], R[i]["iter_py"]) >= M]
surv = [i for i in conv_both if i not in movers]
straddle = [i for i, r in R.items() if min(r["iter_R"], r["iter_py"]) < M <= max(r["iter_R"], r["iter_py"])]
flagdis = [i for i, r in C.items() if r["converged_R"] != r["converged_py"]]
print(f"\nconverged on both sides at 1e6: {len(conv_both)};  predicted movers (max iter >= {M}): {len(movers)} "
      f"({sum(R[i]['kernel']=='rbf' for i in movers)} RBF);  straddlers: {len(straddle)};  survivors: {len(surv)}")
moved_obs = [i for i in conv_both if not (C[i]["converged_R"] and C[i]["converged_py"])]
print(f"OBSERVED: converged-both at 1e6 and not at the cap: {len(moved_obs)};  set equals predicted movers: {sorted(moved_obs) == sorted(movers)}")
print(f"flag disagreements at the cap: {len(flagdis)};  capped on both sides at the cap: "
      f"{sum((not r['converged_R']) and (not r['converged_py']) for r in C.values())}")
at_cap = [i for i, r in C.items() if not r["converged_R"] and not r["converged_py"]]
print(f"capped cases stopping at exactly {M} on both sides: {sum(C[i]['iter_R']==M and C[i]['iter_py']==M for i in at_cap)} / {len(at_cap)}")
same = [i for i in surv if R[i]["r_sha"] == C[i]["r_sha"] and R[i]["py_sha"] == C[i]["py_sha"]]
print(f"survivors with r_sha AND py_sha identical to the 1e6 run: {len(same)} / {len(surv)}")
# also every case converged at the cap (any kernel): identical?
conv_cap = [i for i, r in C.items() if r["converged_R"] and r["converged_py"]]
print(f"cases converged on both sides at the cap: {len(conv_cap)};  identical to 1e6 (r_sha & py_sha, iter): "
      f"{sum(R[i]['r_sha']==C[i]['r_sha'] and R[i]['py_sha']==C[i]['py_sha'] and R[i]['iter_R']==C[i]['iter_R'] and R[i]['iter_py']==C[i]['iter_py'] for i in conv_cap)}")
su = [(C[i]["use"], i) for i in conv_cap if C[i]["use"] is not None and C[i]["kernel"] == "rbf"]
print(f"max use among still-converged RBF cases: {max(su)[0]:.5f} ({max(su)[1]}); n = {len(su)};  at 1e6 over the same ids: "
      f"{max(R[i]['use'] for _, i in su):.5f}")
f = "mape-none-rbf-rho4900-s1"
print(f"\n{f}: 1e6: iter R/py {R[f]['iter_R']}/{R[f]['iter_py']} use {R[f]['use']}   cap: iter R/py {C[f]['iter_R']}/{C[f]['iter_py']} "
      f"conv {C[f]['converged_R']}/{C[f]['converged_py']} use {C[f]['use']}  tier: {C[f]['tier']}")
print(f"violations at the cap: {len(cap['violations'])}")
dv = [(max(C[i]['use'], 0), i) for i in conv_cap if C[i]['use'] is not None and C[i]['iter_R'] != C[i]['iter_py']]
print(f"diverged (iter_R != iter_py) converged RBF-with-envelope cases at the cap: {len(dv)}; max use among them: "
      f"{max(dv)[0] if dv else None}")
