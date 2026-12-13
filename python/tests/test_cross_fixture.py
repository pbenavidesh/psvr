"""The cross-implementation guarantee (CROSS_IMPL.md) against COMMITTED R output: no R at run time.

crossimpl/run.py produced psvr_fixtures_cross.* from the live R package (and its CI job re-checks that the fixture
is not stale). Here the Python side is fit on the same committed inputs and judged by agreement.judge_case, the
same function the live gate uses. Every case is a hard assertion; the non-converged SMO cases are outside the
guarantee and are counted, not skipped (test_cross_fixture_inventory)."""
import json
from pathlib import Path

import numpy as np
import pytest

import agreement as ag

FX = Path(__file__).parent / "fixtures"
META = json.loads((FX / "psvr_fixtures_cross.json").read_text())
IN, ROUT = np.fromfile(FX / "psvr_fixtures_cross.in.bin", "<f8"), np.fromfile(FX / "psvr_fixtures_cross.r.bin", "<f8")
HYPER = META["inputs"]["hyper"]


def _arr(buf, e):
    n = int(np.prod(e["shape"]))
    m = buf[e["offset"] // 8: e["offset"] // 8 + n]
    return np.asfortranarray(m.reshape(e["shape"], order="F")) if len(e["shape"]) > 1 else m.copy()


def _case(i):
    c = META["inputs"]["cases"][i]
    return dict(id=c["id"], model=c["model"], a=c["a"], kernel=c["kernel"], rho=c["rho"], seed=c["seed"],
                **{k: _arr(IN, c[k]) for k in ("X", "y", "Xnew", "ynew")})


def _ref(i):
    e = META["r_out"][i]
    return {k: (ROUT[v["offset"] // 8: v["offset"] // 8 + v["n"]].copy() if isinstance(v, dict) else v)
            for k, v in e.items()}


IDS = [c["id"] for c in META["inputs"]["cases"]]


@pytest.mark.parametrize("i", range(len(IDS)), ids=IDS)
def test_python_agrees_with_committed_r(i, report):
    c, ref = _case(i), _ref(i)
    assert ref["id"] == c["id"]
    row, fails = ag.judge_case(c, ref, HYPER)
    report("cross-implementation (committed R output)", case=c["id"], tier=row["tier"], use=row.get("use"),
           spread_pred=row["spread_pred"], dMAPE_test_pp=abs(row["mape_test_py"] - row["mape_test_R"]))
    assert not fails, fails


def test_cross_fixture_inventory():
    """Nothing silently dropped: 180 cases, all six models x three kernels x five rho_y; and the share of
    SMO fits that fall OUTSIDE the guarantee (not converged at max_iter) is recorded, not hidden."""
    assert len(IDS) == 180 and len(set(IDS)) == 180
    assert {c["model"] for c in META["inputs"]["cases"]} == {"mape", "rmspe"}
    conv = [bool(e["converged"]) for e, c in zip(META["r_out"], META["inputs"]["cases"]) if c["model"] == "mape"]
    print(f"\nSMO cases converged in R: {sum(conv)}/{len(conv)}  (the rest are outside the guarantee)")
    assert sum(conv) >= 40
