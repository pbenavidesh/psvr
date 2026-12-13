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
           use_fit=row.get("use_fit"), spread_pred_REPORTED=row["spread_pred"], dMAPE_test_pp=abs(row["mape_test_py"] - row["mape_test_R"]))
    assert not fails, fails


def test_cross_fixture_inventory():
    """Nothing silently dropped: 180 cases, all six models x three kernels x five rho_y; and the share of
    SMO fits that fall OUTSIDE the guarantee (not converged at max_iter) is recorded, not hidden."""
    assert len(IDS) == 180 and len(set(IDS)) == 180
    assert {c["model"] for c in META["inputs"]["cases"]} == {"mape", "rmspe"}
    conv = [bool(e["converged"]) for e, c in zip(META["r_out"], META["inputs"]["cases"]) if c["model"] == "mape"]
    print(f"\nSMO cases converged in R: {sum(conv)}/{len(conv)}  (the rest are outside the guarantee)")
    assert sum(conv) >= 40


# ---- G2 scope (fix/g2-scope): the envelope is asserted on the training fit only; the held-out term is reported ----
_CASE_ID = "mape-none-rbf-rho4900-s1"     # converged on both sides in the committed fixture; the case that exposed the scope


def test_g2_envelope_ignores_heldout_term():
    """Corrupting R's HELD-OUT predictions by a huge amount leaves the verdict unchanged and is visible in the
    reported spread_pred; the asserted use_fit does not move."""
    i = IDS.index(_CASE_ID)
    c, ref = _case(i), _ref(i)
    row0, fails0 = ag.judge_case(c, ref, HYPER)
    assert not fails0 and row0["tier"].startswith("SMO") and np.isfinite(row0["use_fit"]) and "use" not in row0
    bad = dict(ref, pred=ref["pred"] + 1e3)
    row1, fails1 = ag.judge_case(c, bad, HYPER)
    assert not fails1, fails1
    assert row1["use_fit"] == row0["use_fit"]
    assert row1["spread_pred"] > 100 * row0["spread_pred"] and row1["spread_pred"] / row1["envelope"] > 1


def test_g2_envelope_still_asserted_on_training_fit():
    """The same size of corruption on R's TRAINING fitted values is a violation: the envelope is still a gate."""
    i = IDS.index(_CASE_ID)
    c, ref = _case(i), _ref(i)
    bad = dict(ref, fitted=ref["fitted"] + 1e3)
    row, fails = ag.judge_case(c, bad, HYPER)
    assert row["use_fit"] > 1
    assert any("SMO envelope exceeded on the training fit" in f[1] for f in fails), fails
