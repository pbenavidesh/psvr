"""The cross-implementation guarantee (CROSS_IMPL.md) THROUGH THE ESTIMATOR, against the committed R output.

Same 180 cases and same judge as ``test_cross_fixture.py``, but the Python side is ``MapeSVR`` / ``RmspeLSSVR``
``.fit().predict()``, the call a user makes. ``agreement.fit_predict_estimator`` first asserts the estimator is
bit-identical to the functional layer (alpha, alpha*, b, convergence, iterations, held-out predictions), which is
what makes the bounds stated on the functional layer apply to it unchanged; the unchanged judge then applies them.
"""
import pytest

import agreement as ag
from test_cross_fixture import HYPER, IDS, _case, _ref


@pytest.mark.parametrize("i", range(len(IDS)), ids=IDS)
def test_estimator_agrees_with_committed_r(i, report):
    c, ref = _case(i), _ref(i)
    assert ref["id"] == c["id"]
    row, fails = ag.judge_case(c, ref, HYPER, path="estimator")
    report("cross-implementation through the estimator (committed R output)", case=c["id"], tier=row["tier"],
           use=row.get("use"), use_fit=row.get("use_fit"), spread_pred_REPORTED=row["spread_pred"],
           dMAPE_test_pp=abs(row["mape_test_py"] - row["mape_test_R"]))
    assert not fails, fails
