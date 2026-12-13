"""Regression gate: Python's outputs on the 180 cross cases against the COMMITTED Python baseline (option W1,
PSVR_STATUS.md 22.2.2). Bit-identity, no R, no tolerance. See py_baseline.py for what this asserts, what it does not
(agreement with R: that is test_cross_fixture.py, and `spread_pred` stays reported there), and the tier.

The comparison runs in a child interpreter pinned to OPENBLAS_CORETYPE=Haswell (py_baseline.run_pinned); off the strict
tier it SKIPS with its reason rather than inventing a tolerance. Regenerate only by hand: crossimpl/write_py_baseline.py."""
import hashlib
import json

import numpy as np
import pytest

import py_baseline as pb

TIER, WHY = pb.tier()
CASES, HYPER, _ = pb.load_cross_inputs()
IDS = [c["id"] for c in CASES]
META = json.loads((pb.FX / f"{pb.STEM}.json").read_text())
BASE, _ = pb.load_outputs(pb.FX / pb.STEM)
MODEL = {c["id"]: c["model"] for c in CASES}


# ------------------------------------------------------------------ the baseline file itself (every platform) ----
def test_baseline_is_complete_and_paired_with_the_committed_inputs():
    """180 cases, every component present, provenance complete, and the baseline names the exact inputs it was made
    from: it cannot silently pair with different data."""
    p = META["provenance"]
    assert set(BASE) == set(IDS) and len(IDS) == 180
    for cid in IDS:
        want = set(pb.FLOAT_COMPONENTS[MODEL[cid]]) | set(pb.SCALAR_COMPONENTS) | set(pb.EXACT_COMPONENTS)
        assert set(BASE[cid]) == want, (cid, set(BASE[cid]) ^ want)
    assert p["inputs"]["sha256"] == hashlib.sha256((pb.FX / "psvr_fixtures_cross.in.bin").read_bytes()).hexdigest(), \
        "the committed baseline was generated from different inputs: regenerate (crossimpl/write_py_baseline.py)"
    assert p["bin_sha256"] == hashlib.sha256((pb.FX / f"{pb.STEM}.bin").read_bytes()).hexdigest()
    for k in ("python_psvr_git_sha", "r_psvr_git_sha", "platform", "generator", "tier"):
        assert p.get(k), f"provenance lacks {k}"
    assert p["platform"]["pinned_env"] == pb.PIN_ENV
    assert all(core == "Haswell" for _, core, _ in p["platform"]["blas_loaded_by_child"]), "baseline not made under the pin"


# ------------------------------------------------------- the gate cannot be vacuous (every platform, no fits) ----
@pytest.mark.parametrize("model,comp", [(m, c) for m, cs in pb.FLOAT_COMPONENTS.items() for c in cs] +
                         [(m, "b") for m in pb.FLOAT_COMPONENTS] + [("mape", "converged"), ("mape", "iterations")])
def test_comparison_detects_a_one_bit_change_in_every_stored_component(model, comp):
    """A change of ONE ulp (or one count, or the flag) in any single stored component of a case is reported, and
    reported against that component only: no component is accidentally unasserted."""
    cid = next(i for i in IDS if MODEL[i] == model)
    want = BASE[cid]
    assert pb.differing(want, want) == {}
    got = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in want.items()}
    if comp == "converged":
        got[comp] = not got[comp]
    elif comp == "iterations":
        got[comp] += 1
    elif comp == "b":
        got[comp] = float(np.nextafter(got[comp], np.inf))
    else:
        v = got[comp]; v[0] = np.nextafter(v[0], np.inf)
    assert pb.differing(got, want) == {comp: 1}


# ------------------------------------------------------------------------------------- the regression gate ----
@pytest.fixture(scope="module")
def pinned(tmp_path_factory):
    if TIER != "strict":
        pytest.skip(f"baseline tier OFF: {WHY}")
    out, man = pb.run_pinned(tmp_path_factory.mktemp("pinned"))
    cores = {core for _, core, _ in man["blas"]}
    assert cores == {"Haswell"}, f"the child did not load the pinned BLAS core: {man['blas']}"
    return out


@pytest.mark.parametrize("i", range(len(IDS)), ids=IDS)
def test_python_reproduces_its_committed_baseline_bit_for_bit(i, pinned, report):
    cid = IDS[i]
    bad = pb.differing(pinned[cid], BASE[cid])
    report("python baseline (bit-identity, pinned Haswell)", case=cid, differing_components=sorted(bad) or "none",
           iterations=BASE[cid]["iterations"], converged=BASE[cid]["converged"])
    assert not bad, (f"{cid}: Python no longer reproduces its committed baseline in {bad} (entries differing in bits). "
                     f"If the numerics changed on purpose, regenerate by hand (crossimpl/write_py_baseline.py) and review "
                     f"the change table; if not, this is a regression in the port.")
