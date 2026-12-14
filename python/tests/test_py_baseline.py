"""Regression gate: Python's outputs on the 180 cross cases against the COMMITTED Python baseline (option W1,
PSVR_STATUS.md 22.2.2). Bit-identity, no R, no tolerance. See py_baseline.py for what this asserts, what it does not
(agreement with R: that is test_cross_fixture.py, and `spread_pred` stays reported there), and the tier.

Two assertions, split by what the bits depend on (py_baseline.py, PSVR_STATUS.md 22.2.2):
  * test_smo_channel_unpinned: alpha, alpha*, b, converged, iterations of the MAPE cases, in THIS interpreter, whatever
    BLAS core it loaded. Catches a BLAS dependency appearing in the solver path (where the core differs from Haswell).
  * test_smo_channel_alien_core: the same SMO components in a child forced to a non-Haswell kernel (Nehalem), so the check
    does not depend on the host's default core (the unpinned gate alone is blind where that core is Haswell: measured,
    22.2.2). Its 90 cases are assertions EXECUTED; only 71 are capable of failing (19 structurally vacuous), and what was
    shown is detection of kernels that actually load differently, across two alien kernels (python/DESIGN.md).
  * test_blas_channel_pinned: fitted/pred of the MAPE cases and everything of the RMSPE cases, in a child pinned to
    OPENBLAS_CORETYPE=Haswell (py_baseline.run_pinned).
Off its tier each SKIPS with its reason rather than inventing a tolerance. Regenerate only by hand:
crossimpl/write_py_baseline.py."""
import hashlib
import json

import numpy as np
import pytest

import py_baseline as pb

TIER, WHY = pb.tier()
TIER_SMO, WHY_SMO = pb.tier_smo()
CASES, HYPER, _ = pb.load_cross_inputs()
IDS = [c["id"] for c in CASES]
# ENFORCEMENT, before any expectation is read: load_baseline() verifies the integrity manifest (raw-byte sha256 of the .bin
# AND the .json) first and only then reads `converged`/`iterations`/offsets out of the .json. A bad manifest fails HERE,
# at collection, with the file and both hashes named. Its own behaviour is tested in test_baseline_manifest.py, which has
# no such call and so still runs when the real manifest is bad.
BASE_DIR, BASE_SOURCE = pb.baseline_dir()
META, BASE = pb.load_baseline(BASE_DIR)
MODEL = {c["id"]: c["model"] for c in CASES}
MAPE_IDS = [i for i in IDS if MODEL[i] == "mape"]


# ------------------------------------------------------------------ the baseline file itself (every platform) ----
def test_baseline_is_complete_and_paired_with_the_committed_inputs(report):
    """180 cases, every component present, provenance complete, and the baseline names the exact inputs it was made
    from: it cannot silently pair with different data."""
    report("baseline source", resolved_dir=str(BASE_DIR), source=BASE_SOURCE)     # a redirect leaves no diff: make it visible
    p = META["provenance"]
    assert set(BASE) == set(IDS) and len(IDS) == 180
    for cid in IDS:
        want = set(pb.FLOAT_COMPONENTS[MODEL[cid]]) | set(pb.SCALAR_COMPONENTS) | set(pb.EXACT_COMPONENTS)
        assert set(BASE[cid]) == want, (cid, set(BASE[cid]) ^ want)
    assert p["inputs"]["sha256"] == hashlib.sha256((pb.FX / "psvr_fixtures_cross.in.bin").read_bytes()).hexdigest(), \
        "the committed baseline was generated from different inputs: regenerate (crossimpl/write_py_baseline.py)"
    assert pb.bin_matches_provenance(BASE_DIR)
    for k in ("python_psvr_git_sha", "r_psvr_git_sha", "platform", "generator", "tier", "scope"):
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


def test_the_two_channels_partition_every_stored_component():
    """Every stored component of every model is asserted by exactly one of the two gates: none falls between them
    (unasserted), none is asserted twice (a failure that would be reported by both, hiding which channel moved)."""
    for model in pb.FLOAT_COMPONENTS:
        every = set(pb.FLOAT_COMPONENTS[model]) | set(pb.SCALAR_COMPONENTS) | set(pb.EXACT_COMPONENTS)
        smo, blas = pb.components(model, "smo"), pb.components(model, "blas")
        assert smo | blas == every and not (smo & blas), (model, smo, blas)
    assert pb.components("mape", "smo") == set(pb.SMO_CHANNEL) and pb.components("rmspe", "smo") == set()


# ------------------------------------------------------------------------------------- the regression gate ----
@pytest.fixture(scope="module")
def unpinned():
    """The MAPE cases fitted in THIS interpreter, with whatever OpenBLAS core it happens to have loaded."""
    if TIER_SMO != "strict":
        pytest.skip(f"baseline tier OFF: {WHY_SMO}")
    return pb.compute_all(models=("mape",)), pb.blas_info()


@pytest.mark.parametrize("cid", MAPE_IDS, ids=MAPE_IDS)
def test_smo_channel_unpinned(cid, unpinned, report):
    """alpha, alpha*, b, converged, iterations, bit for bit, with NO pin: this is the claim that the solver channel is
    BLAS-independent, asserted where a newly introduced BLAS dependency would show."""
    out, blas = unpinned
    bad = pb.differing(out[cid], BASE[cid], only=pb.components("mape", "smo"))
    report("python baseline, SMO channel (bit-identity, UNPINNED)", case=cid, differing_components=sorted(bad) or "none",
           iterations=BASE[cid]["iterations"], converged=BASE[cid]["converged"],
           blas_core=",".join(sorted({str(c) for _, c, _ in blas})) or "none")
    assert not bad, (f"{cid}: the SMO channel no longer reproduces the committed baseline in {bad} (entries differing in "
                     f"bits), in an interpreter whose BLAS core is {blas}. Either the solver changed (regenerate by hand, "
                     f"crossimpl/write_py_baseline.py, and review the table) or a BLAS/LAPACK call entered the solver path.")


@pytest.fixture(scope="module")
def alien(tmp_path_factory):
    """The MAPE cases fitted in a child forced to Nehalem, plus what the gate must know to not be vacuous:
    the BLAS core the child ACTUALLY loaded (read back by threadpoolctl inside the child, not the one requested through
    the environment) and, for the positive control, how many fitted/pred entries differ from the Haswell-pinned
    baseline. Nothing is asserted here: the assertions live in the tests, so a failure names its reason."""
    if TIER_SMO != "strict":
        pytest.skip(f"baseline tier OFF: {WHY_SMO}")
    out, man = pb.run_pinned(tmp_path_factory.mktemp("alien"), env_pin=pb.ALIEN_ENV, models=("mape",))
    cores = {core for _, core, _ in man["blas"]}
    n_differ = {k: sum(pb.differing(out[c], BASE[c], only={k}).get(k, 0) for c in MAPE_IDS) for k in ("fitted", "pred")}
    return dict(out=out, cores=cores, blas=man["blas"], n_differ=n_differ)


def _alien_vacuous(alien):
    """The reason the alien-core gate would be a tautology, or None. Two ways to go blind silently: the child did not
    load Nehalem (OpenBLAS dropped or aliased the name and fell back to the default, possibly Haswell), or it did load
    something called Nehalem whose bits equal the Haswell-pinned baseline's in every BLAS-dependent component."""
    if alien["cores"] != {"Nehalem"}:
        return (f"readback: the child asked for Nehalem but OpenBLAS reports it loaded {sorted(alien['cores'])} "
                f"({alien['blas']}): the forced core is not the loaded core")
    if not any(alien["n_differ"].values()):
        return ("positive control: no BLAS-dependent component (MAPE fitted/pred, 90 cases) differs from the Haswell-pinned "
                "baseline, so the child's kernel is not alien in bits and a BLAS dependency in the solver path would pass")
    return None


def test_alien_core_gate_is_not_vacuous(alien, report):
    """(a) OpenBLAS reports Nehalem as the kernel loaded in the child, read back at runtime; (b) positive control: the
    BLAS-dependent components fitted/pred DIFFER from the Haswell-pinned baseline (measured 69/90 and 70/90 on the
    committed machine). If either fails, test_smo_channel_alien_core has stopped testing anything."""
    report("python baseline, alien-core gate liveness", loaded_core=",".join(sorted(alien["cores"])),
           fitted_entries_differing_from_haswell=alien["n_differ"]["fitted"], pred_entries_differing_from_haswell=alien["n_differ"]["pred"])
    assert alien["cores"] == {"Nehalem"}, _alien_vacuous(alien)
    assert any(alien["n_differ"].values()), _alien_vacuous(alien)


@pytest.mark.parametrize("cid", MAPE_IDS, ids=MAPE_IDS)
def test_smo_channel_alien_core(cid, alien, report):
    """The SMO channel again, in a child forced to a non-Haswell core. The unpinned gate only sees a BLAS dependency
    where the interpreter's default core differs from the baseline's; this one does not depend on the host. Every case
    re-checks that the gate is live (_alien_vacuous), so a vacuous gate cannot pass 90 cases one by one."""
    why = _alien_vacuous(alien)
    assert why is None, f"{cid}: the alien-core gate is vacuous: {why}"
    bad = pb.differing(alien["out"][cid], BASE[cid], only=pb.components("mape", "smo"))
    report("python baseline, SMO channel (bit-identity, forced Nehalem)", case=cid,
           differing_components=sorted(bad) or "none", iterations=BASE[cid]["iterations"], converged=BASE[cid]["converged"])
    assert not bad, (f"{cid}: the SMO channel differs from the committed baseline in {bad} under a forced Nehalem core: "
                     f"a BLAS/LAPACK call has entered the solver path (or the solver changed: regenerate by hand).")


@pytest.fixture(scope="module")
def pinned(tmp_path_factory):
    if TIER != "strict":
        pytest.skip(f"baseline tier OFF: {WHY}")
    out, man = pb.run_pinned(tmp_path_factory.mktemp("pinned"))
    cores = {core for _, core, _ in man["blas"]}
    assert cores == {"Haswell"}, f"the child did not load the pinned BLAS core: {man['blas']}"
    return out


@pytest.mark.parametrize("i", range(len(IDS)), ids=IDS)
def test_blas_channel_pinned(i, pinned, report):
    """fitted/pred (Models 1-2) and everything of Models 3-4, bit for bit, in the Haswell-pinned child."""
    cid = IDS[i]
    bad = pb.differing(pinned[cid], BASE[cid], only=pb.components(MODEL[cid], "blas"))
    report("python baseline, BLAS channel (bit-identity, pinned Haswell)", case=cid,
           differing_components=sorted(bad) or "none", iterations=BASE[cid]["iterations"], converged=BASE[cid]["converged"])
    assert not bad, (f"{cid}: Python no longer reproduces its committed baseline in {bad} (entries differing in bits) "
                     f"under the Haswell pin. If the numerics changed on purpose, regenerate by hand "
                     f"(crossimpl/write_py_baseline.py) and review the change table; if not, this is a regression.")
