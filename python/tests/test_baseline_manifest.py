"""Unit tests of the baseline integrity manifest (py_baseline.verify_manifest), on synthetically corrupted COPIES.

DELIBERATELY NO module-level enforcement call here (test_py_baseline.py has one, and aborts at collection when the real
manifest is bad): these tests must still run in exactly the case where they matter. They never touch the committed
fixtures; every mutation is made on a copy in tmp_path. Each test asserts the SPECIFIC failure, not merely that
something raised.
"""
from __future__ import annotations

import json
import re
import shutil

import pytest

import py_baseline as pb


@pytest.fixture()
def copy(tmp_path):
    """The committed baseline (.bin, .json, .manifest) copied into tmp_path; returns the directory."""
    for ext in (".bin", ".json", ".manifest"):
        shutil.copy(pb.FX / f"{pb.STEM}{ext}", tmp_path / f"{pb.STEM}{ext}")
    return tmp_path


def _mutate_json(d, fn):
    p = d / f"{pb.STEM}.json"
    meta = json.loads(p.read_text())
    fn(meta)
    p.write_text(json.dumps(meta, indent=0))      # same serialisation the generator uses, so ONLY the value moved


def _msg(exc):
    return str(exc.value)


def test_intact_copy_passes(copy):
    rows = pb.verify_manifest(copy)
    assert set(rows) == {f"{pb.STEM}.bin", f"{pb.STEM}.json"}
    meta, base = pb.load_baseline(copy)
    assert set(base) == set(meta["cases"])


def test_flipped_converged_in_the_json_is_caught_by_the_manifest(copy):
    def flip(m):
        cid = next(c for c, e in m["cases"].items() if "converged" in e)
        m["cases"][cid]["converged"] = not m["cases"][cid]["converged"]
    _mutate_json(copy, flip)
    # the narrower, older check cannot see this: the .bin is untouched
    assert pb.bin_matches_provenance(copy)
    with pytest.raises(pb.ManifestError) as e:
        pb.verify_manifest(copy)
    assert f"{pb.STEM}.json: sha256" in _msg(e) or f"{copy / (pb.STEM + '.json')}: sha256" in _msg(e)
    assert "does not match the integrity manifest" in _msg(e) and f"{pb.STEM}.bin: sha256" not in _msg(e)


def test_changed_iterations_in_the_json_is_caught_by_the_manifest(copy):
    def bump(m):
        cid = next(c for c, e in m["cases"].items() if e["iterations"] is not None)
        m["cases"][cid]["iterations"] += 1
    _mutate_json(copy, bump)
    assert pb.bin_matches_provenance(copy)
    with pytest.raises(pb.ManifestError) as e:
        pb.verify_manifest(copy)
    assert f"{copy / (pb.STEM + '.json')}: sha256" in _msg(e) and "does not match the integrity manifest" in _msg(e)


def test_one_flipped_byte_in_the_bin_is_caught_by_both_checks(copy):
    p = copy / f"{pb.STEM}.bin"
    b = bytearray(p.read_bytes()); b[len(b) // 2] ^= 0x01; p.write_bytes(bytes(b))
    assert not pb.bin_matches_provenance(copy), "the existing provenance.bin_sha256 check must fire too"
    with pytest.raises(pb.ManifestError) as e:
        pb.verify_manifest(copy)
    assert f"{copy / (pb.STEM + '.bin')}: sha256" in _msg(e) and "does not match the integrity manifest" in _msg(e)


def test_a_mutated_manifest_is_caught(copy):
    p = copy / f"{pb.STEM}.manifest"
    txt = p.read_text()
    m = re.search(rf"^([0-9a-f]{{64}})  {re.escape(pb.STEM)}\.bin$", txt, re.M)
    flipped = ("0" if m.group(1)[0] != "0" else "1") + m.group(1)[1:]
    p.write_text(txt.replace(m.group(1), flipped))
    with pytest.raises(pb.ManifestError) as e:
        pb.verify_manifest(copy)
    assert f"{copy / (pb.STEM + '.bin')}: sha256" in _msg(e) and flipped in _msg(e)
    # a missing manifest, and a malformed line, are failures of their own, with their own messages
    p.write_text(txt + "not a hash line\n")
    with pytest.raises(pb.ManifestError, match="malformed line"):
        pb.verify_manifest(copy)
    p.unlink()
    with pytest.raises(pb.ManifestError, match="manifest is missing"):
        pb.verify_manifest(copy)


def test_the_manifest_is_verified_before_any_expectation_is_read(copy, monkeypatch):
    """Ordering: with a corrupted .json, load_baseline() must raise ManifestError WITHOUT reaching load_outputs (which is
    what reads `converged`/`iterations` into the expectations), and without parsing the corrupted .json."""
    _mutate_json(copy, lambda m: m["cases"][next(iter(m["cases"]))].__setitem__("iterations", 10**9))
    consumed = []
    monkeypatch.setattr(pb, "load_outputs", lambda *a, **k: consumed.append("load_outputs") or ({}, {}))
    real_loads = json.loads
    monkeypatch.setattr(pb.json, "loads", lambda *a, **k: consumed.append("json.loads") or real_loads(*a, **k))
    with pytest.raises(pb.ManifestError, match="does not match the integrity manifest"):
        pb.load_baseline(copy)
    assert consumed == [], f"an expectation was read before the manifest was verified: {consumed}"
