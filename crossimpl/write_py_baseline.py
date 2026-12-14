#!/usr/bin/env python
"""Regenerate the committed PYTHON baseline of the 180 cross cases (PSVR_STATUS.md 22.2.2, option W1).

    python crossimpl/write_py_baseline.py [--allow-dirty]

BY HAND, NEVER AUTOMATIC. Nothing calls this: not CI, not a test, not a hook. Run it only when the port's numerics
changed ON PURPOSE, and treat the regenerated files as a reviewed change in their own right (like `run.py
--write-fixture`, which section 21.2 of PSVR_STATUS.md shows is an operation of its own):

  1. commit the solver / kernel / numerics change first, so that the baseline records a real sha;
  2. run this; it prints, per component, how many cases changed against the previous baseline. READ THAT TABLE. A
     change you did not intend is a regression you were about to commit as the new truth;
  3. commit `python/tests/fixtures/psvr_py_baseline.{json,bin,manifest}` ALONE, with the table in the message.

Needs no R. It computes the 180 cases from the committed cross inputs (python/tests/fixtures/psvr_fixtures_cross.in.bin,
which crossimpl/check_fixture.py pins to cases.py) in a child interpreter pinned to OPENBLAS_CORETYPE=Haswell,
OPENBLAS_NUM_THREADS=1 (why: python/tests/py_baseline.py). Refuses on a host where that pin cannot be applied, and
refuses a dirty tree under python/ or src/ unless --allow-dirty (then `dirty` is recorded as true in the provenance:
a sha that does not describe the code that ran is not provenance).

Provenance recorded IN the baseline: the platform block (OS, kernel, CPU, glibc, Python/numpy/scipy/scikit-learn, the
BLAS cores the child actually loaded), the sha256 of the extension binary and of the inputs, and the psvr git sha
on BOTH sides: Python (this repo's HEAD when the numerics were produced) and R (the sha recorded in the committed R
fixture, i.e. the R output the inputs were paired with).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python" / "tests"))
import py_baseline as pb  # noqa: E402


def sh(*cmd):
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    return r.stdout.strip() if r.returncode == 0 else None


def cpu_model():
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.processor()


def platform_block(child_blas):
    import numpy, scipy, sklearn
    import psvr
    import psvr._core as core          # the compiled extension: its file is NOT beside psvr/__init__.py in an editable install
    so = [Path(core.__file__)]
    return dict(
        os=f"{platform.system()} {platform.release()}", machine=platform.machine(), cpu=cpu_model(),
        glibc=" ".join(platform.libc_ver()), python=platform.python_version(), numpy=numpy.__version__,
        scipy=scipy.__version__, scikit_learn=sklearn.__version__, psvr_python_version=getattr(psvr, "__version__", None),
        extension=[dict(file=p.name, sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in so],
        compiler=(sh("gcc", "--version") or "n/a").splitlines()[0],
        pinned_env=pb.PIN_ENV, blas_loaded_by_child=[list(x) for x in child_blas])


SCOPE = (
    "Bit-identity of this baseline is established ACROSS MACHINES AT A FIXED TOOLCHAIN, not across toolchains: it was "
    "reproduced on the generating laptop (i7-13700H) and on a GitHub-hosted runner (Xeon 6975P-C, run 49150934015), and both "
    "used gcc 15.2.0 and glibc 2.43. It is NOT established for a different gcc or glibc, which is the likeliest thing to move "
    "exp/pow in the kernel evaluation and with it the SMO trajectory. Do not read 'bit-identical on CI' as toolchain-independent.")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--allow-dirty", action="store_true")
    a = ap.parse_args()
    t, why = pb.tier()
    if t != "strict":
        sys.exit(f"REFUSED: {why}")
    dirty_paths = (sh("git", "status", "--porcelain", "--untracked-files=no", "--", "python", "src") or "").splitlines()
    if dirty_paths and not a.allow_dirty:
        sys.exit("REFUSED: uncommitted changes under python/ or src/ (the recorded sha would not describe the code that "
                 "ran). Commit first, or pass --allow-dirty (recorded as dirty).\n" + "\n".join(dirty_paths[:10]))
    cases, hyper, rprov = pb.load_cross_inputs()
    inbin = (pb.FX / "psvr_fixtures_cross.in.bin").read_bytes()
    with tempfile.TemporaryDirectory() as d:
        new, man = pb.run_pinned(Path(d))
        blas = [tuple(x) for x in man["blas"]]
        # Staleness of what we are about to overwrite: how many cases change, per component.
        old = None
        if (pb.FX / f"{pb.STEM}.json").exists():
            old, _ = pb.load_outputs(pb.FX / pb.STEM)
        if old is not None:
            tally = {}
            for cid, e in new.items():
                for k, n in pb.differing(e, old.get(cid, {})).items():
                    tally[k] = tally.get(k, 0) + 1
            print("changes against the previous baseline (cases differing in bits, per component):",
                  tally if tally else "NONE (regeneration reproduces the committed baseline exactly)")
    provenance = dict(
        generator="crossimpl/write_py_baseline.py (functional layer: python/tests/agreement.py fit_predict)",
        what="Python's OWN outputs for the 180 cross cases; a regression baseline, not agreement with R",
        scope=SCOPE,
        python_psvr_git_sha=sh("git", "rev-parse", "HEAD"), python_tree_dirty=bool(dirty_paths),
        r_psvr_git_sha=rprov.get("psvr_git_sha"), r_psvr_version=rprov.get("psvr_version"),
        inputs=dict(file="psvr_fixtures_cross.in.bin", sha256=hashlib.sha256(inbin).hexdigest(), n_cases=len(cases)),
        bin_sha256=None,        # placeholder: write_baseline() fills it from the .bin it just wrote (key order = the committed JSON's)
        platform=platform_block(blas), tier="strict: bit-identity, x86-64 Linux, Haswell-pinned BLAS (see py_baseline.py)")
    # the ONE writer: .bin, .json (provenance + bin_sha256 added inside), and the integrity manifest, together
    pb.write_baseline(new, provenance, pb.FX, pb.STEM)
    meta = json.loads((pb.FX / f"{pb.STEM}.json").read_text())
    nconv = sum(1 for c in cases if c["model"] == "mape" and new[c["id"]]["converged"])
    print(f"wrote {pb.STEM}.json/.bin: {len(new)} cases ({nconv}/90 MAPE converged), bin sha256 {meta['provenance']['bin_sha256'][:16]}..., "
          f"python sha {meta['provenance']['python_psvr_git_sha'][:7]}, R sha {str(meta['provenance']['r_psvr_git_sha'])[:7]}, "
          f"dirty={meta['provenance']['python_tree_dirty']}")
    print("REVIEW the table above, then commit psvr_py_baseline.{json,bin,manifest} alone.")


if __name__ == "__main__":
    main()
