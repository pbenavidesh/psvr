# Non-finite input -> out-of-bounds index in `smo_fit` (diagnosis only; `src/` is untouched)

Build (standalone core, no R), from the repo root:

    g++ -std=c++17 -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined,float-cast-overflow \
        -fno-sanitize-recover=all -ffp-contract=off -DPSVR_STANDALONE_BUILD -Isrc \
        dev/asan_nonfinite/fuzz_drv.cpp src/core_*.cpp -o /tmp/fuzz_orig
    /tmp/fuzz_orig nan 5        # modes: clean nan inf ninf ynan yinf     (second arg: seeds)

`nan_drv.cpp` is the single-case driver (20 x 3 RBF, X[2] = NaN) used for the stack traces in PSVR_STATUS.md §17.1.
`proposed_fix.patch` is the change as first diagnosed; it is now APPLIED, in two commits (the two sentinel fixes, then the entry guard),
plus one addition the patch did not contain: a saturating `double -> Index` cast at the freeze-threshold site (`core_smo_solve.cpp`, `to_index_sat`),
because a FINITE valid `y` (e.g. `y[k] = 1e-300`) also hit that UB, which the guard cannot see. Fuzz at the applied tree (200 seeds x block-k4 on/off x
{nan, inf, -inf, y=NaN, y=Inf}) is clean under ASAN + UBSan + float-cast-overflow; with only the sentinel commit, `nan`/`inf`/`ninf` are clean and `ynan`/`yinf`
still stop on the cast. This directory is the guard's only automated evidence: neither suite can reach it (R `stop()`s earlier, the Python binding validates earlier).
