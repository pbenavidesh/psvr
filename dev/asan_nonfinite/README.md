# Non-finite input -> out-of-bounds index in `smo_fit` (diagnosis only; `src/` is untouched)

Build (standalone core, no R), from the repo root:

    g++ -std=c++17 -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined,float-cast-overflow \
        -fno-sanitize-recover=all -ffp-contract=off -DPSVR_STANDALONE_BUILD -Isrc \
        dev/asan_nonfinite/fuzz_drv.cpp src/core_*.cpp -o /tmp/fuzz_orig
    /tmp/fuzz_orig nan 5        # modes: clean nan inf ninf ynan yinf     (second arg: seeds)

`nan_drv.cpp` is the single-case driver (20 x 3 RBF, X[2] = NaN) used for the stack traces in PSVR_STATUS.md §17.1.
`proposed_fix.patch` is the proposed change, NOT applied; with it the same fuzz (200 seeds x block-k4 on/off x
{nan, inf, -inf, y=NaN, y=Inf}) is clean under ASAN + UBSan + float-cast-overflow.
