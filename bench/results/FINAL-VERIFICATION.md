# Final verification (P0.3 / P5 snapshot)

Date: 2026-12-29
HEAD: `ac1bd4fe0155b2199dc6a69e6eecfd8bfc7807af` (all work packages merged; release build)
Host: Intel Core Ultra 9 275HX, 24 logical CPUs, `powersave` governor, x86_64 AVX2+FMA; aarch64 tests via `qemu-aarch64-static` + `aarch64-unknown-linux-musl`.
All numbers below are measured outputs from this host; no estimates were substituted.

## Commands and artifacts

- AVX2 cold global:
  `./target/release/zooman --bench --fixture all --size full,d2,d4,odd --mode cold --pool global --isa avx2 --warmup 2 --reps 21 --out bench/results/final-avx2-cold.json --baseline bench/baseline/avx2`
- Scalar cold global:
  `... --isa scalar ... --out bench/results/final-scalar-cold.json --baseline bench/baseline/scalar`
- Warm worker8:
  `... --mode warm --pool worker --threads 8 --isa avx2 ... --out bench/results/final-avx2-warm-worker8.json --baseline bench/baseline/avx2`
- Special cases:
  `./target/release/zooman --bench --fixture all --isa avx2 --cases cycle,blit,upscale --warmup 2 --reps 21 --out bench/results/final-special-avx2-cold.json`
- Noise-floor pair (8 fixtures/sizes, identical invocations):
  `--fixture initial,after-20,spiral-1e-12,report-view --size 1280x720,320x180 --mode cold --pool global --isa avx2 --warmup 2 --reps 21`
  → `final-noise-floor-a.json`, `final-noise-floor-b.json`.

The later scalar/warm/special JSONs record `dirty: true` only because the earlier untracked final-result files existed when they ran; they were built from the same clean `ac1bd4f` working tree after `cargo build --release`.

## Results

- AVX2 cold baseline diff: 44/44 cases matched the committed baseline manifest (`frame_hash`, `meta`, `counters`, dimensions, step all identical); all cases `hash_stable`; 5 curated PNG diffs exact (`differing=0`).
- Scalar cold baseline diff: 44/44 cases matched `bench/baseline/scalar`; 2 curated PNG diffs exact.
- Warm worker8 diff vs AVX2 baseline: 44/44 cases matched baseline hashes/meta/counters; 5 curated PNG diffs exact.
- Special cases: 29 cases; all 15 blit cases `exact_equal` with zero differing pixels; all upscale cases `hash_stable`; deterministic cycle hashes stable.
- Noise-floor pair: per-case total `p50` run-A/run-B ratio min/median/max = **0.56 / 0.93 / 1.07**; `min` ratio = **0.53 / 0.93 / 1.11**; frame hashes identical across the pair. This confirms the >~10% host noise floor (P/E migration/governor) documented in GFXBROT; expect outliers on heavy fixtures such as report-view.
- Tests on final HEAD:
  - x86_64 host: `cargo test --release` → **148 passed, 0 failed, 30 ignored**.
  - aarch64 QEMU: full suite → **150 passed, 0 failed, 30 ignored** (includes NEON retirement/parked-lane tests).
- `cargo build --release` succeeded.

## Fidelity notes

- All P1 exact items preserved byte-identical frame hashes/meta/counters on the fixture matrix (and the scalar baseline).
- P2.1 palette/cycle fix is correctness-only for normal non-racing phase-0 output; phase is now stamped in `RenderMeta` and stale-phase blits are rejected.
- P2.8 odd reduced-frame extent fix changes moving-frame pixels only for previously vertically cropped height-dominant non-divisible sizes (e.g. 5x4 d=2, 63x48 d=2, 1279x720 d=2, 721x1279 d=2); full-res, exactly-divisible, and width-dominant frames keep identical step bits/output. Visual sign-off is still recommended for those odd moving frames as noted in GFXBROT.
- aarch64/NEON timings remain unmeasured on ARM hardware (QEMU verification only).
