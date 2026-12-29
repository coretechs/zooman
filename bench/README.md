# zooman benchmark harness (`--bench`)

WP-01 P0.1 measurement harness. It is diagnostics only: the app, `--profile`,
and the default render path are unchanged. The release binary owns the
harness (`src/bench.rs`); `bench/` holds its committed artifacts.

## Commands

```sh
# One fixture/size smoke run
./target/release/zooman --bench --fixture initial --size 1280x720 \
  --warmup 2 --reps 21 --out /tmp/bench.json

# Full fixture matrix, cold setup on the global Rayon pool (AVX2)
./target/release/zooman --bench --fixture all --size full,d2,d4,odd \
  --mode cold --pool global --isa avx2 --warmup 2 --reps 21 \
  --out bench/results/baseline-avx2-cold.json \
  --save-baseline bench/baseline/avx2 \
  --baseline-pixels initial/640x360,after-20/640x360,cardioid-boundary/640x360,spiral-1e-12/640x360,report-view/320x180

# Warm app-worker shape on a dedicated 8-thread pool, diffed against the
# AVX2 baseline (only the curated PNGs have pixel diffs; other cases omit diff)
./target/release/zooman --bench --fixture all --size full,d2,d4,odd \
  --mode warm --pool worker --threads 8 --isa avx2 --warmup 2 --reps 21 \
  --out bench/results/baseline-avx2-warm-worker8.json \
  --baseline bench/baseline/avx2

# Forced scalar fallback baseline (fresh orbit per frame)
./target/release/zooman --bench --fixture all --size full,d2,d4,odd \
  --mode cold --pool global --isa scalar --warmup 2 --reps 21 \
  --out bench/results/baseline-scalar-cold.json \
  --save-baseline bench/baseline/scalar \
  --baseline-pixels initial/640x360,cardioid-boundary/320x180

# Optional cases: deterministic cycle phase, blit exact-compare, upscale;
# opt-in screenshot and nondeterministic palette-swap
./target/release/zooman --bench --fixture all --isa avx2 --cases cycle,blit,upscale \
  --warmup 2 --reps 21 --out bench/results/special-avx2-cold.json
./target/release/zooman --bench --fixture initial --cases screenshot --reps 1 --warmup 0
./target/release/zooman --bench --fixture initial --cases palette-swap --reps 1 --warmup 0
```

`--list` prints the fixture matrix and options. `--help` prints usage.

## Modes and flags

- `--mode cold|warm`: cold creates a fresh `ReferenceOrbitN` per frame (same
  setup shape as `--profile`); warm reuses one orbit and its setup cache
  (warmup populates it, then timed frames report cache hits).
- `--pool global|worker|sequential`: global uses Rayon's global pool
  (`pool=None`, not sequential); worker builds a dedicated fixed pool of
  `--threads`; sequential builds a dedicated 1-thread pool. The pool is built
  once per invocation and reported in JSON (`pool.builds`, `build_ms`).
- `--isa auto|scalar|avx2`: scalar calls `set_simd_groups(false)`; avx2
  verifies x86_64 AVX2+FMA and fails clearly if unavailable; auto resolves to
  the build's runtime path (`avx2` on this host; `neon` on aarch64). The
  resolved ISA is stored in the baseline key and JSON.
- `--cases`: `frame` (full selected fixture x size matrix), `blit` (shallow
  fixtures, offsets (1,0),(0,1),(1,1), compared exactly with a fresh full
  render), `cycle` (deterministic 137-slot phase, restored after each case),
  `upscale` (d=2/d=4 source to 1280x720; plus d=2 to odd 1279x721 to time the general `blit_nearest` path including its per-call column-map allocation), `screenshot` (opt-in 3200x2000,
  first selected fixture), `palette-swap` (nondeterministic `randomize()`;
  always run last, marked `"nondeterministic": true`, no baseline diff).

## Fixtures and sizes

Standard fixtures (11): `initial`, `after-20`, `cardioid-boundary`,
`spiral-1e-12`, `spiral-1e-18`, `spiral-1e-24`, `period2-bulb-1e-15`,
`deep-interior-1e-15`, `misiurewicz`, `report-view`, `escaping-reference`.
`smoke` selects the opt-in `smoke-1e-80`/`smoke-1e-300` fixtures (not in
`all`). Sizes: `full`=1280x720, `d2`=640x360 (step=2*scale), `d4`=320x180
(step=4*scale), `odd`=1279x721 (step=scale), `screenshot`=3200x2000
(step=`screenshot_step`), or a custom `WxH`.

## Phases, counters, and MB_BENCH

The public render wrappers pass no diagnostics. When `--bench` supplies a
diagnostics sink (or `MB_BENCH=1` is set), `render_impl` records wall-clock
phase timings: palette/LUT, orbit build/hit, prepass (+ sample/nan counts),
SA probe, seed setup, group consts, pan_shift copy, and row loop. Bench-only
counters record outcomes (via the existing per-row atomics), marginal,
unseeded retry/resolved, exact rederive, and AVX2 lane iterations/trips/
survivors. Default renders skip every extra clock read and counter; the
Some-vs-None equality test pins identical pixels and `RenderMeta`.

With `MB_BENCH=1`, the existing stderr line keeps its `[bench]` prefix and
first four fields, then appends the new phase timings/cache/sample facts.

## Hash, baseline, JSON

- Frame hash: FNV-1a 64 over row-major `u32` pixels as little-endian bytes.
  Every timed repetition is hashed; `hash_stable` says all timed reps agreed.
- Baseline key: fixture, size/dimensions, step bits, resolved ISA, cycle
  phase bits. Mode, pool and thread count are deliberately excluded, so the
  same pixels are compared across cold/warm/global/worker/sequential.
- Baseline directory: `manifest.json` carries environment, hashes, metadata
  and entry keys; lossless RGB PNGs are saved only for `--baseline-pixels`
  selections (manifest/hashes are always complete). `--baseline DIR` reports
  exact hash equality, differing pixels, max RGB channel diff, near fraction
  (<=2/channel), and far count when the matching PNG exists; missing PNGs
  omit `diff` as `null` rather than failing. PNG roundtrip is lossless.
- Report JSON (schema 1): environment (UTC, command, git rev/dirty,
  rustc/cargo/target, OS/kernel/arch, CPU model/flags/logical+physical,
  governor, Rayon threads), config, pool, and per-case view/meta/hash/
  counters/cache/phase timings/diff/special results. Timing stats are min,
  p50, p95 (nearest-rank `ceil(p*n)`), max, mean; warmups are excluded.

## Committed artifacts

Generated on this x86_64 host from the working tree; they are measurements,
not estimates. `bench/results/baseline-avx2-cold.json` and
`baseline-scalar-cold.json` cover all 11 standard fixtures x 4 sizes with
21 reps; `baseline-avx2-warm-worker8.json` is the warm 8-thread worker shape
with 5 curated PNG diffs all exact; `special-avx2-cold.json` covers cycle,
blit (all exact; 12/15 used the blit body, 3 fell back to full render) and
upscale. `baseline/avx2` and `baseline/scalar` hold manifests plus curated
PNG subsets for pixel diff. Not measured here: aarch64/NEON, 3200x2000
screenshot, deepest 1e-80/1e-300 smoke, palette-swap reproducibility.
