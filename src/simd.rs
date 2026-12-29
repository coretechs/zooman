//! AVX2 group loop with escape compaction — step 5 of REWRITE.md.
//!
//! Eight adjacent pixels run through the perturbed delta loop as two
//! interleaved 4-lane chains (v1's `shade_group_avx2` shape), but with
//! v1's frozen-lane problem fixed: after every iteration, the lanes whose
//! |z|² stayed under [`crate::shade::BAIL_SQUARED`] are compacted into dense vectors, so
//! every lane in flight is always live — one slow lane no longer drags
//! seven finished ones through the remaining iterations.
//!
//! Periodic references get the group loop too (v1 disabled it there): the
//! per-lane cycle test — the perturbed path's period detection, run over
//! the live lanes at the shared period phase — happens inside the loop,
//! and lanes that lock onto the cycle leave it the way escaped lanes do.
//!
//! Layout: live lanes sit densely at positions `0..n`; chain A holds the
//! first `n_a` (≤ 4), chain B the rest, and `orig[k]` maps a dense
//! position back to its pixel in the group. Per-lane state that must
//! survive compaction (escape counts, period history) is indexed by the
//! *original* lane, so removals never shuffle it.
//!
//! Rebasing and error verification as in the scalar path
//! ([`crate::shade`]): a lane rebases to the start of the reference when
//! `|z| < |d|` or the reference is about to leave the bail disk, every
//! bail decision is checked against the lane's tracked error radius, and a
//! marginal lane is re-derived exactly in fixed point.
//!
//! The loop also reports a *survivor mask*: bit `j` set means lane `j` was
//! still in flight when the budget ran out — escaped lanes and
//! pre-classified lanes are resolved, everything in the mask is not. The
//! caller ignores it; the counter is a diagnostic (`crate::simd::survivors`),
//! the crossover-tail population made visible.
//!
//! FMA contraction makes the arithmetic differ from the scalar path by
//! ~1 ulp per step — the same tolerance the parity tests allow.
//!
//! Step 8 adds the ISA dispatch ([`groups_available`] / [`shade_group`]):
//! this AVX2 loop on x86_64 and the scalar fallback elsewhere. On aarch64
//! the render path runs whole rows through [`crate::simd_neon`] instead.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

#[cfg(not(target_arch = "aarch64"))]
use crate::palette::Palette;
#[cfg(target_arch = "x86_64")]
use crate::shade::Outcome;
// The x86 group loop and its tail helpers; the aarch64 twins live in
// `simd_neon` and use their own copies of these.
#[cfg(target_arch = "x86_64")]
use crate::orbit::PERIOD_TOL2;
#[cfg(target_arch = "x86_64")]
use crate::shade::smooth_count;

/// Lane-iterations the group loop has executed since the last read —
/// test/benchmark diagnostics only. Counting is off unless enabled
/// ([`set_lane_iters`]): the per-group atomic RMW serialises every thread
/// on one cache line, which cost the group column ~0.3 ms on a 256×256
/// frame's parallel render — enough to flip a benchmark verdict.
#[cfg(test)]
pub(crate) static LANE_ITERS: AtomicU64 = AtomicU64::new(0);

/// Whether the group loop counts lane-iterations. Off by default; tests
/// and benchmarks that assert or print the counter enable it around the
/// renders they measure.
#[cfg(test)]
static LANE_ITERS_ON: AtomicBool = AtomicBool::new(false);
#[cfg(all(test, target_arch = "x86_64"))]
pub(crate) static TRIPS: AtomicU64 = AtomicU64::new(0);

/// Add one row of the NEON loop to the counters, when counting is on.
#[cfg(all(test, target_arch = "aarch64"))]
pub(crate) fn count_lane_iters(lane_iters: u64, trips: u64) {
    if LANE_ITERS_ON.load(Ordering::Relaxed) {
        LANE_ITERS.fetch_add(lane_iters, Ordering::Relaxed);
        GROUP_ITERS.fetch_add(trips, Ordering::Relaxed);
    }
}

/// Enable/disable lane-iteration counting (tests / benchmarks).
#[cfg(test)]
pub fn set_lane_iters(on: bool) {
    LANE_ITERS_ON.store(on, Ordering::Relaxed);
}

/// Group-loop trip counts (iterations of the `for iter` loop summed over
/// groups) — the loop-length half of the lane-iteration picture: lanes ×
/// trips is total work, trips alone bounds it.
#[cfg(test)]
pub(crate) static GROUP_ITERS: AtomicU64 = AtomicU64::new(0);

/// Survivor-lane count (crossover-tail population) since the last drain.
#[cfg(test)]
pub(crate) static SURVIVORS: AtomicU64 = AtomicU64::new(0);

/// Drain the survivor counter (same counting gate as [`lane_iters`]).
#[cfg(test)]
pub fn survivors() -> u64 {
    SURVIVORS.swap(0, Ordering::Relaxed)
}

/// Drain the group loop's lane-iteration counter and disable counting
/// (tests / benchmarks): re-enable with [`set_lane_iters`] around the
/// renders whose counts you want.
#[cfg(test)]
pub fn lane_iters() -> u64 {
    LANE_ITERS_ON.store(false, Ordering::Relaxed);
    LANE_ITERS.swap(0, Ordering::Relaxed)
}

/// Drain the group-loop trip counter (same counting gate as
/// [`lane_iters`]).
#[cfg(test)]
pub fn group_iters() -> u64 {
    GROUP_ITERS.swap(0, Ordering::Relaxed)
}

/// TEMP diagnostic traps (sa_debug, bla_probe): 0 = normal; 1 =
/// `shade_group` returns right after the seed (loop-floor); 2 =
/// `render_impl` returns right after the skip decision (setup-floor); 3 =
/// normal loop, crossover tail skipped (tail cost); 4 = the group returns
/// at its first removal iteration — escape or retirement (first-removal
/// floor, splitting the loop into "up to the first removals" and the
/// mid-flight march the 2026-12-16 dissection couldn't separate). Colors
/// are wrong under 1–4; only timings are read.
#[cfg(test)]
static GROUP_TRAP: AtomicU32 = AtomicU32::new(0);

/// Set the diagnostic trap level.
#[cfg(test)]
pub fn set_group_trap(t: u32) {
    GROUP_TRAP.store(t, Ordering::Relaxed);
}

/// Per-lane cycle retirement for **non-periodic** references (see the
/// retire block in [`shade_group_avx2`]). On by default. The stride-6
/// gap test is formed expanded — (R_i − R_{i−6}) + (δ_i − δ_{i−6}) —
/// because the rounded form (R+δ) − (R+δ) collapses onto R when |δ| <
/// ulp(|R|) and false-locks discs of escaping pixels as interior (the
/// bug that had it off); `retire_expanded_gap_no_false_locks` pins the
/// fix on the report view.
#[allow(dead_code)]
static RETIRE_ON: AtomicBool = AtomicBool::new(true);

/// Toggle per-lane cycle retirement.
#[cfg(test)]
pub fn set_retire(on: bool) {
    RETIRE_ON.store(on, Ordering::Relaxed);
}

/// Whether per-lane cycle retirement is enabled.
#[allow(dead_code)]
pub fn retire_enabled() -> bool {
    RETIRE_ON.load(Ordering::Relaxed)
}

/// The retirement gap tolerance (squared distance): `PERIOD_TOL2`
/// itself. The looser rungs the tolerance ladder measured clean on
/// after-20/initial/after-30 (zero false locks to 1e-8) false-lock
/// discs near parabolic bottlenecks — at the depth-14.36 ladder view
/// (wild 617) 1e-10 locks 47,007 escaping pixels as interior and
/// 1e-13 still 87; only 1e-16 is clean there. The gap is computed
/// expanded (see the retire block), so 1e-16 means "on a period-6
/// cycle within f64 resolution" — the conservative end of the
/// ladder, kept because the loose end's false locks are view-dependent
/// and unbounded.
#[allow(dead_code)]
pub(crate) const RETIRE_TOL2: f64 = 1e-16;

/// Re-sweep hook (see [`RETIRE_TOL2`]): override the retirement gap
/// tolerance. `u64::MAX` — the bits of an f64 that is never stored —
/// restores the default.
#[allow(dead_code)]
static RETIRE_TOL2_OVERRIDE: AtomicU64 = AtomicU64::new(u64::MAX);

/// Re-sweep hook: override [`RETIRE_TOL2`]; `None` = the default. Set
/// under [`FLAG_LOCK`](crate::shade::FLAG_LOCK) like the other render-
/// flag setters.
#[cfg(test)]
pub fn set_retire_tol2(tol2: Option<f64>) {
    RETIRE_TOL2_OVERRIDE.store(tol2.map_or(u64::MAX, f64::to_bits), Ordering::Relaxed);
}

/// The retirement tolerance in effect: the override's value or the
/// default const. Read once per group, before the loop — both the AVX2
/// and the NEON loop use it, so a value change is ISA-parallel.
#[allow(dead_code)]
pub(crate) fn retire_tol2() -> f64 {
    let bits = RETIRE_TOL2_OVERRIDE.load(Ordering::Relaxed);
    if bits == u64::MAX {
        RETIRE_TOL2
    } else {
        f64::from_bits(bits)
    }
}

/// Read the diagnostic trap level.
#[cfg(test)]
pub fn group_trap() -> u32 {
    GROUP_TRAP.load(Ordering::Relaxed)
}

// --- BLA admission constants (the loops read these once per group) --------

/// The BLA guard: the longest block a jump may take, as a power-of-two
/// shift. A jump's invisibility to the bail check is bounded by the block
/// length (the check runs per decision, and the decision points are the
/// jump's endpoints), so this shift bounds how late an escaped lane can be
/// caught — and bounds the drift's compounding, the admission test's |Δ|²
/// being the drifted one. Read once per group before the loop, both ISAs.
#[allow(dead_code)]
static BLA_GUARD_SHIFT: AtomicU32 = AtomicU32::new(BLA_GUARD_SHIFT_DEFAULT);

/// The guard's shipped default: 2⁵ = 32 steps of maximum invisibility.
/// The 1e-24 frame's admitted blocks average 14 steps (`bla_probe`'s BLM),
/// so the clamp rarely binds there; it is the ceiling the escape-guard's
/// latency analysis is stated against.
#[allow(dead_code)]
const BLA_GUARD_SHIFT_DEFAULT: u32 = 5;

/// Guard override (the guard ladder / future sweeps). Read under
/// [`FLAG_LOCK`] discipline like the other render knobs. `dead_code`
/// because the ladder that used it was scratch (`bla_scratch3`, removed
/// with its findings — the run log's guard-ladder entry is the record).
#[cfg(test)]
#[allow(dead_code)]
pub fn set_bla_guard(shift: u32) {
    BLA_GUARD_SHIFT.store(shift, Ordering::Relaxed);
}

/// The guard shift in effect.
#[allow(dead_code)]
pub(crate) fn bla_guard_shift() -> u32 {
    BLA_GUARD_SHIFT.load(Ordering::Relaxed)
}

/// The BLA exact-step cadence `m`: every m-th block application is
/// followed by one forced exact step — the drift rebasing mandalart and
/// Phylliida's BLA both carry, and a second bail-check point per m blocks.
/// 0 disables it (the guard shift alone bounds the loops).
#[allow(dead_code)]
static BLA_M: AtomicU32 = AtomicU32::new(BLA_M_DEFAULT);

/// The cadence's shipped default (see [`BLA_M`]; 0 = off pending the
/// sweep).
#[allow(dead_code)]
const BLA_M_DEFAULT: u32 = 0;

/// Cadence override (the guard ladder / future sweeps). `dead_code` for
/// the same reason as [`set_bla_guard`].
#[cfg(test)]
#[allow(dead_code)]
pub fn set_bla_m(m: u32) {
    BLA_M.store(m, Ordering::Relaxed);
}

/// The cadence in effect.
#[allow(dead_code)]
pub(crate) fn bla_m() -> u32 {
    BLA_M.load(Ordering::Relaxed)
}

/// Whether the x86_64 AVX2 group loop can run on this CPU.
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn avx2_available() -> bool {
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
}

/// A 4-lane f64 compaction's vpermd index vector: dst lane `j` takes source
/// lane `p_j` as the dword pair `(2·p_j, 2·p_j + 1)`; dead lanes duplicate
/// lane 0 (the padding is masked off by the live-range masks everywhere it
/// is read, never recorded).
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
#[repr(align(32))]
struct Perm4([i32; 8]);

/// Compact a 4-lane f64 vector's live lanes into its low positions: the
/// bitwise no-op reinterpret + vpermd (which is a dword permute — the table
/// pairs each destination double's dwords).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn perm4(v: std::arch::x86_64::__m256d, idx: std::arch::x86_64::__m256i) -> std::arch::x86_64::__m256d {
    use std::arch::x86_64::*;
    _mm256_castsi256_pd(_mm256_permutevar8x32_epi32(_mm256_castpd_si256(v), idx))
}

#[cfg(target_arch = "x86_64")]
const fn build_perm() -> [Perm4; 16] {
    let mut t = [Perm4([0; 8]); 16];
    let mut m = 0usize;
    while m < 16 {
        let mut idx = [0i32; 8];
        let mut s = 0usize;
        let mut k = 0usize;
        while k < 4 {
            if m >> k & 1 == 0 {
                idx[2 * s] = 2 * k as i32;
                idx[2 * s + 1] = 2 * k as i32 + 1;
                s += 1;
            }
            k += 1;
        }
        t[m] = Perm4(idx);
        m += 1;
    }
    t
}

/// The compaction tables: index [`PERM`] by a chain's 4-bit removal mask
/// and `_mm256_permutevar8x32_ps` compacts that chain's survivors into its
/// low lanes — in registers, no store-to-array/rebuild round-trip. Each
/// chain keeps *its own* survivors (the dense set is chain A's, then chain
/// B's; ascending group-lane order was only ever an invariant of the old
/// whole-list survivor gather, and the dcx rebuild now reads the dense
/// positions the permutes leave behind).
#[cfg(target_arch = "x86_64")]
static PERM: [Perm4; 16] = build_perm();

/// Whether the compacting group loop can run on this CPU: AVX2 + FMA on
/// x86_64, NEON on aarch64 (runtime detection via `cpufeatures`, see
/// [`crate::simd_neon`]), false elsewhere. The `groups` gate in
/// [`crate::shade`] consults this; a false verdict falls back to the
/// scalar path.
#[inline]
pub(crate) fn groups_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        avx2_available()
    }
    #[cfg(target_arch = "aarch64")]
    {
        crate::simd_neon::neon_available()
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        false
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) struct GroupConsts {
    max_iter: u32,
    skip: u32,
    step: f64,
    half_w: f64,
    ref_x_px: f64,
    ref_y_px: f64,
    rerr: f64,
    force_last: usize,
    periodic: bool,
    wrap_at: f64,
    period_p: Option<usize>,
    retire_on: bool,
    retire_tol: f64,
    palette_inv: f64,
    bail_r: std::arch::x86_64::__m256d,
    eps_v: std::arch::x86_64::__m256d,
    two_eps: std::arch::x86_64::__m256d,
    c34: std::arch::x86_64::__m256d,
    c16: std::arch::x86_64::__m256d,
    c18: std::arch::x86_64::__m256d,
    rerr_v: std::arch::x86_64::__m256d,
    zero: std::arch::x86_64::__m256d,
    one: std::arch::x86_64::__m256d,
    sign_mask: std::arch::x86_64::__m256d,
    all_ones: std::arch::x86_64::__m256d,
    force_last_v: std::arch::x86_64::__m256d,
    wrap_at_v: std::arch::x86_64::__m256d,
    cycle_start_v: std::arch::x86_64::__m256d,
    skip_v: std::arch::x86_64::__m256d,
    seed_re_v: std::arch::x86_64::__m256d,
    seed_im_v: std::arch::x86_64::__m256d,
    seed_cb_v: std::arch::x86_64::__m256d,
    seed_cs_v: std::arch::x86_64::__m256d,
    seed_c2_v: std::arch::x86_64::__m256d,
}

#[cfg(all(not(target_arch = "x86_64"), not(target_arch = "aarch64")))]
pub(crate) struct GroupConsts;

/// Build the frame-invariant SIMD constants once per render. Everything here
/// depends only on the frame context/palette, not on the group or row.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn group_consts(
    ctx: &crate::shade::FrameCtx<'_>,
    palette: &Palette,
) -> GroupConsts {
    use std::arch::x86_64::*;
    const EPS: f64 = f64::EPSILON;
    let reference = ctx.reference;
    let force_last = crate::shade::reference_force_last(reference);
    let periodic = reference.cycle_len > 0;
    let wrap_at = if periodic {
        (reference.cycle_start + reference.cycle_len) as f64
    } else {
        f64::INFINITY
    };
    let period_p = reference.period.map(|p| p as usize);
    let retire_on = RETIRE_ON.load(Ordering::Relaxed)
        && ctx.retire
        && (period_p.is_some() || reference.wild_from > ctx.max_iter);
    GroupConsts {
        max_iter: ctx.max_iter,
        skip: ctx.skip,
        step: ctx.step,
        half_w: ctx.half_w,
        ref_x_px: ctx.ref_x_px,
        ref_y_px: ctx.ref_y_px,
        rerr: reference.cycle_err,
        force_last,
        periodic,
        wrap_at,
        period_p,
        retire_on,
        retire_tol: retire_tol2(),
        palette_inv: palette.inv(),
        bail_r: _mm256_set1_pd(16.0),
        eps_v: _mm256_set1_pd(EPS),
        two_eps: _mm256_set1_pd(2.0 * EPS),
        c34: _mm256_set1_pd(34.0 * EPS),
        c16: _mm256_set1_pd(16.0 * EPS),
        c18: _mm256_set1_pd(18.0 * EPS),
        rerr_v: _mm256_set1_pd(reference.cycle_err),
        zero: _mm256_setzero_pd(),
        one: _mm256_set1_pd(1.0),
        sign_mask: _mm256_set1_pd(-0.0),
        all_ones: _mm256_castsi256_pd(_mm256_set1_epi64x(-1)),
        force_last_v: _mm256_set1_pd(force_last as f64),
        wrap_at_v: _mm256_set1_pd(wrap_at),
        cycle_start_v: _mm256_set1_pd(reference.cycle_start as f64),
        skip_v: _mm256_set1_pd(ctx.skip as f64),
        seed_re_v: _mm256_set1_pd(ctx.seed_re),
        seed_im_v: _mm256_set1_pd(ctx.seed_im),
        seed_cb_v: _mm256_set1_pd(ctx.seed_bmag + ctx.seed_berr),
        seed_cs_v: _mm256_set1_pd(12.0 * EPS * ctx.seed_bmag + ctx.seed_berr),
        seed_c2_v: _mm256_set1_pd(ctx.seed_c2),
    }
}

#[cfg(all(not(target_arch = "x86_64"), not(target_arch = "aarch64")))]
pub(crate) unsafe fn group_consts(
    _ctx: &crate::shade::FrameCtx<'_>,
    _palette: &Palette,
) -> GroupConsts {
    GroupConsts
}

/// Per-row SIMD constants (the row phase's δc and its L1 magnitude).
#[cfg(target_arch = "x86_64")]
pub(crate) struct RowConsts {
    off_px: f64,
    abs_dcy: f64,
    dcy_v: std::arch::x86_64::__m256d,
    abs_dcy_v: std::arch::x86_64::__m256d,
}

/// Schedule for retirement sampling. `next_sample` is the next absolute
/// iteration at which the old `is_multiple_of` test fired (`iter % p == 0`
/// for periodic references, every 6 otherwise), computed once from the
/// loop's starting `skip`; `u64::MAX` never fires (disabled retirement or
/// `Some(0)`; `iter` is a `u32`). The hot loop only compares `iter` against
/// `next_sample` and advances the target on the sampled iteration — no
/// division or modulo.
#[cfg(target_arch = "x86_64")]
struct RetireSampler {
    period: u64,
    next_sample: u64,
}

#[cfg(target_arch = "x86_64")]
impl RetireSampler {
    #[inline(always)]
    fn new(period_p: Option<usize>, skip: u32, retire_on: bool) -> Self {
        let period = if !retire_on {
            0
        } else {
            match period_p {
                Some(0) => 0,
                Some(p) => p as u64,
                None => 6,
            }
        };
        if period == 0 {
            return Self { period: 0, next_sample: u64::MAX };
        }
        let skip = skip as u64;
        let rem = skip % period;
        let next_sample = if rem == 0 {
            skip
        } else {
            skip.saturating_add(period - rem)
        };
        Self { period, next_sample }
    }

    #[inline(always)]
    fn due(&self, iter: u32) -> bool {
        iter as u64 == self.next_sample
    }

    #[inline(always)]
    fn advance(&mut self) {
        self.next_sample = self.next_sample.saturating_add(self.period);
    }
}

/// Eight adjacent pixels through the compacting perturbed delta loop, as
/// two interleaved 4-lane AVX2+FMA chains. Each chain's delta recurrence
/// is ~4 chained FMAs deep, so interleaving the two hides one chain's
/// dependency stall behind the other's work.
///
/// `max_iter` is the iteration budget for this call — the frame's full
/// budget. `skip` is the series-approximation seed: every lane's delta
/// starts at `B̂_skip·dc` (see [`ReferenceOrbitN::seed`]) and the loop runs
/// from `skip`, so the escape counts stay absolute; 0 disables it. Returns
/// the eight pixels' colors (indexed by group lane), their outcomes, the
/// survivor mask (bit `j` set = lane `j` was still in flight when the
/// budget ran out — unresolved, not necessarily interior), and the
/// lane-iterations executed (for diagnostics).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
#[allow(clippy::too_many_arguments, unused_assignments)]
pub(crate) unsafe fn shade_group_avx2(
    ctx: &crate::shade::FrameCtx<'_>,
    consts: &GroupConsts,
    row: &RowConsts,
    col0: usize,
    pre: u8,
    palette: &Palette,
    out: &mut [u32; 8],
) -> ([Outcome; 8], u8, u32) {
    use std::arch::x86_64::*;
    const EPS: f64 = f64::EPSILON;
    let reference = ctx.reference;
    let max_iter = consts.max_iter;
    let step = consts.step;
    let half_w = consts.half_w;
    let ref_x_px = consts.ref_x_px;
    let dcx_of = |j: usize| -> f64 { (((col0 + j) as f64 - half_w) - ref_x_px) * step };

    let dcy_v = row.dcy_v;
    let abs_dcy = row.abs_dcy;
    let abs_dcy_v = row.abs_dcy_v;
    let bail_r = consts.bail_r;
    let eps_v = consts.eps_v;
    let two_eps = consts.two_eps;
    let c34 = consts.c34;
    let c16 = consts.c16;
    let c18 = consts.c18;
    let rerr = consts.rerr;
    let rerr_v = consts.rerr_v;
    let zero = consts.zero;
    let one = consts.one;
    let sign_mask = consts.sign_mask;
    let all_ones = consts.all_ones;
    let force_last = consts.force_last;
    let force_last_v = consts.force_last_v;
    let periodic = consts.periodic;
    let wrap_at = consts.wrap_at;
    let wrap_at_v = consts.wrap_at_v;
    let cycle_start_v = consts.cycle_start_v;
    let zre = reference.zre.as_ptr();
    let zim = reference.zim.as_ptr();

    let mut dre_a = zero;
    let mut dzi_a = zero;
    let mut dre_b = zero;
    let mut dzi_b = zero;
    let mut e_a = zero;
    let mut e_b = zero;
    let mut k_a = consts.skip_v;
    let mut k_b = k_a;
    // Homogeneous-phase fast path: while every lane shares one reference
    // index, broadcast R from a scalar load instead of gathering per lane.
    // Divergence happens only when a subset of lanes glitches/rebase; once
    // divergent the lanes gather independently until they leave.
    let mut homog = true;
    let mut k_scalar = consts.skip;
    let mut dcx_a = _mm256_setr_pd(dcx_of(0), dcx_of(1), dcx_of(2), dcx_of(3));
    let mut dcx_b = _mm256_setr_pd(dcx_of(4), dcx_of(5), dcx_of(6), dcx_of(7));

    let mut orig = [0u32, 1, 2, 3, 4, 5, 6, 7];
    let mut n = 8usize;
    let mut n_a = 4usize;
    let mut n_b = 4usize;
    if pre != 0 {
        let rm_a = (pre & 0xF) as usize;
        let rm_b = ((pre >> 4) & 0xF) as usize;
        let mut s = 0usize;
        for k in 0..4 {
            if rm_a >> k & 1 == 0 {
                orig[s] = orig[k];
                s += 1;
            }
        }
        for k in 0..4 {
            if rm_b >> k & 1 == 0 {
                orig[s] = orig[4 + k];
                s += 1;
            }
        }
        let ia = _mm256_load_si256(PERM[rm_a].0.as_ptr().cast());
        let ib = _mm256_load_si256(PERM[rm_b].0.as_ptr().cast());
        dcx_a = perm4(dcx_a, ia);
        dcx_b = perm4(dcx_b, ib);
        n_a = 4 - rm_a.count_ones() as usize;
        n_b = 4 - rm_b.count_ones() as usize;
        n = s;
    }
    let mut dc_abs_a = _mm256_add_pd(_mm256_andnot_pd(sign_mask, dcx_a), abs_dcy_v);
    let mut dc_abs_b = _mm256_add_pd(_mm256_andnot_pd(sign_mask, dcx_b), abs_dcy_v);
    let mut dc_term_a = _mm256_mul_pd(c18, dc_abs_a);
    let mut dc_term_b = _mm256_mul_pd(c18, dc_abs_b);
    if consts.skip != 0 && n != 0 {
        let sre_v = consts.seed_re_v;
        let sim_v = consts.seed_im_v;
        dre_a = _mm256_fmsub_pd(sre_v, dcx_a, _mm256_mul_pd(sim_v, dcy_v));
        dzi_a = _mm256_fmadd_pd(sre_v, dcy_v, _mm256_mul_pd(sim_v, dcx_a));
        dre_b = _mm256_fmsub_pd(sre_v, dcx_b, _mm256_mul_pd(sim_v, dcy_v));
        dzi_b = _mm256_fmadd_pd(sre_v, dcy_v, _mm256_mul_pd(sim_v, dcx_b));
        let seed_err = |dcx: std::arch::x86_64::__m256d| -> std::arch::x86_64::__m256d {
            let dc1 = _mm256_add_pd(_mm256_andnot_pd(sign_mask, dcx), abs_dcy_v);
            let dc_err = _mm256_mul_pd(two_eps, dc1);
            _mm256_add_pd(
                _mm256_mul_pd(consts.seed_c2_v, _mm256_mul_pd(dc1, dc1)),
                _mm256_add_pd(
                    _mm256_mul_pd(consts.seed_cs_v, dc1),
                    _mm256_mul_pd(consts.seed_cb_v, dc_err),
                ),
            )
        };
        e_a = seed_err(dcx_a);
        e_b = seed_err(dcx_b);
    }

    let mut sn = [0.0f64; 8];
    let mut outcomes = [Outcome::Interior; 8];
    let mut ret_valid = [false; 8];
    let mut ret_rr = [0.0f64; 8];
    let mut ret_ri = [0.0f64; 8];
    let mut ret_dr = [0.0f64; 8];
    let mut ret_di = [0.0f64; 8];
    let mut ret_last_gap = [f64::MAX; 8];

    let retire_tol = consts.retire_tol;
    let period_p = consts.period_p;
    let retire_on = consts.retire_on;
    let mut retire_sampler = RetireSampler::new(period_p, consts.skip, retire_on);

    let mut lane_iters = 0u32;
    #[cfg(test)]
    let mut loop_trips = 0u32;
    let mut iter = consts.skip;
    while iter < max_iter && n > 0 {
        #[cfg(test)]
        {
            loop_trips += 1;
        }
        let live_a = (1u32 << n_a) - 1;
        let live_b = (1u32 << n_b) - 1;

        // Reference point for each live lane's current index: a broadcast
        // while the group is phase-homogeneous, per-lane gather once not.
        let (rr_a, ri_a, rr_b, ri_b) = if homog {
            let rr = _mm256_set1_pd(*zre.add(k_scalar as usize));
            let ri = _mm256_set1_pd(*zim.add(k_scalar as usize));
            (rr, ri, rr, ri)
        } else {
            let idx_a = _mm256_cvttpd_epi32(k_a);
            let idx_b = _mm256_cvttpd_epi32(k_b);
            (
                _mm256_i32gather_pd(zre, idx_a, 8),
                _mm256_i32gather_pd(zim, idx_a, 8),
                _mm256_i32gather_pd(zre, idx_b, 8),
                _mm256_i32gather_pd(zim, idx_b, 8),
            )
        };

        let zr_a = _mm256_add_pd(rr_a, dre_a);
        let zi_a = _mm256_add_pd(ri_a, dzi_a);
        let zr_b = _mm256_add_pd(rr_b, dre_b);
        let zi_b = _mm256_add_pd(ri_b, dzi_b);
        let m_a = _mm256_add_pd(_mm256_mul_pd(zr_a, zr_a), _mm256_mul_pd(zi_a, zi_a));
        let m_b = _mm256_add_pd(_mm256_mul_pd(zr_b, zr_b), _mm256_mul_pd(zi_b, zi_b));
        let zabs_a = _mm256_sqrt_pd(m_a);
        let zabs_b = _mm256_sqrt_pd(m_b);
        let r1_a = _mm256_add_pd(
            _mm256_andnot_pd(sign_mask, rr_a),
            _mm256_andnot_pd(sign_mask, ri_a),
        );
        let r1_b = _mm256_add_pd(
            _mm256_andnot_pd(sign_mask, rr_b),
            _mm256_andnot_pd(sign_mask, ri_b),
        );
        let ez_a = _mm256_add_pd(
            _mm256_add_pd(
                e_a,
                _mm256_add_pd(
                    _mm256_mul_pd(eps_v, r1_a),
                    _mm256_mul_pd(two_eps, zabs_a),
                ),
            ),
            rerr_v,
        );
        let ez_b = _mm256_add_pd(
            _mm256_add_pd(
                e_b,
                _mm256_add_pd(
                    _mm256_mul_pd(eps_v, r1_b),
                    _mm256_mul_pd(two_eps, zabs_b),
                ),
            ),
            rerr_v,
        );

        // Bail-out classifications, unified around the two error-adjusted
        // thresholds: `m > (16+ez)²` is a provable escape, `m <= (16−ez)²`
        // with `ez < 16` is provably still inside; everything between is
        // marginal and re-derived exactly.
        let hi_a = _mm256_add_pd(bail_r, ez_a);
        let lo_a = _mm256_sub_pd(bail_r, ez_a);
        let hi_b = _mm256_add_pd(bail_r, ez_b);
        let lo_b = _mm256_sub_pd(bail_r, ez_b);
        let hi2_a = _mm256_mul_pd(hi_a, hi_a);
        let lo2_a = _mm256_mul_pd(lo_a, lo_a);
        let hi2_b = _mm256_mul_pd(hi_b, hi_b);
        let lo2_b = _mm256_mul_pd(lo_b, lo_b);
        let certain_a =
            (_mm256_movemask_pd(_mm256_cmp_pd(m_a, hi2_a, _CMP_GT_OQ)) as u32) & live_a;
        let certain_b =
            (_mm256_movemask_pd(_mm256_cmp_pd(m_b, hi2_b, _CMP_GT_OQ)) as u32) & live_b;
        let safe_a = (_mm256_movemask_pd(_mm256_cmp_pd(m_a, lo2_a, _CMP_LE_OQ)) as u32)
            & (_mm256_movemask_pd(_mm256_cmp_pd(ez_a, bail_r, _CMP_LT_OQ)) as u32)
            & live_a;
        let safe_b = (_mm256_movemask_pd(_mm256_cmp_pd(m_b, lo2_b, _CMP_LE_OQ)) as u32)
            & (_mm256_movemask_pd(_mm256_cmp_pd(ez_b, bail_r, _CMP_LT_OQ)) as u32)
            & live_b;
        let uncertain_a = live_a & !certain_a & !safe_a;
        let uncertain_b = live_b & !certain_b & !safe_b;

        // Record certain escapes and uncertain fallbacks (indexed by the
        // original lane; values live in the dense arrays below).
        if (certain_a | certain_b) != 0 {
            let mut mv = [0.0f64; 8];
            let mut zabsv = [0.0f64; 8];
            let mut ezv = [0.0f64; 8];
            _mm256_storeu_pd(mv.as_mut_ptr(), m_a);
            _mm256_storeu_pd(mv[n_a..].as_mut_ptr(), m_b);
            _mm256_storeu_pd(zabsv.as_mut_ptr(), zabs_a);
            _mm256_storeu_pd(zabsv[n_a..].as_mut_ptr(), zabs_b);
            _mm256_storeu_pd(ezv.as_mut_ptr(), ez_a);
            _mm256_storeu_pd(ezv[n_a..].as_mut_ptr(), ez_b);
            let inv = consts.palette_inv;
            let mut bits = certain_a | (certain_b << n_a);
            while bits != 0 {
                let k = bits.trailing_zeros() as usize;
                let o = orig[k] as usize;
                let zabs = zabsv[k];
                let zc = ezv[k] + 2.0 * EPS * zabs;
                let allowed = (8.0 / inv) * zabs * std::f64::consts::LN_2 * zabs.ln();
                if zc <= allowed {
                    sn[o] = smooth_count(iter, mv[k]);
                    outcomes[o] = Outcome::Escaped;
                } else {
                    outcomes[o] = Outcome::FellBack;
                }
                bits &= bits - 1;
            }
        }
        if (uncertain_a | uncertain_b) != 0 {
            let mut bits = uncertain_a | (uncertain_b << n_a);
            while bits != 0 {
                let k = bits.trailing_zeros() as usize;
                let o = orig[k] as usize;
                outcomes[o] = Outcome::FellBack;
                bits &= bits - 1;
            }
        }

        // Interior detection: stride-6 gap retirement (non-periodic
        // references) or the reference-period lock (periodic references).
        let mut retire_bits = 0u32;
        if retire_sampler.due(iter) {
            let live_ret_a = safe_a;
            let live_ret_b = safe_b;
            if live_ret_a | live_ret_b != 0 {
                let mut rrv = [0.0f64; 8];
                let mut riv = [0.0f64; 8];
                let mut drv = [0.0f64; 8];
                let mut div = [0.0f64; 8];
                let mut ezv = [0.0f64; 8];
                _mm256_storeu_pd(rrv.as_mut_ptr(), rr_a);
                _mm256_storeu_pd(rrv[n_a..].as_mut_ptr(), rr_b);
                _mm256_storeu_pd(riv.as_mut_ptr(), ri_a);
                _mm256_storeu_pd(riv[n_a..].as_mut_ptr(), ri_b);
                _mm256_storeu_pd(drv.as_mut_ptr(), dre_a);
                _mm256_storeu_pd(drv[n_a..].as_mut_ptr(), dre_b);
                _mm256_storeu_pd(div.as_mut_ptr(), dzi_a);
                _mm256_storeu_pd(div[n_a..].as_mut_ptr(), dzi_b);
                _mm256_storeu_pd(ezv.as_mut_ptr(), ez_a);
                _mm256_storeu_pd(ezv[n_a..].as_mut_ptr(), ez_b);
                let tol = match period_p {
                    Some(_) => PERIOD_TOL2,
                    None => retire_tol,
                };
                let min_iter = match period_p {
                    Some(p) => 2 * p as u32,
                    None => 0,
                };
                let mut bits = live_ret_a | (live_ret_b << n_a);
                while bits != 0 {
                    let k = bits.trailing_zeros() as usize;
                    let o = orig[k] as usize;
                    // A lane that would rebase this step must not be
                    // retired from a stale previous sample.
                    let zr = rrv[k] + drv[k];
                    let zi = riv[k] + div[k];
                    if zr * zr + zi * zi < drv[k] * drv[k] + div[k] * div[k] {
                        ret_valid[o] = false;
                        ret_last_gap[o] = f64::MAX;
                        bits &= bits - 1;
                        continue;
                    }
                    let dr = (rrv[k] - ret_rr[o]) + (drv[k] - ret_dr[o]);
                    let di = (riv[k] - ret_ri[o]) + (div[k] - ret_di[o]);
                    let gap2 = dr * dr + di * di;
                    if ret_valid[o] && iter >= min_iter {
                        let prev = ret_last_gap[o];
                        if gap2 < tol
                            && prev < f64::MAX
                            && gap2 < prev
                            && gap2 < prev * 0.5
                            && ezv[k] <= 1e-9
                        {
                            retire_bits |= 1 << k;
                        }
                        ret_last_gap[o] = gap2;
                    } else if ret_valid[o] && iter < min_iter {
                        ret_last_gap[o] = gap2;
                    }
                    ret_rr[o] = rrv[k];
                    ret_ri[o] = riv[k];
                    ret_dr[o] = drv[k];
                    ret_di[o] = div[k];
                    ret_valid[o] = true;
                    bits &= bits - 1;
                }
            }
            retire_sampler.advance();
        }

        let rm = certain_a
            | (certain_b << n_a)
            | uncertain_a
            | (uncertain_b << n_a)
            | retire_bits;

        // Rebasing (per lane): reset the reference phase when |z| < |d| or
        // when the reference index reaches the end of an escaping orbit.
        let d2_a = _mm256_add_pd(_mm256_mul_pd(dre_a, dre_a), _mm256_mul_pd(dzi_a, dzi_a));
        let d2_b = _mm256_add_pd(_mm256_mul_pd(dre_b, dre_b), _mm256_mul_pd(dzi_b, dzi_b));
        let (mut reset_a, mut reset_b) = if homog {
            let force_all = (k_scalar as usize) >= force_last;
            if force_all {
                (all_ones, all_ones)
            } else {
                (
                    _mm256_cmp_pd(m_a, d2_a, _CMP_LT_OQ),
                    _mm256_cmp_pd(m_b, d2_b, _CMP_LT_OQ),
                )
            }
        } else {
            (
                _mm256_or_pd(
                    _mm256_cmp_pd(m_a, d2_a, _CMP_LT_OQ),
                    _mm256_cmp_pd(k_a, force_last_v, _CMP_GE_OQ),
                ),
                _mm256_or_pd(
                    _mm256_cmp_pd(m_b, d2_b, _CMP_LT_OQ),
                    _mm256_cmp_pd(k_b, force_last_v, _CMP_GE_OQ),
                ),
            )
        };
        // A rebase invalidates any retirement history for that lane.
        let reset_bits = ((_mm256_movemask_pd(reset_a) as u32) & live_a)
            | (((_mm256_movemask_pd(reset_b) as u32) & live_b) << n_a);
        let live_bits = live_a | (live_b << n_a);
        let mut reset_all_homog = false;
        let mut diverged_homog = false;
        if reset_bits == 0 {
            reset_a = zero;
            reset_b = zero;
        } else {
            dre_a = _mm256_blendv_pd(dre_a, zr_a, reset_a);
            dzi_a = _mm256_blendv_pd(dzi_a, zi_a, reset_a);
            dre_b = _mm256_blendv_pd(dre_b, zr_b, reset_b);
            dzi_b = _mm256_blendv_pd(dzi_b, zi_b, reset_b);
            e_a = _mm256_blendv_pd(e_a, ez_a, reset_a);
            e_b = _mm256_blendv_pd(e_b, ez_b, reset_b);
            if !homog {
                k_a = _mm256_andnot_pd(reset_a, k_a);
                k_b = _mm256_andnot_pd(reset_b, k_b);
            }
            if homog {
                if reset_bits == live_bits {
                    reset_all_homog = true;
                } else {
                    homog = false;
                    diverged_homog = true;
                }
            }
            let mut bits = reset_bits;
            while bits != 0 {
                let kk = bits.trailing_zeros() as usize;
                let o = orig[kk] as usize;
                ret_valid[o] = false;
                ret_last_gap[o] = f64::MAX;
                bits &= bits - 1;
            }
        }
        // Per-lane delta magnitudes (L1 upper bounds), computed once and
        // shared by the BLA admission/error bound and the exact step.
        let d1_a = _mm256_add_pd(
            _mm256_andnot_pd(sign_mask, dre_a),
            _mm256_andnot_pd(sign_mask, dzi_a),
        );
        let d1_b = _mm256_add_pd(
            _mm256_andnot_pd(sign_mask, dre_b),
            _mm256_andnot_pd(sign_mask, dzi_b),
        );

        let jumped_len = 0usize;
        if jumped_len == 0 {
            // Exact delta step. Rebase-reset lanes use R_0 = 0 (the gathered
            // R was masked away); survivors use their current R_k.
            let (rr_u_a, ri_u_a, rr_u_b, ri_u_b, r1u_a, r1u_b) = if reset_bits == 0 {
                (rr_a, ri_a, rr_b, ri_b, r1_a, r1_b)
            } else {
                (
                    _mm256_andnot_pd(reset_a, rr_a),
                    _mm256_andnot_pd(reset_a, ri_a),
                    _mm256_andnot_pd(reset_b, rr_b),
                    _mm256_andnot_pd(reset_b, ri_b),
                    _mm256_andnot_pd(reset_a, r1_a),
                    _mm256_andnot_pd(reset_b, r1_b),
                )
            };

            let rr2_a = _mm256_add_pd(rr_u_a, rr_u_a);
            let ri2_a = _mm256_add_pd(ri_u_a, ri_u_a);
            let rr2_b = _mm256_add_pd(rr_u_b, rr_u_b);
            let ri2_b = _mm256_add_pd(ri_u_b, ri_u_b);
            let ndre_a = _mm256_fmadd_pd(
                rr2_a,
                dre_a,
                _mm256_fnmadd_pd(
                    ri2_a,
                    dzi_a,
                    _mm256_add_pd(
                        _mm256_fmsub_pd(dre_a, dre_a, _mm256_mul_pd(dzi_a, dzi_a)),
                        dcx_a,
                    ),
                ),
            );
            let ndre_b = _mm256_fmadd_pd(
                rr2_b,
                dre_b,
                _mm256_fnmadd_pd(
                    ri2_b,
                    dzi_b,
                    _mm256_add_pd(
                        _mm256_fmsub_pd(dre_b, dre_b, _mm256_mul_pd(dzi_b, dzi_b)),
                        dcx_b,
                    ),
                ),
            );
            let ndzi_a = _mm256_fmadd_pd(
                rr2_a,
                dzi_a,
                _mm256_fmadd_pd(
                    ri2_a,
                    dre_a,
                    _mm256_fmadd_pd(_mm256_add_pd(dre_a, dre_a), dzi_a, dcy_v),
                ),
            );
            let ndzi_b = _mm256_fmadd_pd(
                rr2_b,
                dzi_b,
                _mm256_fmadd_pd(
                    ri2_b,
                    dre_b,
                    _mm256_fmadd_pd(_mm256_add_pd(dre_b, dre_b), dzi_b, dcy_v),
                ),
            );
            let nd1_a = _mm256_add_pd(
                _mm256_andnot_pd(sign_mask, ndre_a),
                _mm256_andnot_pd(sign_mask, ndzi_a),
            );
            let nd1_b = _mm256_add_pd(
                _mm256_andnot_pd(sign_mask, ndre_b),
                _mm256_andnot_pd(sign_mask, ndzi_b),
            );
            let zz_a = _mm256_add_pd(zabs_a, ez_a);
            let zz_b = _mm256_add_pd(zabs_b, ez_b);
            let der_a = _mm256_add_pd(_mm256_add_pd(zz_a, zz_a), e_a);
            let der_b = _mm256_add_pd(_mm256_add_pd(zz_b, zz_b), e_b);
            let (ref_inj_a, ref_inj_b) = if rerr != 0.0 {
                (
                    _mm256_andnot_pd(reset_a, _mm256_mul_pd(_mm256_set1_pd(2.0 * rerr), d1_a)),
                    _mm256_andnot_pd(reset_b, _mm256_mul_pd(_mm256_set1_pd(2.0 * rerr), d1_b)),
                )
            } else {
                (zero, zero)
            };
            let extra_a = _mm256_add_pd(
                _mm256_add_pd(
                    _mm256_mul_pd(c16, _mm256_add_pd(_mm256_mul_pd(d1_a, d1_a), nd1_a)),
                    _mm256_mul_pd(c34, _mm256_mul_pd(r1u_a, d1_a)),
                ),
                _mm256_add_pd(dc_term_a, ref_inj_a),
            );
            let extra_b = _mm256_add_pd(
                _mm256_add_pd(
                    _mm256_mul_pd(c16, _mm256_add_pd(_mm256_mul_pd(d1_b, d1_b), nd1_b)),
                    _mm256_mul_pd(c34, _mm256_mul_pd(r1u_b, d1_b)),
                ),
                _mm256_add_pd(dc_term_b, ref_inj_b),
            );
            e_a = _mm256_fmadd_pd(e_a, der_a, extra_a);
            e_b = _mm256_fmadd_pd(e_b, der_b, extra_b);
            dre_a = ndre_a;
            dzi_a = ndzi_a;
            dre_b = ndre_b;
            dzi_b = ndzi_b;
            lane_iters += n as u32;

            if homog {
                let mut nk = if reset_all_homog { 1 } else { k_scalar + 1 };
                if periodic && (nk as f64) >= wrap_at {
                    nk = reference.cycle_start as u32;
                }
                k_scalar = nk;
            } else if diverged_homog {
                // First mixed-rebase step: materialise the per-lane phase
                // vectors from the old scalar phase (non-reset lanes advanced
                // one step, reset lanes restarted at 1, cyclic wrap applied).
                let mut base = k_scalar + 1;
                if periodic && (base as f64) >= wrap_at {
                    base = reference.cycle_start as u32;
                }
                let mut rnext = 1u32;
                if periodic && (rnext as f64) >= wrap_at {
                    rnext = reference.cycle_start as u32;
                }
                let base_v = _mm256_set1_pd(base as f64);
                let reset_v = _mm256_set1_pd(rnext as f64);
                k_a = _mm256_blendv_pd(base_v, reset_v, reset_a);
                k_b = _mm256_blendv_pd(base_v, reset_v, reset_b);
            } else {
                k_a = _mm256_add_pd(k_a, one);
                k_b = _mm256_add_pd(k_b, one);
                if periodic {
                    let wrap_a = _mm256_cmp_pd(k_a, wrap_at_v, _CMP_GE_OQ);
                    let wrap_b = _mm256_cmp_pd(k_b, wrap_at_v, _CMP_GE_OQ);
                    k_a = _mm256_blendv_pd(k_a, cycle_start_v, wrap_a);
                    k_b = _mm256_blendv_pd(k_b, cycle_start_v, wrap_b);
                }
            }
        }

        if rm != 0 {
            let rm_a = (rm & ((1u32 << n_a) - 1)) as usize;
            let rm_b = ((rm >> n_a) & 0xF) as usize;
            let mut s = 0usize;
            for kk in 0..n_a {
                if rm_a >> kk & 1 == 0 {
                    orig[s] = orig[kk];
                    s += 1;
                }
            }
            for kk in 0..n_b {
                if rm_b >> kk & 1 == 0 {
                    orig[s] = orig[n_a + kk];
                    s += 1;
                }
            }
            let ia = _mm256_load_si256(PERM[rm_a].0.as_ptr().cast());
            let ib = _mm256_load_si256(PERM[rm_b].0.as_ptr().cast());
            dre_a = perm4(dre_a, ia);
            dzi_a = perm4(dzi_a, ia);
            dre_b = perm4(dre_b, ib);
            dzi_b = perm4(dzi_b, ib);
            e_a = perm4(e_a, ia);
            e_b = perm4(e_b, ib);
            if !homog {
                k_a = perm4(k_a, ia);
                k_b = perm4(k_b, ib);
            }
            n_a -= rm_a.count_ones() as usize;
            n_b -= rm_b.count_ones() as usize;
            n = s;
            let mut d = [0.0f64; 4];
            let mut da = [0.0f64; 4];
            let mut dt = [0.0f64; 4];
            for kk in 0..4 {
                let dxi = dcx_of(orig[kk] as usize);
                d[kk] = dxi;
                let a = dxi.abs() + abs_dcy;
                da[kk] = a;
                dt[kk] = 18.0 * EPS * a;
            }
            dcx_a = _mm256_loadu_pd(d.as_ptr());
            dc_abs_a = _mm256_loadu_pd(da.as_ptr());
            dc_term_a = _mm256_loadu_pd(dt.as_ptr());
            for kk in 0..4 {
                let dxi = dcx_of(orig[n_a + kk] as usize);
                d[kk] = dxi;
                let a = dxi.abs() + abs_dcy;
                da[kk] = a;
                dt[kk] = 18.0 * EPS * a;
            }
            dcx_b = _mm256_loadu_pd(d.as_ptr());
            dc_abs_b = _mm256_loadu_pd(da.as_ptr());
            dc_term_b = _mm256_loadu_pd(dt.as_ptr());
            if n == 0 {
                break;
            }
        }
        iter += 1;
    }

    let mut survivors = 0u8;
    for &o in &orig[..n] {
        survivors |= 1 << o;
    }
    if let Some(diag) = ctx.diag {
        diag.lane_iters.fetch_add(lane_iters as u64, Ordering::Relaxed);
        diag.group_trips.fetch_add((iter - consts.skip) as u64, Ordering::Relaxed);
        diag.survivors.fetch_add(survivors.count_ones() as u64, Ordering::Relaxed);
    }
    #[cfg(test)]
    if LANE_ITERS_ON.load(Ordering::Relaxed) {
        LANE_ITERS.fetch_add(lane_iters as u64, Ordering::Relaxed);
        GROUP_ITERS.fetch_add(loop_trips as u64, Ordering::Relaxed);
        TRIPS.fetch_add(loop_trips as u64, Ordering::Relaxed);
        SURVIVORS.fetch_add(survivors.count_ones() as u64, Ordering::Relaxed);
    }
    for lane in 0..8 {
        if matches!(outcomes[lane], Outcome::FellBack) {
            let xoff = (col0 + lane) as f64 - half_w;
            // Marginal lanes resolve without the exact path when they can:
            // on a seeded frame an unseeded walk is tried first.
            out[lane] = crate::shade::resolve_marginal(ctx, xoff, row.off_px, palette);
        } else if matches!(outcomes[lane], Outcome::Escaped) {
            out[lane] = palette.color(sn[lane]);
        } else {
            out[lane] = palette.interior;
        }
    }
    (outcomes, survivors, lane_iters)
}

/// Render all complete 8-pixel groups on one row, returning the first
/// unhandled column and the outcome counts. The AVX2 kernel builds the
/// frame-invariant constants once per render ([`group_consts`]) and the row
/// constants once here, instead of per group. On aarch64 the render path
/// runs whole rows through [`crate::simd_neon::shade_row`] instead.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn shade_row_groups(
    ctx: &crate::shade::FrameCtx<'_>,
    consts: &GroupConsts,
    col0: usize,
    col1: usize,
    row_off_px: f64,
    preclassify: bool,
    cx0: f64,
    cy0: f64,
    preclass_dy: f64,
    palette: &Palette,
    line: &mut [u32],
) -> (usize, [usize; 3]) {
    use std::arch::x86_64::*;
    let dcy = (row_off_px - consts.ref_y_px) * consts.step;
    let abs_dcy = dcy.abs();
    let row = RowConsts {
        off_px: row_off_px,
        abs_dcy,
        dcy_v: _mm256_set1_pd(dcy),
        abs_dcy_v: _mm256_set1_pd(abs_dcy),
    };
    let mut counts = [0usize; 3];
    let mut col = col0;
    let mut px = [0u32; 8];
    while col + 8 <= col1 {
        let pre = if preclassify {
            let mut m = 0u8;
            for j in 0..8usize {
                let xoff = (col + j) as f64 - consts.half_w;
                if crate::shade::in_interior(cx0 + xoff * consts.step, cy0 + preclass_dy) {
                    m |= 1 << j;
                }
            }
            m
        } else {
            0
        };
        let (outs, _survivors, _iters) =
            shade_group_avx2(ctx, consts, &row, col, pre, palette, &mut px);
        line[col..col + 8].copy_from_slice(&px);
        for o in outs {
            counts[o as usize] += 1;
        }
        col += 8;
    }
    (col, counts)
}

/// Scalar fallback with the same row-group contract (non-AVX2 targets never
/// reach it in normal operation because `groups_available()` is false).
#[cfg(all(not(target_arch = "x86_64"), not(target_arch = "aarch64")))]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn shade_row_groups(
    ctx: &crate::shade::FrameCtx<'_>,
    _consts: &GroupConsts,
    col0: usize,
    col1: usize,
    row_off_px: f64,
    preclassify: bool,
    cx0: f64,
    cy0: f64,
    preclass_dy: f64,
    palette: &Palette,
    line: &mut [u32],
) -> (usize, [usize; 3]) {
    let mut counts = [0usize; 3];
    let mut col = col0;
    let mut px = [0u32; 8];
    while col + 8 <= col1 {
        let pre = if preclassify {
            let mut m = 0u8;
            for j in 0..8usize {
                let xoff = (col + j) as f64 - ctx.half_w;
                if crate::shade::in_interior(cx0 + xoff * ctx.step, cy0 + preclass_dy) {
                    m |= 1 << j;
                }
            }
            m
        } else {
            0
        };
        let (outs, _survivors, _iters) =
            crate::shade::shade_group_scalar(ctx, col, row_off_px, pre, palette, &mut px);
        line[col..col + 8].copy_from_slice(&px);
        for o in outs {
            counts[o as usize] += 1;
        }
        col += 8;
    }
    (col, counts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::view::{View, BASE_SCALE};
    use crate::shade;
    use std::time::Instant;

    fn max_channel_diff(a: u32, b: u32) -> u32 {
        (a >> 16 & 0xFF)
            .abs_diff(b >> 16 & 0xFF)
            .max((a >> 8 & 0xFF).abs_diff(b >> 8 & 0xFF))
            .max((a & 0xFF).abs_diff(b & 0xFF))
    }

    /// Fraction of pixels within 2 per RGB channel — the parity tolerance
    /// REWRITE.md sets for the group-vs-scalar comparison.
    fn near_fraction(a: &[u32], b: &[u32]) -> f64 {
        a.iter()
            .zip(b)
            .filter(|(&p, &q)| max_channel_diff(p, q) <= 2)
            .count() as f64
            / a.len() as f64
    }

    /// The group-loop flag is process-global and the tests share it; this
    /// lock (shared with `crate::shade`'s tests, which flip the same and
    /// the other render flags) serialises every test that flips a render
    /// flag, so a "grouped" render can only ever be a group render (and
    /// vice versa).
    use crate::shade::FLAG_LOCK;

    /// Render with the group loop forced on (skips frames narrower than 8
    /// or CPUs without AVX2 + FMA, where `render` falls back to scalar).
    fn render_grouped(view: &View, w: u32, h: u32, out: &mut [u32]) {
        shade::set_simd_groups(true);
        shade::render(view, w, h, out);
    }

    /// Render with the group loop forced off (step-3 scalar path).
    fn render_scalar(view: &View, w: u32, h: u32, out: &mut [u32]) {
        shade::set_simd_groups(false);
        shade::render(view, w, h, out);
    }

    /// True when the grouped renders below really do take the group path.
    fn groups_active(w: u32) -> bool {
        shade::simd_groups_enabled() && w >= 8 && groups_available()
    }

    /// Every [`PERM`] table entry's compaction, on all 16 removal masks:
    /// the survivors (ascending source lane) land in the low lanes, and
    /// the padding is inert. Guards the vpermd compaction against a bad
    /// table on any CPU (and under qemu).
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn perm_table_compacts_survivors() {
        use std::arch::x86_64::*;
        let mut out = [0.0f64; 4];
        for m in 0..16u32 {
            unsafe {
                let v = _mm256_setr_pd(10.0, 11.0, 12.0, 13.0);
                let idx = _mm256_load_si256(PERM[m as usize].0.as_ptr().cast());
                _mm256_storeu_pd(out.as_mut_ptr(), perm4(v, idx));
            }
            let want: Vec<f64> = (0..4).filter(|k| m >> k & 1 == 0).map(|k| 10.0 + k as f64).collect();
            for (j, &w) in want.iter().enumerate() {
                assert!((out[j] - w).abs() < 1e-12, "mask {m:#06}: lane {j} = {} want {w}", out[j]);
            }
        }
    }

    /// The loop's countdown sampler must fire on exactly the absolute
    /// iterations the old `is_multiple_of` test did: period p for periodic
    /// references, stride 6 for non-periodic, never for `Some(0)` or with
    /// retirement disabled, including non-zero `skip`.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn retire_sample_schedule_matches_multiple_of() {
        let periods: [Option<usize>; 10] =
            [None, Some(0), Some(1), Some(2), Some(3), Some(4), Some(5), Some(6), Some(7), Some(12)];
        for period_p in periods {
            for skip in 0..=40u32 {
                for retire_on in [false, true] {
                    let mut sampler = RetireSampler::new(period_p, skip, retire_on);
                    for iter in skip..=skip + 80 {
                        let old = retire_on
                            && match period_p {
                                Some(p) => p > 0 && (iter as usize) % p == 0,
                                None => iter % 6 == 0,
                            };
                        assert_eq!(
                            sampler.due(iter),
                            old,
                            "period {period_p:?} skip {skip} iter {iter} retire_on {retire_on}"
                        );
                        if sampler.due(iter) {
                            sampler.advance();
                        }
                    }
                }
            }
        }
    }

    /// Step 5 parity: group-loop output vs the step-3 scalar output on the
    /// standard parity views (FMA contraction differs by ~1 ulp/step, so
    /// the tolerance is the usual ≥ 99.9% within 2/channel).
    #[test]
    fn group_loop_matches_scalar_on_parity_views() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let views = [
            // Boundary view with rich structure at a shallow scale.
            View::new(0.3221, 0.0493, BASE_SCALE),
            // Deep triple-spiral target, 12 orders of magnitude down.
            View::new(-1.749_438_805_518_34, 6e-16, 1e-12),
        ];
        for view in views {
            let mut a = vec![0u32; 96 * 96];
            let mut b = vec![0u32; 96 * 96];
            let _ = lane_iters(); // drain
            set_lane_iters(true);
            render_grouped(&view, 96, 96, &mut a);
            let active = groups_active(96);
            let group_iters = lane_iters();
            render_scalar(&view, 96, 96, &mut b);
            let frac = near_fraction(&a, &b);
            assert!(
                frac > 0.999,
                "scale {}: group loop matched the scalar render on only {:.4}% of pixels",
                view.scale,
                frac * 100.0
            );
            assert!(
                !active || group_iters > 0,
                "scale {}: the group loop never ran — parity tested scalar vs scalar",
                view.scale
            );
        }
    }

    /// TEMP diagnostic: print the group-vs-scalar differing pixels on the
    /// shallow parity view. cargo test --release group_diff_probe -- --ignored --nocapture
    #[test]
    #[ignore]
    fn group_diff_probe() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let view = View::new(0.3221, 0.0493, BASE_SCALE);
        let mut a = vec![0u32; 96 * 96];
        let mut b = vec![0u32; 96 * 96];
        render_grouped(&view, 96, 96, &mut a);
        // Same group render with retirement off: if the diffs vanish,
        // they are retirement false-locks, not escape verification.
        let mut a2 = vec![0u32; 96 * 96];
        set_retire(false);
        render_grouped(&view, 96, 96, &mut a2);
        set_retire(true);
        println!("group retire-on vs retire-off diffs: {}", a.iter().zip(&a2).filter(|(x, y)| x != y).count());
        render_scalar(&view, 96, 96, &mut b);
        let mut n = 0;
        for i in 0..a.len() {
            if a[i] != b[i] {
                n += 1;
                if n <= 25 {
                    println!("diff at col {} row {} group {:#08x} scalar {:#08x} chan_diff {}", i % 96, i / 96, a[i], b[i], max_channel_diff(a[i], b[i]));
                }
            }
        }
        println!("total diffs {n} / {}", a.len());
    }

    /// The group loop must run for periodic references too (v1 disabled it
    /// there): a deep interior frame goes through the group path and still
    /// renders all-interior, matching the scalar render.
    #[test]
    fn group_loop_handles_periodic_reference() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let view = View::new(-1.0, 0.0, 1e-15);
        let mut a = vec![0u32; 64 * 64];
        let mut b = vec![0u32; 64 * 64];
        let _ = lane_iters(); // drain
        set_lane_iters(true);
        render_grouped(&view, 64, 64, &mut a);
        let active = groups_active(64);
        let group_iters = lane_iters();
        render_scalar(&view, 64, 64, &mut b);
        assert_eq!(a, b, "group and scalar disagree on the interior frame");
        let interior = crate::palette::interior_color(view.depth());
        assert!(a.iter().all(|&p| p == interior), "not all interior");
        // The reference is periodic here: the group loop must have run it
        // (v1 fell back to scalar on periodic references).
        assert!(!active || group_iters > 0, "the group loop never ran on the periodic frame");
    }

    /// Wild centre: interior pixels outlive the trust limit and cross over
    /// through the group loop's crossover tail onto the direct colors.
    #[test]
    fn group_loop_wild_center_crossover() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let view = View::new(-0.9, 0.3, BASE_SCALE);
        let mut a = vec![0u32; 96 * 96];
        let mut b = vec![0u32; 96 * 96];
        let _ = lane_iters(); // drain
        set_lane_iters(true);
        render_grouped(&view, 96, 96, &mut a);
        let active = groups_active(96);
        let group_iters = lane_iters();
        render_scalar(&view, 96, 96, &mut b);
        let frac = near_fraction(&a, &b);
        assert!(frac > 0.999, "crossover frame matched on only {:.4}%", frac * 100.0);
        assert!(!active || group_iters > 0, "the group loop never ran");
    }

    /// Step-5 benchmark: boundary frames, scalar vs group loop,
    /// single-threaded (the v1 reference column was retired at the step-9
    /// v1 removal; its numbers are in the run log). Run with
    /// `cargo test --release -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn step5_benchmark() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let views = [
            ("boundary 1e-12 (triple spiral)", View::new(-1.749_438_805_518_34, 6e-16, 1e-12)),
            ("cardioid boundary BASE_SCALE", View::new(0.3221, 0.0493, BASE_SCALE)),
            ("periodic interior 1e-15", View::new(-1.0, 0.0, 1e-15)),
        ];
        let (w, h) = (256u32, 256u32);
        let reps = 10;
        let mut a = vec![0u32; (w * h) as usize];
        let mut b = vec![0u32; (w * h) as usize];
        for (label, view) in views {
            // Scalar (step-3 path).
            render_scalar(&view, w, h, &mut a);
            let t0 = Instant::now();
            for _ in 0..reps {
                render_scalar(&view, w, h, &mut a);
            }
            let scalar_ms = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;

            // Group loop.
            render_grouped(&view, w, h, &mut b);
            let _ = lane_iters(); // drain
            set_lane_iters(true);
            let t0 = Instant::now();
            for _ in 0..reps {
                render_grouped(&view, w, h, &mut b);
            }
            let group_ms = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;
            let iters = lane_iters() / reps as u64;
            let ns_lane = group_ms * 1e6 / iters.max(1) as f64;
            let match_frac = near_fraction(&a, &b) * 100.0;

            println!(
                "{label} {w}x{h}: scalar {:.3} ms | group {:.3} ms ({:.0} ns/lane-iter, {:.1}x) | match {:.4}%",
                scalar_ms,
                group_ms,
                ns_lane,
                scalar_ms / group_ms,
                match_frac,
            );
        }
    }
}
