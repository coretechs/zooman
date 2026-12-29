//! NEON pixel loop for aarch64.
//!
//! The same walk as the scalar path ([`crate::shade`]'s `walk_delta`): the
//! perturbed delta recurrence with rebasing, every bail decision checked
//! against the pixel's tracked error radius, and marginal pixels handed to
//! [`resolve_marginal`]. Only the scheduling differs.
//!
//! Eight pixels of a row run at once, as four 2-lane vectors: a NEON vector
//! holds two f64s, and one step is a long dependency chain, so four
//! interleaved chains keep the FP pipes busy. When a pixel finishes, its lane
//! is refilled with the row's next pixel. Lanes therefore stay full until the
//! row runs out, with no compaction, but each lane is on its own step.
//!
//! FMA contraction makes the arithmetic differ from the scalar path by ~1 ulp
//! per step, as in the AVX2 loop. It only removes roundings, so the error
//! radius still bounds the result.
#![cfg(target_arch = "aarch64")]

use std::arch::aarch64::*;
use std::array::from_fn;
use std::ops::Range;
use std::sync::atomic::Ordering;

use crate::orbit::PERIOD_TOL2;
use crate::palette::Palette;
use crate::shade::{reference_force_last, resolve_marginal, trusted_escape_color, FrameCtx, Outcome};

/// Vectors in flight, and the pixels they hold.
const VECS: usize = 4;
const LANES: usize = 2 * VECS;

/// Whether the NEON loop can run on this CPU: always, NEON being part of the
/// aarch64 baseline.
#[inline]
pub(crate) fn neon_available() -> bool {
    true
}

/// The state of the pixels in flight, one array slot per lane.
struct Lanes {
    /// The delta from the reference orbit and its absolute error radius.
    dre: [f64; LANES],
    dzi: [f64; LANES],
    err: [f64; LANES],
    /// The pixel's constant offset from the reference point, and the L1 norm
    /// of the whole offset.
    dcx: [f64; LANES],
    dc1: [f64; LANES],
    /// Index into the stored reference orbit.
    k: [usize; LANES],
    /// The loop tick the pixel started on.
    born: [u32; LANES],
    /// The pixel's column; `None` for a parked lane with nothing left to do.
    col: [Option<usize>; LANES],
    /// Explicit lane-active mask: true iff `col` is `Some`. Parked lanes
    /// are masked out of safety, glitch, rebase, force-last and retirement
    /// decisions, so they cannot stop the loop or affect live lanes.
    active: [bool; LANES],
    /// Retirement history, one entry per original lane (AVX2-compatible):
    /// the previous safe sample's reference point, delta, and expanded gap.
    ret_valid: [bool; LANES],
    ret_rr: [f64; LANES],
    ret_ri: [f64; LANES],
    ret_dr: [f64; LANES],
    ret_di: [f64; LANES],
    ret_last_gap: [f64; LANES],
    /// Steps until this lane's next retirement sample. Absolute iteration is
    /// `skip + (tick - born)`, so this counts down from a per-row initial
    /// phase; it is reset on fill/refill, not on rebase.
    sample_cd: [u32; LANES],
}

impl Lanes {
    /// Start `col` in `lane`, or idle the lane when the row has run out.
    fn fill(
        &mut self,
        lane: usize,
        col: Option<usize>,
        ctx: &FrameCtx<'_>,
        dcy: f64,
        tick: u32,
        sample_cd_init: u32,
    ) {
        self.col[lane] = col;
        self.born[lane] = tick;
        self.ret_valid[lane] = false;
        self.ret_rr[lane] = 0.0;
        self.ret_ri[lane] = 0.0;
        self.ret_dr[lane] = 0.0;
        self.ret_di[lane] = 0.0;
        self.ret_last_gap[lane] = f64::MAX;
        self.sample_cd[lane] = sample_cd_init;
        let Some(col) = col else {
            self.park(lane);
            return;
        };
        self.active[lane] = true;
        let dcx = ctx.dcx(col as f64 - ctx.half_w);
        let (dre, dzi, err) = ctx.seed_at(dcx, dcy);
        self.dre[lane] = dre;
        self.dzi[lane] = dzi;
        self.err[lane] = err;
        self.dcx[lane] = dcx;
        self.dc1[lane] = dcx.abs() + dcy.abs();
        // Seeds are only taken on non-periodic references, below the trust
        // limit, so the seeded index never needs the cycle wrap.
        self.k[lane] = ctx.skip as usize;
        debug_assert!(self.k[lane] < ctx.reference.zre.len());
    }

    /// Make an idle lane explicitly inert: zero state, reference index 0,
    /// no retirement history, and the active mask cleared.
    fn park(&mut self, lane: usize) {
        self.active[lane] = false;
        self.dre[lane] = 0.0;
        self.dzi[lane] = 0.0;
        self.err[lane] = 0.0;
        self.dcx[lane] = 0.0;
        self.dc1[lane] = 0.0;
        self.k[lane] = 0;
        self.ret_valid[lane] = false;
        self.ret_rr[lane] = 0.0;
        self.ret_ri[lane] = 0.0;
        self.ret_dr[lane] = 0.0;
        self.ret_di[lane] = 0.0;
        self.ret_last_gap[lane] = f64::MAX;
        self.sample_cd[lane] = 0;
    }
}

/// Shade the pixels of `line` in `cols`, except those `interior` already
/// knows are inside the set (they get the interior colour). `row_off_px` is
/// the row's offset from the view centre. Returns the pixels per [`Outcome`].
pub(crate) fn shade_row(
    ctx: &FrameCtx<'_>,
    line: &mut [u32],
    cols: Range<usize>,
    row_off_px: f64,
    interior: impl Fn(usize) -> bool,
    palette: &Palette,
) -> [usize; 3] {
    // Safety: NEON is part of the aarch64 baseline, and the only memory the
    // intrinsics touch is the fixed-size lane arrays.
    unsafe { shade_row_neon(ctx, line, cols, row_off_px, interior, palette) }
}

#[inline(always)]
unsafe fn shade_row_neon(
    ctx: &FrameCtx<'_>,
    line: &mut [u32],
    cols: Range<usize>,
    row_off_px: f64,
    interior: impl Fn(usize) -> bool,
    palette: &Palette,
) -> [usize; 3] {
    const EPS: f64 = f64::EPSILON;
    let reference = ctx.reference;
    // One length for both, so the compiler checks each index once.
    let zre = &reference.zre[..];
    let zim = &reference.zim[..zre.len()];
    let force_last = reference_force_last(reference);
    let cycle_start = reference.cycle_start;
    let wrap_at = if reference.cycle_len > 0 { cycle_start + reference.cycle_len } else { usize::MAX };
    let dcy = ctx.dcy(row_off_px);
    let budget = ctx.max_iter.saturating_sub(ctx.skip);
    // Retirement setup mirrors the AVX2 group constants: per-lane cycle
    // retirement is enabled for periodic references and non-periodic
    // non-wild references unless the measured interior probe or a test hook
    // disables it. Periodic references use the reference-period tolerance
    // and min_iter = 2p; non-periodic ones use the stride-6 tolerance
    // (override-aware RETIRE_TOL2 default 1e-16).
    let period_p = reference.period.map(|p| p as usize);
    let retire_on = crate::simd::retire_enabled()
        && ctx.retire
        && (period_p.is_some() || reference.wild_from > ctx.max_iter);
    let retire_tol = match period_p {
        Some(_) => PERIOD_TOL2,
        None => crate::simd::retire_tol2(),
    };
    let retire_min_iter = match period_p {
        Some(p) => p.saturating_mul(2).min(u32::MAX as usize) as u32,
        None => 0,
    };
    let sample_period = if retire_on {
        match period_p {
            Some(p) if p > 0 => Some(p),
            Some(_) => None,
            None => Some(6usize),
        }
    } else {
        None
    };
    let sample_cd_init = match sample_period {
        Some(period) => {
            let rem = (ctx.skip as usize) % period;
            if rem == 0 { 0 } else { (period - rem) as u32 }
        }
        None => 0,
    };

    let bail = vdupq_n_f64(16.0);
    let two = vdupq_n_f64(2.0);
    let eps = vdupq_n_f64(EPS);
    let eps2 = vdupq_n_f64(2.0 * EPS);
    let eps16 = vdupq_n_f64(16.0 * EPS);
    let rerr = vdupq_n_f64(reference.cycle_err);
    let rerr2 = vdupq_n_f64(2.0 * reference.cycle_err);
    let dcy_v = vdupq_n_f64(dcy);
    let zero = vdupq_n_f64(0.0);
    let all_ones = vdupq_n_u64(u64::MAX);
    let any = |m: uint64x2_t| vmaxvq_u32(vreinterpretq_u32_u64(m)) != 0;

    let mut counts = [0usize; 3];
    let mut pending = cols;
    // The next column that needs the loop; known-interior ones are painted
    // on the way past.
    let mut next_col = |line: &mut [u32], counts: &mut [usize; 3]| {
        for col in pending.by_ref() {
            if !interior(col) {
                return Some(col);
            }
            line[col] = palette.interior;
            counts[Outcome::Interior as usize] += 1;
        }
        None
    };

    let mut lanes = Lanes {
        dre: [0.0; LANES],
        dzi: [0.0; LANES],
        err: [0.0; LANES],
        dcx: [0.0; LANES],
        dc1: [0.0; LANES],
        k: [0; LANES],
        born: [0; LANES],
        col: [None; LANES],
        active: [false; LANES],
        ret_valid: [false; LANES],
        ret_rr: [0.0; LANES],
        ret_ri: [0.0; LANES],
        ret_dr: [0.0; LANES],
        ret_di: [0.0; LANES],
        ret_last_gap: [f64::MAX; LANES],
        sample_cd: [0; LANES],
    };
    // Steps taken since the row began; a lane is on step `skip + tick - born`.
    let mut tick = 0u32;
    for lane in 0..LANES {
        let col = next_col(line, &mut counts);
        lanes.fill(lane, col, ctx, dcy, tick, sample_cd_init);
    }
    #[cfg(test)]
    let mut lane_iters = 0u64;
    let store = |a: &mut [f64; LANES], v: &[float64x2_t; VECS]| {
        for (a, &v) in a.chunks_exact_mut(2).zip(v) {
            vst1q_f64(a.as_mut_ptr(), v);
        }
    };

    loop {
        // Run until a lane needs attention: one leaves the safe zone, or the
        // oldest pixel uses up its budget.
        let Some(stop) = (0..LANES)
            .filter(|&l| lanes.active[l])
            .map(|l| lanes.born[l] + budget)
            .min()
        else {
            break;
        };
        let from = tick;

        let active_lanes = lanes.active;
        let active: [uint64x2_t; VECS] = from_fn(|i| {
            let bits = [
                if active_lanes[2 * i] { u64::MAX } else { 0 },
                if active_lanes[2 * i + 1] { u64::MAX } else { 0 },
            ];
            vld1q_u64(bits.as_ptr())
        });
        let load = |a: &[f64; LANES]| -> [float64x2_t; VECS] { from_fn(|i| vld1q_f64(a[2 * i..2 * i + 2].as_ptr())) };
        let (mut dre, mut dzi, mut err) = (load(&lanes.dre), load(&lanes.dzi), load(&lanes.err));
        let (dcx, dc1) = (load(&lanes.dcx), load(&lanes.dc1));
        let mut k = lanes.k;
        let mut sample_cd = lanes.sample_cd;
        let (mut m, mut zabs, mut ez) = ([zero; VECS], [zero; VECS], [zero; VECS]);
        let mut safe = [vdupq_n_u64(0); VECS];
        let mut stopped = false;
        let mut retired_bits = 0u32;

        while tick < stop {
            let (mut rr, mut ri, mut zr, mut zi) = ([zero; VECS], [zero; VECS], [zero; VECS], [zero; VECS]);
            let mut glitch = [vdupq_n_u64(0); VECS];
            let mut all_safe = vdupq_n_u64(u64::MAX);
            let mut any_glitch = vdupq_n_u64(0);
            for i in 0..VECS {
                let (a, b) = (k[2 * i], k[2 * i + 1]);
                debug_assert!(a < zre.len() && b < zre.len(), "lane reference index out of bounds");
                rr[i] = vld1q_lane_f64::<1>(&zre[b], vld1q_dup_f64(&zre[a]));
                ri[i] = vld1q_lane_f64::<1>(&zim[b], vld1q_dup_f64(&zim[a]));
                zr[i] = vaddq_f64(rr[i], dre[i]);
                zi[i] = vaddq_f64(ri[i], dzi[i]);
                m[i] = vfmaq_f64(vmulq_f64(zr[i], zr[i]), zi[i], zi[i]);
                zabs[i] = vsqrtq_f64(m[i]);
                // Error of the computed z: delta error, reference and sum
                // rounding, and the cycle truncation.
                let r1 = vaddq_f64(vabsq_f64(rr[i]), vabsq_f64(ri[i]));
                let rounding = vfmaq_f64(vmulq_f64(eps, r1), eps2, zabs[i]);
                ez[i] = vaddq_f64(vaddq_f64(err[i], rounding), rerr);
                // Provably still inside the bail disk. False for a NaN.
                let lo = vsubq_f64(bail, ez[i]);
                let inside = vandq_u64(vcleq_f64(m[i], vmulq_f64(lo, lo)), vcltq_f64(ez[i], bail));
                // Parked lanes are inert: always safe, never glitch/rebase.
                safe[i] = vorrq_u64(vandq_u64(inside, active[i]), veorq_u64(active[i], all_ones));
                all_safe = vandq_u64(all_safe, safe[i]);
                // |z| < |d|: the delta is no longer small, so rebase.
                let d2 = vfmaq_f64(vmulq_f64(dre[i], dre[i]), dzi[i], dzi[i]);
                glitch[i] = vandq_u64(vcltq_f64(m[i], d2), active[i]);
                any_glitch = vorrq_u64(any_glitch, glitch[i]);
            }
            if vminvq_u32(vreinterpretq_u32_u64(all_safe)) == 0 {
                stopped = true;
                break;
            }

            // Interior detection: stride-6 gap retirement for non-periodic
            // references, or the reference-period lock for periodic ones.
            // Same rule and history update as the AVX2 group loop; sampling
            // is driven by per-lane countdowns so no modulo runs in the loop.
            retired_bits = 0;
            if retire_on && sample_period.is_some() {
                let mut any_due = false;
                for lane in 0..LANES {
                    if active_lanes[lane] && sample_cd[lane] == 0 {
                        any_due = true;
                        break;
                    }
                }
                if any_due {
                    let (mut rrs, mut ris, mut drs, mut dis, mut ezs) =
                        ([0.0; LANES], [0.0; LANES], [0.0; LANES], [0.0; LANES], [0.0; LANES]);
                    store(&mut rrs, &rr);
                    store(&mut ris, &ri);
                    store(&mut drs, &dre);
                    store(&mut dis, &dzi);
                    store(&mut ezs, &ez);
                    let mut safe_s = [0u64; LANES];
                    for i in 0..VECS {
                        let bits: [u64; 2] =
                            [vgetq_lane_u64::<0>(safe[i]), vgetq_lane_u64::<1>(safe[i])];
                        safe_s[2 * i] = bits[0];
                        safe_s[2 * i + 1] = bits[1];
                    }
                    for lane in 0..LANES {
                        if !active_lanes[lane] || sample_cd[lane] != 0 || safe_s[lane] == 0 {
                            continue;
                        }
                        let (rr_v, ri_v) = (rrs[lane], ris[lane]);
                        let (dr_v, di_v) = (drs[lane], dis[lane]);
                        // A lane that would rebase this step must not be
                        // retired from a stale previous sample.
                        let zr_v = rr_v + dr_v;
                        let zi_v = ri_v + di_v;
                        if zr_v * zr_v + zi_v * zi_v < dr_v * dr_v + di_v * di_v {
                            lanes.ret_valid[lane] = false;
                            lanes.ret_last_gap[lane] = f64::MAX;
                            continue;
                        }
                        let dr = (rr_v - lanes.ret_rr[lane]) + (dr_v - lanes.ret_dr[lane]);
                        let di = (ri_v - lanes.ret_ri[lane]) + (di_v - lanes.ret_di[lane]);
                        let gap2 = dr * dr + di * di;
                        let iter = ctx.skip + (tick - lanes.born[lane]);
                        if lanes.ret_valid[lane] && iter >= retire_min_iter {
                            let prev = lanes.ret_last_gap[lane];
                            if gap2 < retire_tol
                                && prev < f64::MAX
                                && gap2 < prev
                                && gap2 < prev * 0.5
                                && ezs[lane] <= 1e-9
                            {
                                retired_bits |= 1 << lane;
                            }
                            lanes.ret_last_gap[lane] = gap2;
                        } else if lanes.ret_valid[lane] && iter < retire_min_iter {
                            lanes.ret_last_gap[lane] = gap2;
                        }
                        lanes.ret_rr[lane] = rr_v;
                        lanes.ret_ri[lane] = ri_v;
                        lanes.ret_dr[lane] = dr_v;
                        lanes.ret_di[lane] = di_v;
                        lanes.ret_valid[lane] = true;
                    }
                }
            }

            // Rebase onto the start of the reference, for a glitch or because
            // the reference is about to leave the bail disk. R_0 is zero.
            let at_force_last = force_last != usize::MAX
                && (0..LANES).any(|lane| active_lanes[lane] && k[lane] >= force_last);
            if any(any_glitch) || at_force_last {
                for i in 0..VECS {
                    let ended: [u64; 2] = from_fn(|j| {
                        let lane = 2 * i + j;
                        if active_lanes[lane] && force_last != usize::MAX && k[lane] >= force_last {
                            u64::MAX
                        } else {
                            0
                        }
                    });
                    let rebase =
                        vandq_u64(vorrq_u64(glitch[i], vld1q_u64(ended.as_ptr())), active[i]);
                    dre[i] = vbslq_f64(rebase, zr[i], dre[i]);
                    dzi[i] = vbslq_f64(rebase, zi[i], dzi[i]);
                    err[i] = vbslq_f64(rebase, ez[i], err[i]);
                    rr[i] = vbslq_f64(rebase, zero, rr[i]);
                    ri[i] = vbslq_f64(rebase, zero, ri[i]);
                    if vgetq_lane_u64::<0>(rebase) != 0 {
                        k[2 * i] = 0;
                        lanes.ret_valid[2 * i] = false;
                        lanes.ret_last_gap[2 * i] = f64::MAX;
                    }
                    if vgetq_lane_u64::<1>(rebase) != 0 {
                        k[2 * i + 1] = 0;
                        lanes.ret_valid[2 * i + 1] = false;
                        lanes.ret_last_gap[2 * i + 1] = f64::MAX;
                    }
                }
            }

            for i in 0..VECS {
                // d' = d·(2R + d) + dc
                let (dr, di) = (dre[i], dzi[i]);
                let ar = vfmaq_f64(dr, two, rr[i]);
                let ai = vfmaq_f64(di, two, ri[i]);
                let ndre = vfmsq_f64(vfmaq_f64(dcx[i], ar, dr), ai, di);
                let ndzi = vfmaq_f64(vfmaq_f64(dcy_v, ar, di), ai, dr);
                // The scalar path's error propagation: |f(d+e) − f(d)| ≤
                // 2|z|e + e², plus the step's rounding and the reference's
                // own error. Unlike scalar/AVX2, this loop charges rerr2*d1
                // on a rebase too; conservative, left for the separate
                // golden-gated P2.4 rerr-masking change.
                let r1 = vaddq_f64(vabsq_f64(rr[i]), vabsq_f64(ri[i]));
                let d1 = vaddq_f64(vabsq_f64(dr), vabsq_f64(di));
                let nd1 = vaddq_f64(vabsq_f64(ndre), vabsq_f64(ndzi));
                let r1d1 = vmulq_f64(r1, d1);
                let size = vaddq_f64(vfmaq_f64(vfmaq_f64(dc1[i], two, r1d1), d1, d1), nd1);
                let mut inject = vfmaq_f64(vmulq_f64(eps2, dc1[i]), eps16, size);
                inject = vfmaq_f64(vfmaq_f64(inject, eps2, r1d1), rerr2, d1);
                let growth = vfmaq_f64(err[i], two, vaddq_f64(zabs[i], ez[i]));
                let nerr = vfmaq_f64(inject, err[i], growth);
                // Keep parked lanes at their inert zero state.
                dre[i] = vbslq_f64(active[i], ndre, zero);
                dzi[i] = vbslq_f64(active[i], ndzi, zero);
                err[i] = vbslq_f64(active[i], nerr, zero);
            }
            for lane in 0..LANES {
                if active_lanes[lane] {
                    let kk = k[lane];
                    k[lane] = if kk + 1 == wrap_at { cycle_start } else { kk + 1 };
                }
            }
            if let Some(period) = sample_period {
                let after_sample = (period - 1) as u32;
                for lane in 0..LANES {
                    if active_lanes[lane] {
                        sample_cd[lane] = if sample_cd[lane] == 0 {
                            after_sample
                        } else {
                            sample_cd[lane] - 1
                        };
                    }
                }
            }
            tick += 1;
            if retired_bits != 0 {
                break;
            }
        }

        store(&mut lanes.dre, &dre);
        store(&mut lanes.dzi, &dzi);
        store(&mut lanes.err, &err);
        lanes.k = k;
        lanes.sample_cd = sample_cd;
        if let Some(diag) = ctx.diag {
            let stepped = (tick - from) as u64;
            let active_n = lanes.col.iter().flatten().count() as u64;
            diag.lane_iters.fetch_add(active_n * stepped, Ordering::Relaxed);
            diag.group_trips.fetch_add(stepped, Ordering::Relaxed);
        }
        #[cfg(test)]
        {
            lane_iters += lanes.col.iter().flatten().count() as u64 * (tick - from) as u64;
        }

        if stopped {
            let (mut ms, mut zs, mut es) = ([0.0; LANES], [0.0; LANES], [0.0; LANES]);
            store(&mut ms, &m);
            store(&mut zs, &zabs);
            store(&mut es, &ez);
            for lane in 0..LANES {
                let half = safe[lane / 2];
                let is_safe = if lane % 2 == 0 { vgetq_lane_u64::<0>(half) } else { vgetq_lane_u64::<1>(half) };
                let Some(col) = lanes.col[lane] else {
                    lanes.park(lane);
                    continue;
                };
                if is_safe != 0 {
                    continue;
                }
                // A decisive escape is one the error radius can't undo.
                let hi = 16.0 + es[lane];
                let iter = ctx.skip + (tick - lanes.born[lane]);
                let color = (ms[lane] > hi * hi)
                    .then(|| trusted_escape_color(palette, iter, ms[lane], zs[lane], es[lane]))
                    .flatten();
                let outcome = if color.is_some() { Outcome::Escaped } else { Outcome::FellBack };
                line[col] =
                    color.unwrap_or_else(|| resolve_marginal(ctx, col as f64 - ctx.half_w, row_off_px, palette));
                counts[outcome as usize] += 1;
                let col = next_col(line, &mut counts);
                lanes.fill(lane, col, ctx, dcy, tick, sample_cd_init);
            }
        } else {
            for lane in 0..LANES {
                let Some(col) = lanes.col[lane] else { continue };
                let retired = retired_bits & (1 << lane) != 0;
                let exhausted = tick - lanes.born[lane] >= budget;
                if retired || exhausted {
                    line[col] = palette.interior;
                    counts[Outcome::Interior as usize] += 1;
                    let col = next_col(line, &mut counts);
                    lanes.fill(lane, col, ctx, dcy, tick, sample_cd_init);
                }
            }
        }
    }
    #[cfg(test)]
    crate::simd::count_lane_iters(lane_iters, tick as u64);
    counts
}

#[cfg(test)]
mod tests {
    use crate::shade::{self, FLAG_LOCK};
    use crate::simd::{lane_iters, set_lane_iters};
    use crate::view::{View, BASE_SCALE};

    /// Pixels more than 2 per RGB channel apart.
    fn differing(a: &[u32], b: &[u32]) -> usize {
        let far = |a: u32, b: u32| (0..3).any(|c| (a >> (8 * c) & 0xFF).abs_diff(b >> (8 * c) & 0xFF) > 2);
        a.iter().zip(b).filter(|(&a, &b)| far(a, b)).count()
    }

    /// The NEON loop against the scalar path and the full-precision direct
    /// render, over every kind of frame it has to handle. No pixel may be
    /// visibly off: a wrong escape or interior verdict always is.
    #[test]
    fn neon_loop_matches_the_scalar_and_direct_renders() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        shade::set_sa_skip(true);
        // The direct render has no colour stretch to compare against.
        shade::set_adaptive_norm(false);
        let spiral = |scale| View::new(-1.749_438_805_518_34, 6e-16, scale);
        let mut seeded = 0;
        for (label, view) in [
            ("partly pre-classified", View::new(-0.75, 0.2, BASE_SCALE)),
            ("boundary", View::new(0.3221, 0.0493, BASE_SCALE)),
            ("escaping reference", View::new(-0.9, 0.3, BASE_SCALE)),
            ("seahorse valley", View::new(-0.743643887037151, 0.13182590420533, 1e-10)),
            ("period-1 reference", View::new(-0.6, 0.0, 1e-6)),
            ("period-2 bulb edge", View::new(-1.0, 0.24, 1e-3)),
            ("period-3 bulb edge", View::new(-0.1226, 0.83, 8e-4)),
            ("minibrot", View::new(-1.754877666, 0.0, 1e-4)),
            ("cusp", View::new(0.2499, 0.0, 1e-6)),
            ("Misiurewicz point", View::new(-0.7084906202417728, 0.30853658693241465, 1.613335761796826e-14)),
            ("spiral", spiral(1e-24)),
            ("deep spiral", spiral(1e-80)),
            ("preperiodic reference", View::new(0.0, 1.0, 1e-100)),
        ] {
            // Widths that aren't multiples of the lane count, and one row
            // with fewer pixels than lanes.
            for (w, h) in if view.scale < 1e-20 { [(23u32, 13u32), (9, 3)] } else { [(75, 41), (9, 3)] } {
                let n = (w * h) as usize;
                let (mut neon, mut scalar, mut direct) = (vec![0u32; n], vec![0u32; n], vec![0u32; n]);
                shade::set_simd_groups(true);
                set_lane_iters(true);
                let _ = shade::perturbation_stats(); // drain
                let meta = shade::render(&view, w, h, &mut neon);
                let (_, _, neon_exact) = shade::perturbation_stats();
                // The tiny frame can be pre-classified as a whole.
                assert!(lane_iters() > 0 || w < 10, "{label}: the NEON loop never ran");
                shade::set_simd_groups(false);
                shade::render(&view, w, h, &mut scalar);
                let (_, _, scalar_exact) = shade::perturbation_stats();
                shade::set_simd_groups(true);
                shade::render_direct(&view, w, h, &mut direct);
                // A looser error bound (a missed rebase, say) still renders
                // correctly, but only by sending pixels to the slow exact path.
                assert!(
                    neon_exact <= scalar_exact + n / 50,
                    "{label} {w}x{h}: {neon_exact} exact re-derivations, scalar needs {scalar_exact}"
                );
                seeded += (meta.seed_skip > 0) as usize;
                assert_eq!(differing(&neon, &scalar), 0, "{label} {w}x{h}: NEON vs scalar");
                assert_eq!(differing(&neon, &direct), 0, "{label} {w}x{h}: NEON vs direct");
            }
        }
        assert!(seeded >= 3, "only {seeded} frames started from a series seed");
        shade::set_adaptive_norm(true);
    }

    /// Non-periodic stride-6 retirement must engage on the NEON loop (fewer
    /// lane-iterations) without changing pixels relative to retirement off
    /// or the scalar rigorous walk. The boundary view has a non-periodic,
    /// non-wild reference; analytic preclassification is turned off so its
    /// cardioid interior pixels go through the loop.
    #[test]
    fn neon_retirement_matches_unretired_nonperiodic() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let view = View::new(0.3221, 0.0493, BASE_SCALE);
        let (w, h) = (96u32, 64u32);
        let n = (w * h) as usize;
        let (mut on, mut off, mut scalar) = (vec![0u32; n], vec![0u32; n], vec![0u32; n]);
        shade::set_simd_groups(true);
        shade::set_analytic_interior(false);
        crate::simd::set_retire(false);
        let _ = lane_iters();
        set_lane_iters(true);
        shade::render(&view, w, h, &mut off);
        let off_iters = lane_iters();
        set_lane_iters(true);
        crate::simd::set_retire(true);
        shade::render(&view, w, h, &mut on);
        let on_iters = lane_iters();
        crate::simd::set_retire(true);
        shade::set_simd_groups(false);
        shade::render(&view, w, h, &mut scalar);
        shade::set_simd_groups(true);
        shade::set_analytic_interior(true);
        assert!(off_iters > 0, "NEON loop never ran with retirement off");
        assert!(
            on_iters < off_iters,
            "retirement did not reduce lane-iterations: on {on_iters}, off {off_iters}"
        );
        assert_eq!(differing(&on, &off), 0, "retirement changed NEON pixels");
        assert_eq!(differing(&on, &scalar), 0, "NEON retirement vs scalar");
    }

    /// Periodic reference-period lock (PERIOD_TOL2, min_iter = 2p, sample
    /// every p via the per-lane counter) must engage and preserve pixels.
    #[test]
    fn neon_periodic_lock_matches_unretired_interior() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let view = View::new(-1.0, 0.0, 1e-6);
        let (w, h) = (32u32, 12u32);
        let n = (w * h) as usize;
        let (mut on, mut off, mut scalar) = (vec![0u32; n], vec![0u32; n], vec![0u32; n]);
        shade::set_simd_groups(true);
        crate::simd::set_retire(false);
        let _ = lane_iters();
        set_lane_iters(true);
        shade::render(&view, w, h, &mut off);
        let off_iters = lane_iters();
        set_lane_iters(true);
        crate::simd::set_retire(true);
        shade::render(&view, w, h, &mut on);
        let on_iters = lane_iters();
        crate::simd::set_retire(true);
        shade::set_simd_groups(false);
        shade::render(&view, w, h, &mut scalar);
        shade::set_simd_groups(true);
        assert!(off_iters > 0, "NEON loop never ran with retirement off");
        assert!(
            on_iters < off_iters,
            "periodic lock did not reduce lane-iterations: on {on_iters}, off {off_iters}"
        );
        assert_eq!(differing(&on, &off), 0, "periodic lock changed NEON pixels");
        assert_eq!(differing(&on, &scalar), 0, "NEON periodic lock vs scalar");
    }

    /// Short/odd rows leave lanes parked once the row runs out. Parked lanes
    /// must stay inert (masked out of safety/glitch/rebase/force-last, k
    /// fixed at 0) while live lanes keep matching the scalar render.
    #[test]
    fn neon_parked_lanes_are_inert_on_short_rows() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        shade::set_adaptive_norm(false);
        let views = [
            ("boundary", View::new(0.3221, 0.0493, BASE_SCALE)),
            ("deep period-2 interior", View::new(-1.0, 0.0, 1e-6)),
        ];
        for (label, view) in views {
            for (w, h) in [(17u32, 2u32), (9, 3), (3, 2)] {
                let n = (w * h) as usize;
                let (mut neon, mut scalar) = (vec![0u32; n], vec![0u32; n]);
                shade::set_simd_groups(true);
                let _ = lane_iters();
                set_lane_iters(true);
                shade::render(&view, w, h, &mut neon);
                let iters = lane_iters();
                shade::set_simd_groups(false);
                shade::render(&view, w, h, &mut scalar);
                shade::set_simd_groups(true);
                assert!(
                    iters > 0 || w < 9,
                    "{label} {w}x{h}: NEON loop never ran on a row with parked lanes"
                );
                assert_eq!(differing(&neon, &scalar), 0, "{label} {w}x{h}: NEON vs scalar");
            }
        }
        shade::set_adaptive_norm(true);
    }
}
