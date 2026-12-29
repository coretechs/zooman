//! Scalar perturbed + direct shading paths — step 3 of REWRITE.md and the
//! verified rebasing core's scalar side.
//!
//! The architecture, in the order a frame meets it:
//!
//! - **Perturbation with rebasing** ([`walk_delta`]): each pixel iterates
//!   its delta `z_n = R_k + d_n` against the frame's reference orbit
//!   ([`ReferenceOrbitN`], cycle-truncated so deep-interior frames run the
//!   whole budget against a handful of stored points). When `|z| < |d|` or
//!   the reference is about to leave the bail disk, the pixel rebases to
//!   the start of the orbit — exact for the Mandelbrot recurrence, no
//!   per-pixel fixed-point crossover.
//! - **Per-pixel error verification**: the walk carries a rigorous absolute
//!   error radius on the delta; bail decisions and escape colours are
//!   checked against it, and anything marginal is re-derived exactly from
//!   `c` in fixed point ([`shade_rederive`], a dynamic-limb loop that
//!   allocates nothing per pixel). No frame-level gate decides
//!   correctness.
//! - **Colour** ([`Palette`]): smooth escape counts through a depth-blended
//!   cosine ramp, with a per-frame adaptive stretch measured by
//!   [`escape_samples`] — the same walk, run lightly.
//! - **Direct path**: per-pixel fixed-point iteration for frames below
//!   [`F64_DELTA_FLOOR`] and the oracle for the tests.
//!
//! Single-threaded [`render`] and [`render_direct`], plus
//! [`render_extents_in`]'s rayon-pool variant: the app's worker renders on
//! a pool sized to the frame budget, so a moving frame never floods the
//! whole machine.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use rayon::prelude::*;

use crate::view::{View, BASE_SCALE};
use crate::palette::Palette;
use crate::fxn::{frac_for_scale, FxN, MUL_LIMBS};
use crate::orbit::{ReferenceOrbitN, SEED_TABLE_CAP};
use crate::orbit::PERIOD_TOL2;

/// Pixel-outcome counters for the perturbed path (diagnostics), aggregated
/// per row so the atomics never contend per pixel. Mirrors v1's
/// `fractal.rs` until step 9 retires that path.
static PERT_ESCAPED: AtomicUsize = AtomicUsize::new(0);
static PERT_INTERIOR: AtomicUsize = AtomicUsize::new(0);
static PERT_FALLBACK: AtomicUsize = AtomicUsize::new(0);
/// Analytic interior pre-classification (step 4): on shallow frames, pixels
/// inside the main cardioid or period-2 bulb are shaded interior without
/// running the orbit. Default on; the flag lets tests compare both ways.
static ANALYTIC_INTERIOR: AtomicBool = AtomicBool::new(true);
/// Group loop (steps 5/8 — AVX2 on x86_64, NEON on aarch64): on when the
/// CPU has it, on any perturbed frame with room for a full 8-pixel group —
/// periodic references included, the group path carrying its own vectorized
/// period detection. The flag lets tests compare group vs scalar renders.
static SIMD_GROUPS: AtomicBool = AtomicBool::new(true);
/// The series-approximation seed (see [`sa_skip`]): on by default; the flag
/// lets tests and the parity benchmark compare seeded vs plain renders
/// (and takes [`FLAG_LOCK`]).
static SA_SKIP: AtomicBool = AtomicBool::new(true);
/// Serialises every test that flips the process-global render flags
/// (`SIMD_GROUPS`, the analytic-interior flag, the series-approximation
/// seed), so a "grouped" render can only ever be that.
/// Plain render-parity tests take it too: today the flags only choose
/// paths, but a test rendering without the lock can still be perturbed
/// the moment a flag changes rendered *output*.
pub(crate) static FLAG_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
#[cfg(test)]
static TEMP_STEPS: AtomicUsize = AtomicUsize::new(0);

/// `(escaped, interior, fell-back-to-direct)` pixel counts since the last read.
pub fn perturbation_stats() -> (usize, usize, usize) {
    (
        PERT_ESCAPED.swap(0, Ordering::Relaxed),
        PERT_INTERIOR.swap(0, Ordering::Relaxed),
        PERT_FALLBACK.swap(0, Ordering::Relaxed),
    )
}

/// Toggle the series-approximation seed. Off ⇒ every pixel iterates from
/// step 0 (the pre-SA behaviour); tests and benchmarks force one way.
pub fn set_sa_skip(on: bool) {
    SA_SKIP.store(on, Ordering::Relaxed);
}

/// Whether the series-approximation seed is enabled.
pub fn sa_skip_enabled() -> bool {
    SA_SKIP.load(Ordering::Relaxed)
}

/// Test hook: force the frame's skip to a fixed value, ignoring the probe
/// (clamped below the trust limit like the probe's own choice). `None`
/// restores the probe-driven decision. Used by the parity/timing sweep.
static SA_OVERRIDE: AtomicU32 = AtomicU32::new(u32::MAX);

/// Crossover-tail march precision: on (default) a straggler's march past
/// the trust limit runs in f64 from the limit z — the stragglers are
/// parabolic-boundary orbits whose average Lyapunov growth is ~0, so the
/// 2^-53-per-step drift stays ~1e-13 over the budget. Off: the march is
/// the full fixed-point `shade_direct_from`.
static TAIL_F64: AtomicBool = AtomicBool::new(true);

/// Toggle the f64 crossover march (tests / the parity benchmark).
pub fn set_tail_f64(on: bool) {
    TAIL_F64.store(on, Ordering::Relaxed);
}

/// Force the series-approximation skip for testing; `None` = auto.
pub fn set_sa_override(skip: Option<u32>) {
    SA_OVERRIDE.store(skip.unwrap_or(u32::MAX), Ordering::Relaxed);
}

/// Re-sweep hook (see [`SA_LIN_TOL2`]): override the probe's linear-regime
/// exit tolerance. `u64::MAX` — the bits of an f64 that is never stored —
/// restores the default.
static SA_LIN_TOL2_OVERRIDE: AtomicU64 = AtomicU64::new(u64::MAX);
/// Re-sweep hook (see [`SA_MARGIN`]): override the margin the min-event
/// keeps, packed as `(num << 32) | den`. `0` (a zero margin is meaningless)
/// restores the default.
static SA_MARGIN_OVERRIDE: AtomicU64 = AtomicU64::new(0);
/// Re-sweep hook (see [`SA_BMAX`]): override the seed table's growth cap.
/// `u64::MAX` — the bits of an f64 that is never stored — restores the
/// default.
static SA_BMAX_OVERRIDE: AtomicU64 = AtomicU64::new(u64::MAX);

/// Re-sweep hook: override [`SA_LIN_TOL2`]; `None` = the default. Set under
/// [`FLAG_LOCK`] like the other render-flag setters.
pub fn set_sa_lin_tol2(tol2: Option<f64>) {
    SA_LIN_TOL2_OVERRIDE.store(tol2.map_or(u64::MAX, f64::to_bits), Ordering::Relaxed);
}

/// Re-sweep hook: override [`SA_MARGIN`]; `None` = the default. Set under
/// [`FLAG_LOCK`] like the other render-flag setters.
pub fn set_sa_margin(margin: Option<(u32, u32)>) {
    SA_MARGIN_OVERRIDE.store(
        margin.map_or(0, |(n, d)| ((n as u64) << 32) | d as u64),
        Ordering::Relaxed,
    );
}

/// Re-sweep hook: override [`SA_BMAX`]; `None` = the frame's
/// depth-adaptive default (see [`sa_bmax`]). Set under [`FLAG_LOCK`] like
/// the other render-flag setters.
pub fn set_sa_bmax(bmax: Option<f64>) {
    SA_BMAX_OVERRIDE.store(bmax.map_or(u64::MAX, f64::to_bits), Ordering::Relaxed);
}

/// Whether `MB_BENCH` is set — read once per process, not once per frame
/// (the env probe costs a lock and an allocation each `render_impl` call).
fn bench_enabled() -> bool {
    static BENCH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *BENCH.get_or_init(|| std::env::var_os("MB_BENCH").is_some())
}

/// Bail-out radius squared for `|z|²`. Copied from v1's `fractal.rs`,
/// which keeps it module-private: the smooth-coloring tolerance makes the
/// exact threshold invisible, and staying at 2⁸ keeps the escape check
/// cheap in f64.
pub(crate) const BAIL_SQUARED: f64 = 256.0;

/// Below this per-pixel step, `offset * step` stops being a normal f64
/// (subnormals start losing mantissa bits), so the f64 perturbation delta
/// loop can no longer place pixels: those frames render per-pixel in full
/// fixed-point precision instead. Copied from v1's `fractal.rs`, which
/// keeps it module-private.
const F64_DELTA_FLOOR: f64 = 1e-305;

/// Frames no deeper than this (in decades from [`BASE_SCALE`]) get the
/// analytic interior pre-classification. Below it the closed forms are cheap
/// relative to an orbit step and interior-heavy frames are common; deeper
/// frames leave the verdict to the perturbed path's period detection, which
/// stays the authority (and whose f64 delta would lose resolution anyway).
const PRECLASSIFY_MAX_DEPTH: f64 = 2.0;

/// True when `c = c_re + c_im·i` sits in the interior of the main cardioid
/// or of the period-2 bulb — the two hyperbolic components whose closed
/// forms make membership exact and iteration-free:
///
/// - Main cardioid, with `q = (x − ¼)² + y²`: inside iff
///   `q·(q + (x − ¼)) < y²/4`.
/// - Period-2 bulb: `(x + 1)² + y² < 1/16`.
///
/// Points in either region converge to an attracting fixed point or 2-cycle,
/// so their orbits never escape and the full paths can only ever return
/// `palette.interior` for them — the pre-classification is therefore
/// output-invariant, not merely heuristic. Boundary points (strict `<`
/// excludes them) fall through to the normal path. f64 inputs suffice: the
/// classification only mislabels pixels within rounding distance of a
/// boundary, and there the full path returns interior anyway.
pub fn in_interior(c_re: f64, c_im: f64) -> bool {
    // Main cardioid.
    let xq = c_re - 0.25;
    let q = xq * xq + c_im * c_im;
    if q * (q + xq) < 0.25 * c_im * c_im {
        return true;
    }
    // Period-2 bulb.
    let xp = c_re + 1.0;
    xp * xp + c_im * c_im < 0.0625
}

/// Toggle the analytic interior pre-classification. On by default; tests
/// flip it to compare pre-classified vs full-path renders.
pub fn set_analytic_interior(on: bool) {
    ANALYTIC_INTERIOR.store(on, Ordering::Relaxed);
}

/// Whether the analytic interior pre-classification is enabled.
pub fn analytic_interior_enabled() -> bool {
    ANALYTIC_INTERIOR.load(Ordering::Relaxed)
}

/// Toggle the group loop (AVX2 on x86_64, NEON on aarch64). On by default
/// (where the CPU has it); tests flip it to compare group vs scalar renders.
pub fn set_simd_groups(on: bool) {
    SIMD_GROUPS.store(on, Ordering::Relaxed);
}

/// Whether the group loop is enabled.
pub fn simd_groups_enabled() -> bool {
    SIMD_GROUPS.load(Ordering::Relaxed)
}

/// Distance-estimation shading mode: escaped pixels are coloured by the
/// estimated distance from `c` to the set boundary — the derivative orbit
/// `w' = 2·z·w + 1` carried alongside the delta, and `d = |z|·ln|z| / |w|`
/// at the escape step — instead of by the smooth escape count. Off by
/// default while the mode and its ramp are being tuned.
///
/// DE is incompatible with the group loops' BLA jumps: the derivative
/// recurrence is not affine in the block structure, so `w` cannot ride an
/// admitted block. Enabling DE therefore gates BLA out for the frame (the
/// SA seed stays — `B̂_skip` doubles as the seeded `w`, the linear-regime
/// derivative of the seeded delta). Retirement stays (interior colouring is
/// unchanged by DE).
static DISTANCE_ESTIMATE: AtomicBool = AtomicBool::new(false);

/// Toggle the distance-estimation shading mode.
pub fn set_distance_estimate(on: bool) {
    DISTANCE_ESTIMATE.store(on, Ordering::Relaxed);
}

/// Whether the distance-estimation shading mode is enabled.
pub fn distance_estimate_enabled() -> bool {
    DISTANCE_ESTIMATE.load(Ordering::Relaxed)
}

/// The distance estimate at an escape with `|z|² = m` and derivative `w`:
/// `d = 2·|z|·ln|z| / |w| = sqrt(m)·ln(m) / |w|` (the factor-2 and the
/// `ln|z| = ½·ln m` folded). The overall constant is absorbed by the ramp's
/// [`DE_PALETTE_STEP`](crate::palette), so only the shape matters here.
#[inline]
fn de_distance(m: f64, wre: f64, wim: f64) -> f64 {
    let wz = (wre * wre + wim * wim).sqrt();
    if wz > 0.0 && m > 0.0 {
        (m.sqrt() * m.ln()) / wz
    } else {
        f64::INFINITY
    }
}

/// Adaptive escape-range normalization: at depth the escaped smooth counts
/// can cluster into a narrow window and the absolute palette mapping then
/// collapses them to a handful of colors. A pre-pass estimates the frame's
/// escaped `[lo, hi]` window ([`escape_samples`], the pixel loop's own
/// rebasing walk); a window narrower than [`ADAPTIVE_RELEASE_SLOTS`] is
/// stretched across the ramp (`Palette::set_norm`), blended continuously so
/// wide-range frames stay bit-identical to the absolute mapping. The
/// stretch is a per-frame colour *mapping*: every pixel is verified against
/// the oracle whichever mapping is in effect, so a wrong window never
/// made a pixel wrong — it made whole frames recolour from pan to pan
/// (see [`walk_delta`]'s note on the sampler that once drifted).
static ADAPTIVE_NORM: AtomicBool = AtomicBool::new(true);

/// Toggle adaptive escape-range normalization.
pub fn set_adaptive_norm(on: bool) {
    ADAPTIVE_NORM.store(on, Ordering::Relaxed);
}

/// Whether adaptive escape-range normalization is enabled.
pub fn adaptive_norm_enabled() -> bool {
    ADAPTIVE_NORM.load(Ordering::Relaxed)
}

/// Adaptive stretch engage/release thresholds in absolute-palette LUT slots
/// (`window · PALETTE_STEP`): 64 slots is ~1.6% of the 4096-slot ramp
/// (genuinely collapsed), 256 slots is ~6.25% (already a visible gradient —
/// keep the absolute mapping). Measuring in palette slots rather than raw
/// smooth-count units makes the decision track what the viewer actually sees:
/// shallow frames with a 5-slot escape range already fill ~300 slots and stay
/// on the clean absolute mapping instead of being over-stretched 20× into
/// rainbow bands.
const ADAPTIVE_ENGAGE_SLOTS: f64 = 64.0;
const ADAPTIVE_RELEASE_SLOTS: f64 = 256.0;

/// Ramp trips the stretched window is spread across (one full traversal of
/// the palette at full stretch is plenty to fill collapsed deep frames
/// without packing multiple hue cycles into the frame).
const ADAPTIVE_TRIPS: f64 = 1.0;

/// Minimum sampled escape-count window width treated as real signal; below
/// this the stretch is skipped and the absolute mapping kept (preventing
/// numerical-noise amplification into fake rainbow contours).
const ADAPTIVE_MIN_SIGNAL: f64 = 1.0e-9;

/// One pixel's rebasing delta walk — the loop shared by the scalar shading
/// path ([`shade_perturbed`]) and by the frame's colour-window sampler
/// ([`perturbed_sn`]) — carrying its tracked absolute error radius, but
/// resolving nothing exactly: a decision the bound cannot make decisively is
/// reported as [`Walk::Marginal`] for the caller to re-derive (a pixel) or to
/// drop (a sample). Keeping one loop is the point: the sampler once carried
/// its own copy of the plain delta recurrence, stopped at the old trust
/// limit and never rebased, so on every frame whose reference escapes inside
/// the budget it saw only the samples that escaped before the reference did
/// and estimated the window from that biased handful — the colour mapping
/// then lurched frame to frame while panning.
#[derive(Clone, Copy)]
enum Walk {
    /// A decisive escape at step `iter` with `|z|² = m`: the tracked error
    /// `ez` of `z` cannot reach the bail radius. Whether it is also small
    /// enough to trust the *colour* is the caller's check.
    Escaped {
        iter: u32,
        m: f64,
        zabs: f64,
        ez: f64,
    },
    /// The budget ran out with every step provably inside the bail disk.
    Interior,
    /// A bail decision — or the error bound itself — was not decisive.
    Marginal,
}

/// Repeat distance (squared) under which the light walk's interior lock
/// treats an orbit as already on its cycle: 1e-12. A sample drifting by less
/// than that per period could not reach the bail radius within any budget.
const LOCK_FLOOR: f64 = 1e-24;

/// Run [`Walk`] for a pixel whose offset from the reference point is
/// `(dcx, dcy)`, starting from the delta `(dre, dzi)` with absolute error
/// radius `e` at step `skip` (the series seed; zeros and 0 for an unseeded
/// walk). The loop maintains `z_n = R_k + d` where `k` is the current
/// reference index; when `|z| < |d|` (glitch/cancellation danger) or `k`
/// reaches the last valid index of an escaping reference, it rebases:
/// `d := z`, `k := 0` — exact for the Mandelbrot recurrence.
///
/// `RIGOROUS` is the pixel loop's full contract: the tracked error radius is
/// carried and every bail decision checked against it. The colour-window
/// sampler runs this same loop with it off — no error tracking (a third of
/// the arithmetic per step, and no square root), and any crossing of the
/// bail radius reported as an escape, since a window estimate wants every
/// sample's approximate escape count, including the ones the pixel path
/// would re-derive. The rebasing, the part that must agree between the two,
/// is shared by construction.
#[allow(clippy::too_many_arguments)]
fn walk_delta<const RIGOROUS: bool>(
    reference: &ReferenceOrbitN,
    dcx: f64,
    dcy: f64,
    dre0: f64,
    dzi0: f64,
    e0: f64,
    skip: u32,
    max_iter: u32,
) -> Walk {
    const EPS: f64 = f64::EPSILON;
    let force_last = reference_force_last(reference);
    let rerr = reference.cycle_err;
    let dc1 = dcx.abs() + dcy.abs();
    // Error in representing the pixel's constant offset in f64: the exact
    // difference `(xoff − ref_x)·step` is rounded once here; the FxN
    // coordinate grid is ~2^-110 of a step so its own rounding is far below.
    let dc_err = 2.0 * EPS * dc1;

    let (mut dre, mut dzi, mut e) = (dre0, dzi0, e0);
    let mut k = skip as usize;
    // The light walk's early interior exit on a periodic reference: a
    // sample whose own orbit repeats — |z_n − z_{n−p}| geometrically
    // shrinking, below the orbit build's period tolerance, when sampled one
    // reference period apart — is converging onto a periodic orbit and so is
    // interior; it need not walk the rest of the budget. (The sampler's one
    // expensive case is otherwise an interior-heavy deep frame: 576
    // full-budget orbits per frame.) The repeat distance must either halve
    // (a contracting sequence is a periodic orbit, rigorously) or already
    // sit under [`LOCK_FLOOR`] — a deep frame's interior sample settles at
    // its own cycle's offset from the reference's, which cannot shrink
    // further. `lock_p` is the reference period (0 disables the lock),
    // `lock_tick` counts steps to the next period-phase sample, `lock_prev`
    // the sample's z one period ago and `lock_gap` the previous period's
    // repeat distance.
    let lock_p = if RIGOROUS { 0 } else { reference.period.map_or(0, |p| p as usize) };
    let mut lock_tick = lock_p;
    let mut lock_prev = (0.0f64, 0.0f64);
    let mut lock_gap = f64::MAX;

    for iter in skip..max_iter {
        let rr = reference.z_re(k);
        let ri = reference.z_im(k);
        let zr = rr + dre;
        let zi = ri + dzi;
        let m = zr * zr + zi * zi;
        if lock_p != 0 {
            lock_tick -= 1;
            if lock_tick == 0 {
                lock_tick = lock_p;
                let (dr, di) = (zr - lock_prev.0, zi - lock_prev.1);
                let gap = dr * dr + di * di;
                let converged = gap < 0.5 * lock_gap || lock_gap < LOCK_FLOOR;
                if iter as usize >= 2 * lock_p && gap < PERIOD_TOL2 && converged {
                    return Walk::Interior;
                }
                lock_gap = gap;
                lock_prev = (zr, zi);
            }
        }
        // Error of the computed z relative to the true orbit:
        // delta error + reference f64 rounding + sum rounding + truncation.
        let zabs = if RIGOROUS { m.sqrt() } else { 0.0 };
        let ez = if RIGOROUS { e + EPS * ((rr.abs() + ri.abs()) + 2.0 * zabs) + rerr } else { 0.0 };

        if m > BAIL_SQUARED {
            if !RIGOROUS {
                return Walk::Escaped { iter, m, zabs: 0.0, ez: 0.0 };
            }
            // A decisive escape: the error radius cannot reach the bail
            // radius, |z| − ez > 16, i.e. m > (16 + ez)² — the same test the
            // AVX2 group loop makes, so the two paths re-derive alike.
            let hi = 16.0 + ez;
            if m > hi * hi {
                return Walk::Escaped { iter, m, zabs, ez };
            }
            return Walk::Marginal;
        }
        if RIGOROUS {
            // Reject any step that could hide a true escape or where the
            // bound stopped being a usable finite number.
            let lo = 16.0 - ez;
            if ez.is_nan() || ez >= 16.0 || m.is_nan() || m > lo * lo {
                return Walk::Marginal;
            }
        } else if m.is_nan() {
            return Walk::Marginal;
        }

        // Rebasing before the step: reset the reference phase whenever the
        // delta is no longer small compared to z, or the reference is about
        // to leave the bailout disk (Writing z = R_k + d in f64 is safe
        // here because |d| ≥ |R| / 2 under the glitch test).
        let d2 = dre * dre + dzi * dzi;
        let rebase = m < d2 || k >= force_last;
        if rebase {
            dre = zr;
            dzi = zi;
            k = 0;
            if RIGOROUS {
                e = ez;
            }
        }

        // On a non-rebase step `k` is unchanged, so the state already loaded
        // at the top of the loop is the current reference point; on a rebase
        // `k` is reset to 0, where the reference orbit starts at exactly 0
        // (R_0 = 0, positive zero), matching a fresh `z_re(0)/z_im(0)` read.
        let (rr_u, ri_u) = if rebase { (0.0, 0.0) } else { (rr, ri) };
        let ndre = 2.0 * rr_u * dre - 2.0 * ri_u * dzi + dre * dre - dzi * dzi + dcx;
        let ndzi = 2.0 * rr_u * dzi + 2.0 * ri_u * dre + 2.0 * dre * dzi + dcy;
        if RIGOROUS {
            // Complex derivative of the delta map at the current state is
            // 2·z; |f(d+e) − f(d)| ≤ 2|z|e + e². Rounding injections are
            // conservative sums of the operand magnitudes; the reference-
            // representation error contributes at most 2·rerr·|d| per step
            // (and is zero on a rebase, where R_0 = 0 is exact).
            let r1u = rr_u.abs() + ri_u.abs();
            let d1 = dre.abs() + dzi.abs();
            let nd1 = ndre.abs() + ndzi.abs();
            let scale = 2.0 * r1u * d1 + d1 * d1 + dc1 + nd1;
            e = e * (2.0 * (zabs + ez) + e)
                + 16.0 * EPS * scale
                + 2.0 * EPS * r1u * d1
                + dc_err
                + if rebase { 0.0 } else { 2.0 * rerr * d1 };
        }
        dre = ndre;
        dzi = ndzi;
        k += 1;
    }

    Walk::Interior
}

/// One pixel's smooth escape count under the perturbed path, or `NaN` when
/// the walk did not escape decisively (interior, or a marginal decision the
/// exact path would have to resolve — dropped rather than guessed). The
/// colour-window pre-pass samples this on its fixed grid; it is the pixel
/// loop's own [`walk_delta`] (rebasing across the whole budget, reference
/// escapes included), so the window it measures covers the same escape
/// counts the frame's pixels actually get.
fn perturbed_sn(reference: &ReferenceOrbitN, dcx: f64, dcy: f64, max_iter: u32) -> f64 {
    match walk_delta::<false>(reference, dcx, dcy, 0.0, 0.0, 0.0, 0, max_iter) {
        Walk::Escaped { iter, m, .. } => smooth_count(iter, m),
        _ => f64::NAN,
    }
}

/// The escape-count window the pre-pass samples define, or `None` when
/// they cannot support a stretch: too few decisive samples (a mostly-
/// interior frame's handful of escapers has noisy extremes), or a window at
/// or under the numerical-signal floor. The window is trimmed to the 1% /
/// 99% percentiles — the bulk of the distribution rather than its extremes,
/// so a few outlier samples cannot move it, and (the ramp being exactly
/// periodic) the trimmed tails simply wrap around the far end of the ramp.
/// Sorts `samples` in place.
fn escape_window(samples: &mut [f64]) -> Option<(f64, f64)> {
    /// Decisive escaped samples a frame needs before its window is trusted.
    const MIN_SAMPLES: usize = 32;
    // Samples are finite escape counts; total_cmp is a total order, so the
    // unstable sort yields the same sorted multiset and percentiles without
    // the stable sort's temporary allocation.
    debug_assert!(samples.iter().all(|v| v.is_finite()));
    samples.sort_unstable_by(f64::total_cmp);
    let n = samples.len();
    if n < MIN_SAMPLES {
        return None;
    }
    let lo = samples[(n as f64 * 0.01) as usize];
    let hi = samples[((n as f64 * 0.99) as usize).min(n - 1)];
    let w = hi - lo;
    (w.is_finite() && w >= ADAPTIVE_MIN_SIGNAL).then_some((lo, w))
}

/// The colour-window pre-pass's sample grid: `SAMPLE_NX × SAMPLE_NY` points
/// over a fixed central span of [`SAMPLE_SPAN_PX`] in view-scale units —
/// independent of the render buffer's size and of the motion divisor (so
/// reduced motion frames sample the exact same complex points as the
/// settled frame), and of the window's pixel dimensions (resize-stable).
const SAMPLE_NX: usize = 32;
const SAMPLE_NY: usize = 18;
const SAMPLE_SPAN_PX: f64 = 1024.0;

/// The frame's decisive escape samples: each grid point's smooth escape
/// count under the pixel loop's own rebasing walk ([`perturbed_sn`]), the
/// non-escaping and marginal ones left out. The count of those is the
/// frame's unresolved-mass hint (retirement), the rest feed [`escape_window`].
fn escape_samples(
    reference: &ReferenceOrbitN,
    scale: f64,
    max_iter: u32,
    pool: Option<&rayon::ThreadPool>,
) -> Vec<f64> {
    let (extent_x, extent_y) = (SAMPLE_SPAN_PX * scale, SAMPLE_SPAN_PX * scale);
    let compute = || {
        (0..SAMPLE_NX * SAMPLE_NY)
            .into_par_iter()
            .map(|idx| {
                let j = idx / SAMPLE_NX;
                let i = idx % SAMPLE_NX;
                let fy = 0.5 - (j as f64 + 0.5) / SAMPLE_NY as f64;
                let fx = (i as f64 + 0.5) / SAMPLE_NX as f64 - 0.5;
                perturbed_sn(reference, fx * extent_x, fy * extent_y, max_iter)
            })
            .filter_map(|sn| sn.is_finite().then_some(sn))
            .collect::<Vec<f64>>()
    };
    match pool {
        Some(p) => p.install(compute),
        None => compute(),
    }
}

/// BLA — mandalart's bivariate linear approximation ([`BlaTable`] in
/// [`crate::orbit`]): the group loops jump whole linear runs of the delta
/// recurrence through the frame's binary block table, on top of the seed
/// (which skips once from step 0; BLA skips throughout). The adoption
/// sweep (`bla_sweep`): 3.2× and 2.2× on the 1e-24 and 1e-18 spirals at
/// 720p, full-res exact against BLA-off. The frame gates twice: on
/// δmax < [`BLA_DMAX_MAX`] (above it the merge rule's δmax term strangles
/// the tree to short blocks, and the radius test's per-decision scan
/// costs more than the jumps save — the 1e-12 class and after-20 measured
/// 0.76–0.90× there), and on the table's own
/// [`admits_jumps`](crate::orbit::BlaTable::admits_jumps) verdict (a
/// fully strangled tree says it admits no jumps and never reaches the
/// loops). The flag lets tests and the timing sweep compare BLA-on vs
/// -off renders (and takes [`FLAG_LOCK`]).
static BLA: AtomicBool = AtomicBool::new(false);

/// The BLA level-0 radius constant ε: a level-0 block's radius is ε·|A| —
/// the discarded δ² term's scale against ε|A|. mandalart's 2⁻²⁴ is the
/// honest constant; the adoption sweep measured the looser 1e-2 as the
/// shipping radius — it un-strangles the mid δmax classes (the 1e-18
/// spiral: 4.8% of iterations admitted at 2⁻²⁴, 88.8% at 1e-2, a 2.2×
/// win), and at 1e-2 the guard shift bounds the drift and the full-res
/// renders stay exact. 2⁻²⁴ is one [`set_bla_eps`] override away (the
/// probe's honest column).
///
/// The drift's class note: the per-block linearization error accumulates
/// over the jump chain, so the shipping 1e-2's exactness is a function of
/// the frame's plain_end. The wild-center class sits at plain_end 154
/// (drift ~5%, under a LUT slot — the spirals are 100% exact at every
/// depth); the non-wild class at 2673–3274 (drift order unity — up to 77%
/// of 720p pixels differ from plain-perturbation truth, `wobble_probe`'s
/// d42/d52 frames; `bla_wobble`'s FWX prices the fix ladder there). The
/// gate steps the effective ε down to 2⁻²⁴ past [`BLA_PLAIN_EPS_MAX`]
/// (see [`bla_eps_for`]); the spirals need the 1e-2 where they sit — a
/// constant 2⁻²⁴ taxes their win 0.80× (`bla_wobble`'s FWZ).
const BLA_EPS: f64 = 1e-2;

/// The plain_end past which the drift gate steps ε down to 2⁻²⁴ (see
/// [`BLA_EPS`]'s class note and [`bla_eps_for`]). It sits in the empty
/// band between the two measured classes: the wild-center frames at
/// plain_end 154 (ε 1e-2, drift ~5%) and the non-wild ones at
/// 2673–3274 (ε 1e-2, drift order unity). The [`SA_ADAPTIVE_DEPTH`]
/// precedent — same reasoning, same shape: a threshold in the band
/// between the two measured classes, not a fit to either.
const BLA_PLAIN_EPS_MAX: u32 = 512;

/// The δmax ceiling for the table build (see [`BLA`]): δmax is the
/// frame's pixel-offset bound, the merge rule's strangling term — at or
/// above it the tree's admitted blocks are too short to pay for the
/// radius test's per-decision scan, and the table doesn't get built.
/// Measured between the 1e-18 spiral (δmax 7.3e-16, 2.2× win) and the
/// 1e-12 spiral (7.3e-10, 0.90× at the best ε).
const BLA_DMAX_MAX: f64 = 1e-12;

/// Re-sweep hook (see [`BLA_EPS`]): override ε. `u64::MAX` — the bits of
/// an f64 that is never stored — restores the default.
static BLA_EPS_OVERRIDE: AtomicU64 = AtomicU64::new(u64::MAX);

/// Toggle BLA. Set under [`FLAG_LOCK`] like the other render-flag setters.
pub fn set_bla(on: bool) {
    BLA.store(on, Ordering::Relaxed);
}

/// Whether BLA is enabled.
pub fn bla_enabled() -> bool {
    BLA.load(Ordering::Relaxed)
}

/// Re-sweep hook: override [`BLA_EPS`]; `None` = the default. The ε
/// story rides this: the shipping 1e-2 is the sweep's measured winner
/// (it un-strangles the mid δmax classes), and 2⁻²⁴ — mandalart's honest
/// constant — is one override away for the probe's honest column and any
/// re-cut. Set under [`FLAG_LOCK`] like the other render-flag setters.
pub fn set_bla_eps(eps: Option<f64>) {
    BLA_EPS_OVERRIDE.store(eps.map_or(u64::MAX, f64::to_bits), Ordering::Relaxed);
}

/// The ε in effect: the override's value or the default const.
fn bla_eps() -> f64 {
    let bits = BLA_EPS_OVERRIDE.load(Ordering::Relaxed);
    if bits == u64::MAX {
        BLA_EPS
    } else {
        f64::from_bits(bits)
    }
}

/// The frame's effective ε at this plain_end: the ε in effect (override or
/// const) at or below [`BLA_PLAIN_EPS_MAX`], stepped to at most 2⁻²⁴ above
/// it (the drift gate — see [`BLA_EPS`]'s class note). The step only ever
/// tightens, so [`set_bla_eps`] keeps working for the probes' columns: a
/// probe-forced ε tighter than the step survives it, a looser one can't
/// loosen it back.
fn bla_eps_for(plain_end: u32) -> f64 {
    if plain_end <= BLA_PLAIN_EPS_MAX {
        bla_eps()
    } else {
        bla_eps().min(2f64.powi(-24))
    }
}

/// Render `width * height` pixels (row-major, `0x00RRGGBB`) into `out`.
///
/// Uses perturbation theory unless the step falls below [`F64_DELTA_FLOOR`]
/// (see [`render_impl`]). Single-threaded; the app's worker renders through
/// [`render_extents_in`].
pub fn render(view: &View, width: u32, height: u32, out: &mut [u32]) -> RenderMeta {
    let mut orbit = ReferenceOrbitN::new();
    render_impl(view, view.scale, width, height, out, false, None, &mut orbit, &[], None, None).0
}

/// Render without perturbation — the classic per-pixel fixed-point loop,
/// on [`FxN`]. Kept for comparison and for the equivalence tests.
pub fn render_direct(view: &View, width: u32, height: u32, out: &mut [u32]) -> RenderMeta {
    let mut orbit = ReferenceOrbitN::new();
    render_impl(view, view.scale, width, height, out, true, None, &mut orbit, &[], None, None).0
}

/// Render a frame covering the view's *full* extent at a coarser step
/// (`step` = complex-plane distance between adjacent pixels; depth-derived
/// settings stay true to `view.scale`, so a reduced-res frame differs from
/// the full-res one only by sampling, never by framing).
pub fn render_extents(view: &View, step: f64, width: u32, height: u32, out: &mut [u32]) -> RenderMeta {
    let mut orbit = ReferenceOrbitN::new();
    render_impl(view, step, width, height, out, false, None, &mut orbit, &[], None, None).0
}

/// [`render_extents`] on a caller-chosen rayon pool. The app's worker uses
/// this with a pool it sizes to the frame budget, so a moving frame never
/// floods the whole machine with worker threads. The rows are independent,
/// so the pool changes no pixel — only the wall time.
///
/// `orbit` is the caller's [`ReferenceOrbitN`], rebuilt per frame: the
/// worker owns one across jobs so the orbit's storage buffers keep their
/// capacity (step 2's buffer reuse).
pub fn render_extents_in(
    pool: &rayon::ThreadPool,
    orbit: &mut ReferenceOrbitN,
    view: &View,
    step: f64,
    width: u32,
    height: u32,
    out: &mut [u32],
) -> RenderMeta {
    render_impl(view, step, width, height, out, false, Some(pool), orbit, &[], None, None).0
}

/// Colour-mapping metadata carried with a rendered frame: the adaptive
/// escape-range normalisation in effect (bitwise, so equality is exact) and
/// the series-approximation skip. The drag blit only reuses previous pixels
/// when the new frame's metadata equals the old frame's and the seed is off
/// (a seeded frame's colours are centre-dependent at the last slot level).
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct RenderMeta {
    pub norm_lo_bits: u64,
    pub norm_inv_bits: u64,
    pub seed_skip: u32,
    pub palette_gen: u64,
    /// Color-cycle phase (f64 bits) the frame's palette was built at.
    pub cycle_phase_bits: u64,
}

/// A sub-rectangle of a frame grid: columns `[cols.0, cols.1)` and rows
/// `[rows.0, rows.1)`, offsets into the full `width × height` frame (row
/// major, row 0 at the top). Empty (any range with `lo == hi`) renders
/// nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    pub cols: (usize, usize),
    pub rows: (usize, usize),
}

impl Region {
    fn empty() -> Region {
        Region { cols: (0, 0), rows: (0, 0) }
    }
}

/// The two edge strips a `(dx, dy)`-pixel pan of a `width × height` frame
/// exposes, under the mapping `new(x, y) = old(x + dx, y − dy)`:
///
/// - the **horizontal strip** — the fully exposed rows at full width (`None`
///   when the pan exposes no rows, `dy == 0`);
/// - the **vertical strip** — the fully exposed columns, but only across the
///   rows the pan *does* translate (`None` when `dx == 0`).
///
/// The strips are row-disjoint: together with the translated body they tile
/// the frame exactly. Callers keep `|dx| ≤ width` and `|dy| ≤ height` — a
/// pan of a whole frame or more is a full render, not a blit.
pub fn pan_strips(dx: i64, dy: i64, width: u32, height: u32) -> (Option<Region>, Option<Region>) {
    let (w, h) = (width as usize, height as usize);
    // The translated body: dst rows [max(0, dy), min(h, h + dy)), dst cols
    // [max(0, −dx), min(w, w − dx)).
    let row_lo = dy.max(0) as usize;
    let row_hi = (h as i64).min(h as i64 + dy) as usize;
    // Exposed rows: [0, dy) when the image moves down, [h + dy, h) up.
    let horizontal = if dy > 0 {
        Some(Region { cols: (0, w), rows: (0, dy as usize) })
    } else if dy < 0 {
        Some(Region { cols: (0, w), rows: ((h as i64 + dy) as usize, h) })
    } else {
        None
    };
    // Exposed columns: [w − dx, w) when the image moves left, [0, −dx)
    // right — across the translated rows only.
    let vertical = if dx > 0 {
        Some(Region { cols: ((w as i64 - dx) as usize, w), rows: (row_lo, row_hi) })
    } else if dx < 0 {
        Some(Region { cols: (0, (-dx) as usize), rows: (row_lo, row_hi) })
    } else {
        None
    };
    (horizontal, vertical)
}

/// Translate a same-size framebuffer by `(dx, dy)` pixels — the pan mapping
/// `dst[x, y] = src[x + dx, y − dy]`, row by row (a memcpy per row). The
/// exposed edge strips ([`pan_strips`]) are left untouched for the render
/// pass to fill.
pub fn pan_shift(src: &[u32], dst: &mut [u32], width: u32, height: u32, dx: i64, dy: i64) {
    debug_assert_eq!(src.len(), dst.len());
    let (w, h) = (width as usize, height as usize);
    if dx == 0 && dy == 0 {
        dst.copy_from_slice(src);
        return;
    }
    let col_lo = (0i64).max(-dx) as usize;
    let col_hi = (w as i64).min(w as i64 - dx) as usize;
    let row_lo = (0i64).max(dy) as usize;
    let row_hi = (h as i64).min(h as i64 + dy) as usize;
    for y in row_lo..row_hi {
        let s = (y as i64 - dy) * w as i64;
        let d = y * w;
        dst[d + col_lo..d + col_hi].copy_from_slice(
            &src[(s + col_lo as i64 + dx) as usize..(s + col_hi as i64 + dx) as usize],
        );
    }
}

/// Row-copy threshold below which `pan_shift_in` stays serial: below this
/// the Rayon split/join costs more than copying the body.
const PAN_SHIFT_PAR_MIN_PIXELS: usize = 64 * 1024;

/// [`pan_shift`] on the render pool. The body rows are disjoint copies, so
/// spreading them changes no pixel; small pans stay serial to avoid a
/// barrier for a few rows.
#[allow(clippy::too_many_arguments)]
fn pan_shift_in(
    src: &[u32],
    dst: &mut [u32],
    width: u32,
    height: u32,
    dx: i64,
    dy: i64,
    pool: Option<&rayon::ThreadPool>,
) {
    debug_assert_eq!(src.len(), dst.len());
    let (w, h) = (width as usize, height as usize);
    if dx == 0 && dy == 0 {
        dst.copy_from_slice(src);
        return;
    }
    let col_lo = (0i64).max(-dx) as usize;
    let col_hi = (w as i64).min(w as i64 - dx) as usize;
    let row_lo = (0i64).max(dy) as usize;
    let row_hi = (h as i64).min(h as i64 + dy) as usize;
    let body_pixels = (row_hi.saturating_sub(row_lo)).saturating_mul(col_hi.saturating_sub(col_lo));
    if body_pixels < PAN_SHIFT_PAR_MIN_PIXELS || row_hi.saturating_sub(row_lo) < 2 {
        pan_shift(src, dst, width, height, dx, dy);
        return;
    }
    let rows = &mut dst[row_lo * w..row_hi * w];
    let mut copy_rows = || {
        rows.par_chunks_mut(w).enumerate().for_each(|(ri, line)| {
            let y = row_lo + ri;
            let s = (y as i64 - dy) * w as i64;
            line[col_lo..col_hi].copy_from_slice(
                &src[(s + col_lo as i64 + dx) as usize..(s + col_hi as i64 + dx) as usize],
            );
        });
    };
    match pool {
        Some(p) => p.install(copy_rows),
        None => copy_rows(),
    }
}

/// Render a frame that is a pure integer-pixel pan of `prev` — same `step`
/// (hence the same depth, and so the same palette), same size, the view
/// centre shifted by an exact pixel multiple: translate `prev`'s pixels into
/// `out` row by row and render only the newly exposed edge strip(s) through
/// the normal path — one palette build and one reference-orbit build shared
/// by both strips. `prev` must hold `width * height` pixels; `dx`/`dy`
/// follow [`pan_strips`]' mapping (`|dx| ≤ width`, `|dy| ≤ height`).
#[allow(clippy::too_many_arguments)]
pub fn render_blit_in(
    pool: &rayon::ThreadPool,
    orbit: &mut ReferenceOrbitN,
    view: &View,
    step: f64,
    width: u32,
    height: u32,
    prev: &[u32],
    prev_meta: RenderMeta,
    dx: i64,
    dy: i64,
    out: &mut [u32],
) -> RenderMeta {
    render_impl(
        view,
        step,
        width,
        height,
        out,
        false,
        Some(pool),
        orbit,
        &[],
        Some((prev, dx, dy, prev_meta)),
        None,
    ).0
}

/// Exact inputs that define the reference orbit build. Comparing the fixed-
/// point centres and grid makes the cache safe for pan/zoom: only an
/// identical centre/max_iter/frac reuses the stored orbit.
#[derive(Clone, Copy, PartialEq)]
struct OrbitKey {
    center_re: FxN,
    center_im: FxN,
    max_iter: u32,
    frac: u32,
}

/// Inputs of the adaptive escape-window pre-pass: the orbit above plus the
/// view scale (the sample grid's complex span). Resolution, motion divisor
/// and palette phase do not change the sampled points, so cycling frames and
/// resizes reuse this pass.
#[derive(Clone, Copy, PartialEq)]
struct WindowKey {
    orbit: OrbitKey,
    scale_bits: u64,
}

/// Inputs of the series-approximation seed decision and its rigorous error
/// setup. Includes the re-sweep knobs because they are process-global test
/// hooks that can change between renders of the same orbit.
#[derive(Clone, Copy, PartialEq)]
struct SeedKey {
    orbit: OrbitKey,
    direct: bool,
    width: u32,
    height: u32,
    step_bits: u64,
    sa_skip: bool,
    sa_override: u32,
    sa_bmax_override: u64,
    sa_margin_override: u64,
    sa_lin_tol2_override: u64,
}

/// Result of [`setup_seed`] cached beside the orbit.
#[derive(Clone, Copy)]
struct SeedSetup {
    skip: u32,
    seed_re: f64,
    seed_im: f64,
    seed_bmag: f64,
    seed_berr: f64,
    seed_c2: f64,
    seed_rrepr: f64,
}

/// Per-orbit setup cache owned by [`ReferenceOrbitN`]. Every cached value is
/// a deterministic function of its key, so a hit is bit-identical to the
/// recomputation it replaces.
#[derive(Default)]
pub(crate) struct RenderCache {
    /// The orbit build key this orbit currently holds; `None` after a fresh
    /// `build_into` until the next render settles it.
    orbit_key: Option<OrbitKey>,
    /// Adaptive-window pre-pass results for `prepass_key`.
    prepass_key: Option<WindowKey>,
    prepass_nan: usize,
    /// Outer `None`: window not computed (adaptive norm was off); inner
    /// `None`: computed and no stretch window found.
    prepass_window: Option<Option<(f64, f64)>>,
    /// Seed decision and error constants for `seed_key`.
    seed_key: Option<SeedKey>,
    seed: Option<SeedSetup>,
}

/// Per-frame phase timings collected only by the `--bench` harness or
/// `MB_BENCH=1`. Public renders and the app pass no diagnostics and leave
/// every field at zero without calling the clock.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct RenderTimings {
    pub total_ms: f64,
    pub palette_ms: f64,
    pub orbit_ms: f64,
    pub prepass_ms: f64,
    pub sa_probe_ms: f64,
    pub seed_setup_ms: f64,
    pub group_consts_ms: f64,
    pub pan_shift_ms: f64,
    pub rows_ms: f64,
    pub prepass_samples: usize,
    pub prepass_nan: usize,
    pub orbit_rebuilt: bool,
    pub prepass_ran: bool,
    pub prepass_computed: bool,
    pub prepass_reused: bool,
    pub seed_rebuilt: bool,
    pub seed_reused: bool,
    pub blit_applied: bool,
}

/// Bench-only atomic counters shared by the row workers. Public renders pass
/// `None` through [`FrameCtx`], so no counter is touched on the default path.
#[derive(Default)]
pub(crate) struct DiagCounters {
    pub(crate) marginal: AtomicU64,
    pub(crate) unseeded_retry: AtomicU64,
    pub(crate) unseeded_resolved: AtomicU64,
    pub(crate) rederived: AtomicU64,
    pub(crate) lane_iters: AtomicU64,
    pub(crate) group_trips: AtomicU64,
    pub(crate) survivors: AtomicU64,
}

/// Plain snapshot of [`DiagCounters`].
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct DiagCounts {
    pub marginal: u64,
    pub unseeded_retry: u64,
    pub unseeded_resolved: u64,
    pub rederived: u64,
    pub lane_iters: u64,
    pub group_trips: u64,
    pub survivors: u64,
}

impl DiagCounters {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn snapshot(&self) -> DiagCounts {
        DiagCounts {
            marginal: self.marginal.load(Ordering::Relaxed),
            unseeded_retry: self.unseeded_retry.load(Ordering::Relaxed),
            unseeded_resolved: self.unseeded_resolved.load(Ordering::Relaxed),
            rederived: self.rederived.load(Ordering::Relaxed),
            lane_iters: self.lane_iters.load(Ordering::Relaxed),
            group_trips: self.group_trips.load(Ordering::Relaxed),
            survivors: self.survivors.load(Ordering::Relaxed),
        }
    }
}

/// Bench-only entry for a full/reduced frame: same code as [`render_extents`]
/// with an optional worker pool and phase/counter diagnostics.
#[allow(clippy::too_many_arguments)]
pub(crate) fn render_extents_diag(
    pool: Option<&rayon::ThreadPool>,
    orbit: &mut ReferenceOrbitN,
    view: &View,
    step: f64,
    width: u32,
    height: u32,
    out: &mut [u32],
    diag: &DiagCounters,
) -> (RenderMeta, RenderTimings) {
    render_impl(view, step, width, height, out, false, pool, orbit, &[], None, Some(diag))
}

/// Bench-only entry for a drag-blit frame with phase/counter diagnostics.
#[allow(clippy::too_many_arguments)]
pub(crate) fn render_blit_diag(
    pool: Option<&rayon::ThreadPool>,
    orbit: &mut ReferenceOrbitN,
    view: &View,
    step: f64,
    width: u32,
    height: u32,
    prev: &[u32],
    prev_meta: RenderMeta,
    dx: i64,
    dy: i64,
    out: &mut [u32],
    diag: &DiagCounters,
) -> (RenderMeta, RenderTimings) {
    render_impl(
        view,
        step,
        width,
        height,
        out,
        false,
        pool,
        orbit,
        &[],
        Some((prev, dx, dy, prev_meta)),
        Some(diag),
    )
}

/// Minimum column span worth column-tiling, and minimum width of a column
/// tile. Both are multiples of the 8-pixel SIMD group width so a tile never
/// splits a group (a tile boundary is anchored on the region's own `c0`).
const MIN_TILED_COLS: usize = 128;
const MIN_TILE_COLS: usize = 64;

/// Pick the column-tile width for a region, or zero to render it untiled.
/// Short regions (fewer rows than the pool can use) are split across their
/// columns; wide rows with few rows on screen are the drag-strip case. Tile
/// widths, and thus every tile start relative to the region's `c0`, are
/// multiples of 8 columns, preserving group lanes and the scalar tail.
fn column_tile_width(cols: usize, region_rows: usize, threads: usize) -> usize {
    if cols < MIN_TILED_COLS || region_rows == 0 || region_rows.saturating_mul(2) > threads {
        return 0;
    }
    let desired = threads.div_ceil(region_rows);
    if desired <= 1 {
        return 0;
    }
    let max_chunks = (cols / MIN_TILE_COLS).max(1);
    let chunks = desired.min(max_chunks);
    if chunks <= 1 {
        return 0;
    }
    let groups = cols / 8;
    if groups < 2 {
        return 0;
    }
    let mut tile = groups.div_ceil(chunks) * 8;
    if tile >= cols {
        return 0;
    }
    loop {
        if tile < MIN_TILE_COLS {
            return 0;
        }
        let rem = cols % tile;
        // `rem == 0` is an exact tiling; `rem >= 8` leaves the final tile
        // with at least one full 8-pixel group (plus any scalar tail).
        if rem == 0 || rem >= 8 {
            return tile;
        }
        tile -= 8;
    }
}

#[allow(clippy::too_many_arguments)]
fn render_impl(
    view: &View,
    step: f64,
    width: u32,
    height: u32,
    out: &mut [u32],
    direct: bool,
    pool: Option<&rayon::ThreadPool>,
    // The caller's reference orbit: rebuilt (into reused storage) per frame,
    // owned by the caller so consecutive frames keep the buffers' capacity.
    // Unused on the direct path.
    orbit: &mut ReferenceOrbitN,
    // The sub-rectangles of the frame to render (drag-blit edge strips);
    // empty means the whole frame. Offsets are relative to the full
    // `width × height` grid, so a region's pixels are shaded exactly as a
    // full render would.
    regions: &[Region],
    blit: Option<(&[u32], i64, i64, RenderMeta)>,
    diag: Option<&DiagCounters>,
) -> (RenderMeta, RenderTimings) {
    let bench = bench_enabled();
    let collect = bench || diag.is_some();
    let t_all = std::time::Instant::now();
    let mut timings = RenderTimings::default();
    let half_w = width as f64 * 0.5;
    let half_h = height as f64 * 0.5;
    let max_iter = view.max_iter();
    let depth = view.depth();
    let t_pal = std::time::Instant::now();
    let mut palette = Palette::build(depth);
    let pal_ms = t_pal.elapsed().as_secs_f64() * 1e3;
    if collect {
        timings.palette_ms = pal_ms;
    }

    // Fixed-point grid for this frame's coordinates, and whether the f64
    // perturbation delta loop can still place pixels accurately: below
    // [`F64_DELTA_FLOOR`] pixel offsets stop being normal f64s, so those
    // frames render per-pixel in full fixed-point precision instead.
    let frac = frac_for_scale(step);
    let direct = direct || step < F64_DELTA_FLOOR;

    // The centre's fixed-point value, converted once per frame: the direct
    // path then builds every pixel's `c` on the stack from it — no per-pixel
    // allocation, unlike v1's `Fx::from_f64` per coordinate.
    let cre = view.center_re;
    let cim = view.center_im;
    // Effective coordinate grid: the centre's fixed-point grid may already be
    // finer than the step-derived one, and `build_into` shifts the centre up
    // onto the finer grid and adds it, so the orbit it builds is the same
    // whatever coarser `frac` the frame requests. Keying/building with this
    // effective frac lets the same view reuse its orbit and pre-pass cache
    // across reduced/full divisor flips (the seed key still includes the
    // frame geometry, so it recomputes at the settle).
    let coord_frac = cre.frac.max(cim.frac).max(frac);

    // Group loop (steps 5/8 — AVX2 on x86_64, NEON on aarch64): any
    // perturbed frame with room for a full group, periodic references
    // included — v1 disabled the group path there, the compaction loop
    // carries its own vectorized period detection instead (see
    // `crate::simd`). There used to be a per-frame group-vs-scalar gate
    // here (it survives in the run log): it demoted short-orbit frames to
    // the scalar path, on the strength of E-cores running the group loop's
    // then branch-heavy compaction poorly. The in-register compaction
    // removed that parallel-regime effect — re-measured across the frame
    // set at 8 and 24 threads, the group loop wins (or ties) every frame
    // class at every resolution — so the gate only ever demoted wins.
    // Computed before the orbit build: BLA's table gate consults it. DE mode
    // routes the frame through the scalar path for now (the group loops don't
    // carry the derivative yet), which also gates BLA out — the derivative
    // recurrence can't ride an affine block.
    let de_on = DISTANCE_ESTIMATE.load(Ordering::Relaxed);
    let groups = !direct
        && width >= 8
        && SIMD_GROUPS.load(Ordering::Relaxed)
        && !de_on
        && crate::simd::groups_available();

    let orbit_key = OrbitKey { center_re: cre, center_im: cim, max_iter, frac: coord_frac };
    let t_ref = std::time::Instant::now();
    let orbit_rebuilt = orbit.render_cache.orbit_key != Some(orbit_key);
    if orbit_rebuilt {
        orbit.build_into(&view.center_re, &view.center_im, max_iter, coord_frac);
        orbit.render_cache = RenderCache::default();
        orbit.render_cache.orbit_key = Some(orbit_key);
    } else {
        #[cfg(test)]
        SETUP_CACHE_HITS[0].fetch_add(1, Ordering::Relaxed);
    }
    // BLA jump tables are retired from the render path (see REWRITE.md):
    // the verified exact/rebased loop + series seed carries performance
    // without a per-iteration admission scan or jump-drift fallbacks.
    orbit.bla.clear();
    let ref_ms = if orbit_rebuilt {
        t_ref.elapsed().as_secs_f64() * 1e3
    } else {
        0.0
    };
    if collect {
        timings.orbit_ms = ref_ms;
        timings.orbit_rebuilt = orbit_rebuilt;
    }

    // Adaptive escape-range normalization + interior-mass hint: a
    // resolution-independent fixed normalised sample grid (continuous
    // complex coordinates from the frame extent, so reduced motion frames
    // and the settled frame sample the same points) estimates the escaped
    // smooth-count window and the unresolved-pixel fraction. Narrow windows
    // above the numerical-signal floor are stretched across the ramp with a
    // continuous blend; wide ones keep the absolute mapping. The result is
    // a pure function of the orbit and view scale, so it is cached beside
    // the orbit (static-view frames reuse it bit-for-bit).
    let adaptive_on = ADAPTIVE_NORM.load(Ordering::Relaxed);
    let mut norm_lo = 0.0f64;
    let mut norm_inv = crate::palette::PALETTE_STEP;
    let need_hint = !direct
        && groups
        && orbit.period.is_none()
        && orbit.wild_from > max_iter;
    let mut prepass_ran = false;
    let mut prepass_computed = false;
    let mut prepass_reused = false;
    let mut nan_samples = 0usize;
    if adaptive_on || need_hint {
        prepass_ran = true;
        let window_key = WindowKey { orbit: orbit_key, scale_bits: view.scale.to_bits() };
        let hit = orbit.render_cache.prepass_key == Some(window_key);
        let reuse = hit && !(adaptive_on && orbit.render_cache.prepass_window.is_none());
        if !reuse {
            prepass_computed = true;
            let t_pre = if collect { Some(std::time::Instant::now()) } else { None };
            let mut samples = escape_samples(&*orbit, view.scale, max_iter, pool);
            let nan = SAMPLE_NX * SAMPLE_NY - samples.len();
            let window = if adaptive_on { escape_window(&mut samples) } else { None };
            orbit.render_cache.prepass_key = Some(window_key);
            orbit.render_cache.prepass_nan = nan;
            orbit.render_cache.prepass_window = if adaptive_on { Some(window) } else { None };
            if let Some(t0) = t_pre {
                timings.prepass_ms = t0.elapsed().as_secs_f64() * 1e3;
            }
        } else {
            prepass_reused = true;
            #[cfg(test)]
            SETUP_CACHE_HITS[1].fetch_add(1, Ordering::Relaxed);
        }
        nan_samples = orbit.render_cache.prepass_nan;
        if adaptive_on {
            let window = orbit.render_cache.prepass_window.flatten();
            let (lo, inv) = match window {
                Some((lo, w)) => {
                    let slots = w * crate::palette::PALETTE_STEP;
                    let t = ((ADAPTIVE_RELEASE_SLOTS - slots)
                        / (ADAPTIVE_RELEASE_SLOTS - ADAPTIVE_ENGAGE_SLOTS))
                        .clamp(0.0, 1.0);
                    let inv_stretch = ADAPTIVE_TRIPS * crate::palette::PALETTE_LUT as f64 / w;
                    let inv = crate::palette::PALETTE_STEP
                        + (inv_stretch - crate::palette::PALETTE_STEP) * t;
                    (lo * t, inv)
                }
                None => (0.0, crate::palette::PALETTE_STEP),
            };
            palette.set_norm(lo, inv);
            norm_lo = lo;
            norm_inv = inv;
        }
    }

    if collect {
        timings.prepass_ran = prepass_ran;
        timings.prepass_computed = prepass_computed;
        timings.prepass_reused = prepass_reused;
        timings.prepass_nan = nan_samples;
        timings.prepass_samples = if prepass_ran {
            SAMPLE_NX * SAMPLE_NY - nan_samples
        } else {
            0
        };
    }

    // Analytic interior pre-classification (step 4): on shallow frames,
    // membership in the main cardioid or period-2 bulb is decided by closed
    // form before the orbit runs. Only interior pixels can be pre-classified,
    // and the full paths can only return `palette.interior` for those, so
    // the flag is output-invariant. The frame's centre is read in f64 once;
    // the pixel's own c is the centre plus its f64 offset — precise enough
    // that only boundary-adjacent pixels could be mislabelled, and there the
    // full path returns interior too.
    let preclassify = depth < PRECLASSIFY_MAX_DEPTH && ANALYTIC_INTERIOR.load(Ordering::Relaxed);
    // TEMP diagnostic: the setup floor (trap 2) — everything before the
    // row loop's render work.
    #[cfg(test)]
    if crate::simd::group_trap() == 2 {
        return (
            RenderMeta {
                palette_gen: palette.palette_gen(),
                cycle_phase_bits: palette.cycle_phase_bits(),
                ..Default::default()
            },
            timings,
        );
    }
    let (cx0, cy0) = (cre.to_f64(), cim.to_f64());
    let ref_x_px = 0.0f64;
    let ref_y_px = 0.0f64;
    let max_dcx = step * (half_w + (ref_x_px.abs()));
    let max_dcy = step * (half_h + (ref_y_px.abs()));
    let dmax_l1 = max_dcx + max_dcy;
    // The series-approximation seed: how many leading iterations every
    // pixel starts past (see [`sa_skip`]). Not for direct frames (the
    // delta recurrence doesn't run) or periodic references (their interior
    // mass retires through the ring buffer, and the seed composes through
    // a range the truncated orbit doesn't fully store). Its decision and
    // error constants are cached per exact orbit/geometry/flags key.
    let override_skip = SA_OVERRIDE.load(Ordering::Relaxed);
    let seed_key = SeedKey {
        orbit: orbit_key,
        direct,
        width,
        height,
        step_bits: step.to_bits(),
        sa_skip: SA_SKIP.load(Ordering::Relaxed),
        sa_override: override_skip,
        sa_bmax_override: SA_BMAX_OVERRIDE.load(Ordering::Relaxed),
        sa_margin_override: SA_MARGIN_OVERRIDE.load(Ordering::Relaxed),
        sa_lin_tol2_override: SA_LIN_TOL2_OVERRIDE.load(Ordering::Relaxed),
    };
    let mut seed_rebuilt = false;
    let mut seed_reused = false;
    let seed_setup = if orbit.render_cache.seed_key == Some(seed_key) {
        seed_reused = true;
        #[cfg(test)]
        SETUP_CACHE_HITS[2].fetch_add(1, Ordering::Relaxed);
        orbit.render_cache.seed.expect("seed cache key without value")
    } else {
        seed_rebuilt = true;
        let setup = {
            let reference: &mut ReferenceOrbitN = orbit;
            let t_probe = if collect { Some(std::time::Instant::now()) } else { None };
            let requested_skip =
                if !direct && override_skip != u32::MAX && reference.period.is_none() {
                    let plain_end = if reference.wild_from <= max_iter {
                        reference.wild_from.saturating_sub(1)
                    } else {
                        max_iter
                    };
                    override_skip.min(plain_end)
                } else if !direct && seed_key.sa_skip && reference.period.is_none() {
                    sa_skip(reference, width, height, step, max_iter)
                } else {
                    0
                };
            if let Some(t0) = t_probe {
                timings.sa_probe_ms = t0.elapsed().as_secs_f64() * 1e3;
            }
            let t_seed = if collect { Some(std::time::Instant::now()) } else { None };
            let (skip, seed_re, seed_im, seed_bmag, seed_berr, seed_c2, seed_rrepr) =
                setup_seed(
                    reference,
                    requested_skip,
                    max_iter,
                    dmax_l1,
                    override_skip == u32::MAX,
                );
            if let Some(t0) = t_seed {
                timings.seed_setup_ms = t0.elapsed().as_secs_f64() * 1e3;
            }
            SeedSetup {
                skip,
                seed_re,
                seed_im,
                seed_bmag,
                seed_berr,
                seed_c2,
                seed_rrepr,
            }
        };
        orbit.render_cache.seed_key = Some(seed_key);
        orbit.render_cache.seed = Some(setup);
        setup
    };
    if collect {
        timings.seed_rebuilt = seed_rebuilt;
        timings.seed_reused = seed_reused;
    }
    let reference: &ReferenceOrbitN = orbit;
    let frame = FrameCtx {
        reference,
        center_re: &cre,
        center_im: &cim,
        step,
        frac: coord_frac,
        half_w,
        half_h,
        ref_x_px,
        ref_y_px,
        max_iter,
        skip: seed_setup.skip,
        seed_re: seed_setup.seed_re,
        seed_im: seed_setup.seed_im,
        seed_bmag: seed_setup.seed_bmag,
        seed_berr: seed_setup.seed_berr,
        seed_c2: seed_setup.seed_c2,
        seed_rrepr: seed_setup.seed_rrepr,
        retire: if prepass_ran { nan_samples >= 8 } else { true },
        diag,
    };
    let meta = RenderMeta {
        norm_lo_bits: norm_lo.to_bits(),
        norm_inv_bits: norm_inv.to_bits(),
        seed_skip: seed_setup.skip,
        palette_gen: palette.palette_gen(),
        cycle_phase_bits: palette.cycle_phase_bits(),
    };
    // Frame-invariant AVX2 constants (palette inverse, retire configuration,
    // seed vectors, error coefficients) are built once per render; the row
    // kernel then only builds its row constants per row.
    #[cfg(not(target_arch = "aarch64"))]
    let group_consts = if groups {
        let t_gc = if collect { Some(std::time::Instant::now()) } else { None };
        let consts = unsafe { crate::simd::group_consts(&frame, &palette) };
        if let Some(t0) = t_gc {
            timings.group_consts_ms = t0.elapsed().as_secs_f64() * 1e3;
        }
        Some(consts)
    } else {
        None
    };
    let blit_regions: [Region; 2];
    let regions: &[Region] = if let Some((prev, dx, dy, prev_meta)) = blit {
        if prev_meta == meta && meta.seed_skip == 0 {
            let t_pan = if collect { Some(std::time::Instant::now()) } else { None };
            pan_shift_in(prev, out, width, height, dx, dy, pool);
            if let Some(t0) = t_pan {
                timings.pan_shift_ms = t0.elapsed().as_secs_f64() * 1e3;
            }
            timings.blit_applied = true;
            let (horizontal, vertical) = pan_strips(dx, dy, width, height);
            blit_regions = [horizontal.unwrap_or_else(Region::empty), vertical.unwrap_or_else(Region::empty)];
            &blit_regions
        } else {
            regions
        }
    } else {
        regions
    };
    // The rows to render: the whole frame for an empty `regions`, or the
    // given sub-rectangles (drag-blit edge strips). All regions share one
    // row pass and one pool install so disjoint strips do not pay a barrier
    // each; short regions split into 8-pixel-aligned column tiles. The
    // split changes no pixel, outcome count, or region order — only wall
    // time. Per-row outcome counts go straight to the atomics.
    let full = Region { cols: (0, width as usize), rows: (0, height as usize) };
    let regions: &[Region] = if regions.is_empty() { std::slice::from_ref(&full) } else { regions };
    let t_rows = if collect { Some(std::time::Instant::now()) } else { None };
    let render_span = |line: &mut [u32],
                       cols: std::ops::Range<usize>,
                       shift_cols: usize,
                       row_off_px: f64,
                       dy: f64|
     -> [usize; 3] {
        // A column-tile span starts at global column `shift_cols`; shifting
        // half_w by that exact integer makes local `col - half_w'` equal the
        // full-row `(shift_cols + col) - half_w` bit-for-bit (all values are
        // half-integers below 2^53), so the existing row kernels run on the
        // disjoint span with identical group lanes, preclassify bounds and
        // pixel coordinates.
        let shifted_frame;
        let frame_ref: &FrameCtx<'_> = if shift_cols == 0 {
            &frame
        } else {
            shifted_frame = FrameCtx { half_w: frame.half_w - shift_cols as f64, ..frame };
            &shifted_frame
        };
        #[cfg(not(target_arch = "aarch64"))]
        let shifted_consts;
        let mut counts = [0usize; 3];
        if direct {
            for (i, px) in line[cols.start..cols.end].iter_mut().enumerate() {
                let xoff_px = (cols.start + i) as f64 - frame_ref.half_w;
                if preclassify && in_interior(cx0 + xoff_px * step, cy0 + dy) {
                    *px = palette.interior;
                    continue;
                }
                let (cx, cy) = pixel_coord(&cre, &cim, coord_frac, xoff_px, row_off_px, step);
                *px = shade(&cx, &cy, max_iter, &palette);
            }
        } else {
            let mut col = cols.start;
            #[cfg(target_arch = "aarch64")]
            if groups {
                let interior = |col: usize| {
                    preclassify
                        && in_interior(cx0 + (col as f64 - frame_ref.half_w) * step, cy0 + dy)
                };
                counts = crate::simd_neon::shade_row(
                    frame_ref, line, cols.clone(), row_off_px, interior, &palette,
                );
                col = cols.end;
            }
            #[cfg(not(target_arch = "aarch64"))]
            if groups {
                let consts_ref: &crate::simd::GroupConsts = if shift_cols == 0 {
                    group_consts.as_ref().expect("groups implies consts")
                } else {
                    shifted_consts = unsafe { crate::simd::group_consts(frame_ref, &palette) };
                    &shifted_consts
                };
                let (end, group_counts) = unsafe {
                    crate::simd::shade_row_groups(
                        frame_ref,
                        consts_ref,
                        col,
                        cols.end,
                        row_off_px,
                        preclassify,
                        cx0,
                        cy0,
                        dy,
                        &palette,
                        line,
                    )
                };
                col = end;
                for k in 0..3 {
                    counts[k] += group_counts[k];
                }
            }
            for (i, px) in line[col..cols.end].iter_mut().enumerate() {
                let xoff_px = (col + i) as f64 - frame_ref.half_w;
                if preclassify && in_interior(cx0 + xoff_px * step, cy0 + dy) {
                    *px = palette.interior;
                    counts[1] += 1;
                    continue;
                }
                let (color, outcome) = shade_perturbed(frame_ref, xoff_px, row_off_px, &palette);
                *px = color;
                counts[outcome as usize] += 1;
            }
        }
        counts
    };
    let mut row_lo = usize::MAX;
    let mut row_hi = 0usize;
    for region in regions {
        if region.cols.0 < region.cols.1 && region.rows.0 < region.rows.1 {
            row_lo = row_lo.min(region.rows.0);
            row_hi = row_hi.max(region.rows.1);
        }
    }
    if row_lo < row_hi {
        let threads = match pool {
            Some(p) => p.current_num_threads(),
            None => rayon::current_num_threads(),
        };
        let w = width as usize;
        let mut render_rows = || {
            let rows = &mut out[row_lo * w..row_hi * w];
            rows.par_chunks_mut(w).enumerate().for_each(|(ri, line)| {
                let row = row_lo + ri;
                // Row 0 is the top of the screen = larger imaginary part.
                let yoff_px = half_h - row as f64;
                let dy = yoff_px * step;
                let mut counts = [0usize; 3];
                for region in regions {
                    let (c0, c1) = region.cols;
                    let (r0, r1) = region.rows;
                    if c0 >= c1 || row < r0 || row >= r1 {
                        continue;
                    }
                    let tile_cols = column_tile_width(c1 - c0, r1 - r0, threads);
                    if tile_cols > 0 {
                        let tile_counts = line[c0..c1]
                            .par_chunks_mut(tile_cols)
                            .enumerate()
                            .map(|(k, span)| {
                                let base = c0 + k * tile_cols;
                                render_span(span, 0..span.len(), base, yoff_px, dy)
                            })
                            .reduce(
                                || [0usize; 3],
                                |mut a, b| {
                                    for i in 0..3 {
                                        a[i] += b[i];
                                    }
                                    a
                                },
                            );
                        for i in 0..3 {
                            counts[i] += tile_counts[i];
                        }
                    } else {
                        let seg_counts = render_span(line, c0..c1, 0, yoff_px, dy);
                        for i in 0..3 {
                            counts[i] += seg_counts[i];
                        }
                    }
                }
                PERT_ESCAPED.fetch_add(counts[0], Ordering::Relaxed);
                PERT_INTERIOR.fetch_add(counts[1], Ordering::Relaxed);
                PERT_FALLBACK.fetch_add(counts[2], Ordering::Relaxed);
            });
        };
        match pool {
            Some(p) => p.install(render_rows),
            None => render_rows(),
        }
    }
    if let Some(t0) = t_rows {
        timings.rows_ms = t0.elapsed().as_secs_f64() * 1e3;
    }

    let total_ms = t_all.elapsed().as_secs_f64() * 1e3;
    timings.total_ms = total_ms;
    if bench {
        let loop_ms = total_ms - pal_ms - ref_ms;
        eprintln!(
            "  [bench] total {:.3} ms | palette {:.3} ms | ref-orbit {:.3} ms | loop {:.3} ms | prepass {:.3} ms | sa-probe {:.3} ms | seed {:.3} ms | group-consts {:.3} ms | rows {:.3} ms | pan-shift {:.3} ms | cache orbit={} prepass={} seed={} | samples {} nan {}",
            total_ms,
            pal_ms,
            ref_ms,
            loop_ms,
            timings.prepass_ms,
            timings.sa_probe_ms,
            timings.seed_setup_ms,
            timings.group_consts_ms,
            timings.rows_ms,
            timings.pan_shift_ms,
            if timings.orbit_rebuilt { "rebuild" } else { "hit" },
            if timings.prepass_reused { "hit" } else if timings.prepass_computed { "run" } else { "none" },
            if timings.seed_reused { "hit" } else if timings.seed_rebuilt { "run" } else { "none" },
            timings.prepass_samples,
            timings.prepass_nan,
        );
    }
    (meta, timings)
}

/// Exact re-derivations (calls into the fixed-point path) since the last
/// read — tests only: the unseeded-retry contract is about how few of the
/// marginal pixels actually reach this path.
#[cfg(test)]
static EXACT_REDERIVATIONS: AtomicUsize = AtomicUsize::new(0);

#[cfg(test)]
static SETUP_CACHE_HITS: [AtomicUsize; 3] = [
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
];

#[cfg(test)]
fn setup_cache_hits() -> [usize; 3] {
    [
        SETUP_CACHE_HITS[0].swap(0, Ordering::Relaxed),
        SETUP_CACHE_HITS[1].swap(0, Ordering::Relaxed),
        SETUP_CACHE_HITS[2].swap(0, Ordering::Relaxed),
    ]
}

#[cfg(test)]
fn exact_rederivations() -> usize {
    EXACT_REDERIVATIONS.swap(0, Ordering::Relaxed)
}

/// Unseeded retries attempted / resolved without the exact path (tests only).
#[cfg(test)]
static UNSEEDED_RETRIES: [AtomicUsize; 2] = [AtomicUsize::new(0), AtomicUsize::new(0)];

#[cfg(test)]
fn unseeded_retries() -> (usize, usize) {
    (
        UNSEEDED_RETRIES[0].swap(0, Ordering::Relaxed),
        UNSEEDED_RETRIES[1].swap(0, Ordering::Relaxed),
    )
}

/// Iterate z <- z^2 + c from zero for one pixel and map the result to a color.
///
/// Uses the same dynamic-limb fixed-point loop as the verification net's
/// re-derivation (`shade_rederive`), which is bit-for-bit equivalent to the
/// generic [`FxN`] loop and substantially cheaper for the direct path.
pub(crate) fn shade(cx: &FxN, cy: &FxN, max_iter: u32, palette: &Palette) -> u32 {
    shade_fast(cx, cy, max_iter, palette, false)
}

/// Compatibility entry point for the legacy probe tests: the re-derivation
/// path is now the dynamic-limb full-grid [`shade_rederive`] (the old
/// fixed frac-128 loop truncated pixel coordinates below ~1e-39).
pub(crate) fn shade_reduced(cx: &FxN, cy: &FxN, max_iter: u32, palette: &Palette) -> u32 {
    shade_rederive(cx, cy, max_iter, palette)
}

// --- Fast exact re-derivation (dynamic-limb sign-magnitude fixed point) ---
//
// The verification net re-derives marginal pixels from z_0 in exact
// fixed point. The generic FxN loop copies 192-byte structs and uses a
// 48-limb multiplication scratch per operation; this specialized loop
// keeps just the needed limb count in stack arrays, with frac matching
// the frame grid (so it agrees bit-for-bit with `shade_direct_from`).

#[inline]
fn limbs_to_f64(mag: &[u64], frac: u32) -> f64 {
    let mut len = mag.len();
    while len > 0 && mag[len - 1] == 0 {
        len -= 1;
    }
    if len == 0 {
        return 0.0;
    }
    let top = mag[len - 1];
    let s = top.leading_zeros();
    let mut hi = top << s;
    if s > 0 && len >= 2 {
        hi |= mag[len - 2] >> (64 - s);
    }
    let e = 64i32 * (len as i32 - 1) - s as i32 - frac as i32;
    let e = e.clamp(-1080, 950);
    let mut m = hi >> 11;
    if (hi >> 10) & 1 != 0 {
        m += 1;
    }
    let mut field = (e as i64 + 1086) as u64;
    if m >> 53 != 0 {
        m >>= 1;
        field += 1;
    }
    f64::from_bits((field << 52) | (m & ((1u64 << 52) - 1)))
}

#[inline]
fn cmp_limbs<const N: usize>(a: &[u64; N], b: &[u64; N]) -> std::cmp::Ordering {
    for k in (0..N).rev() {
        if a[k] != b[k] {
            return a[k].cmp(&b[k]);
        }
    }
    std::cmp::Ordering::Equal
}

#[inline]
fn add_signed_limbs<const N: usize>(
    a: ([u64; N], bool),
    b: ([u64; N], bool),
) -> ([u64; N], bool) {
    if a.1 == b.1 {
        let mut out = [0u64; N];
        let mut carry = 0u128;
        for k in 0..N {
            let t = a.0[k] as u128 + b.0[k] as u128 + carry;
            out[k] = t as u64;
            carry = t >> 64;
        }
        debug_assert_eq!(carry, 0);
        (out, a.1)
    } else {
        let (big, small, neg) = if cmp_limbs(&a.0, &b.0) != std::cmp::Ordering::Less {
            (a.0, b.0, a.1)
        } else {
            (b.0, a.0, b.1)
        };
        let mut out = [0u64; N];
        let mut borrow = 0i128;
        for k in 0..N {
            let d = big[k] as i128 - small[k] as i128 - borrow;
            borrow = if d < 0 { 1 } else { 0 };
            out[k] = (d + (1i128 << 64)) as u64;
        }
        debug_assert_eq!(borrow, 0);
        (out, neg)
    }
}

/// Shared scratch size for one full product of two N-limb operands; the
/// widest [`shade_fixed`] instantiation is `REDERIVE_MAX_LIMBS` limbs.
const PROD_SCRATCH_LIMBS: usize = 2 * REDERIVE_MAX_LIMBS;

/// Full `2N`-limb schoolbook product of two N-limb magnitudes. Writes only
/// the used `2N` limbs of `prod` (zeroing them first); arithmetic identical
/// to the old local `[u64; 40]` product.
#[inline]
#[allow(clippy::needless_range_loop)]
fn mul_prod_limbs<const N: usize>(prod: &mut [u64], a: &[u64; N], b: &[u64; N]) {
    debug_assert!(prod.len() >= 2 * N);
    let prod = &mut prod[..2 * N];
    prod.fill(0);
    for k in 0..N {
        let mut carry = 0u128;
        for j in 0..N {
            let t = prod[k + j] as u128 + a[k] as u128 * b[j] as u128 + carry;
            prod[k + j] = t as u64;
            carry = t >> 64;
        }
        prod[k + N] = prod[k + N].wrapping_add(carry as u64);
    }
}

/// Full `2N`-limb symmetric square: `N(N+1)/2` products accumulated column
/// by column, every product limb written (including the final carry) with
/// no pre-zeroing. The full product of N-limb operands fits in `2N` limbs,
/// so its limbs are mathematically unique and match [`mul_prod_limbs`]`(a, a)`
/// bit for bit.
#[inline]
#[allow(clippy::needless_range_loop)]
fn sq_prod_limbs<const N: usize>(prod: &mut [u64], a: &[u64; N]) {
    debug_assert!(prod.len() >= 2 * N);
    if N == 0 {
        return;
    }
    let prod = &mut prod[..2 * N];
    let mut carry: u128 = 0;
    for k in 0..2 * N - 1 {
        // Column k = sum_{i+j=k} a_i·a_j: diagonal once, off-diagonal pairs
        // doubled. A doubled product can exceed u128, so `acc` holds the
        // low 128 bits and `hi` counts multiples of 2^128.
        let mut acc: u128 = carry;
        let mut hi: u64 = 0;
        let lo = k.saturating_sub(N - 1);
        let hi_i = k.min(N - 1);
        for i in lo..=hi_i {
            let j = k - i;
            if i > j {
                break;
            }
            let p = (a[i] as u128) * (a[j] as u128);
            let (s, c) = acc.overflowing_add(p);
            acc = s;
            hi += c as u64;
            if i != j {
                let (s, c) = acc.overflowing_add(p);
                acc = s;
                hi += c as u64;
            }
        }
        prod[k] = acc as u64;
        carry = (acc >> 64) + ((hi as u128) << 64);
    }
    debug_assert!(carry >> 64 == 0);
    prod[2 * N - 1] = carry as u64;
}

/// Shift a full `2N`-limb product right by `frac` bits, rounding half-up,
/// and load the low N limbs of the result with its sign. The window and
/// overflow checks are the old `mul_limbs` extraction verbatim; initial
/// carry reads beyond `2N` limbs are zero (the old `[u64; 40]` product was
/// zero-filled there, and small N / large frac grids can reach them).
#[inline]
#[allow(clippy::needless_range_loop)]
fn round_limbs<const N: usize>(
    prod: &[u64],
    xor_neg: bool,
    frac: u32,
) -> ([u64; N], bool) {
    debug_assert!(prod.len() >= 2 * N);
    let word = (frac / 64) as usize;
    let bit = frac % 64;
    let mut out = [0u64; N];
    let mut carry: u128 = if frac == 0 {
        0
    } else if bit == 0 {
        if word > 0 && word - 1 < 2 * N {
            ((prod[word - 1] >> 63) & 1) as u128
        } else {
            0
        }
    } else if word < 2 * N {
        ((prod[word] >> (bit - 1)) & 1) as u128
    } else {
        0
    };
    let mut overflow = false;
    for k in 0..N {
        let lo_idx = word + k;
        let hi_idx = word + k + 1;
        let mut v = 0u128;
        if lo_idx < 2 * N {
            v = (prod[lo_idx] as u128) >> bit;
        }
        if bit != 0 && hi_idx < 2 * N {
            // The upper limb's share of *this* limb is its low `64 − bit`
            // bits; its top `bit` bits belong to the next limb up, which
            // reads that limb directly — so they are not carried (adding
            // them would count them twice). Past the last limb there is no
            // next limb: those bits are the product overflowing the N-limb
            // integer part, recorded instead of vanishing into a wrapping
            // shift (which is how an undersized integer part once wrapped
            // silently, even in debug builds).
            let hi = (prod[hi_idx] as u128) << (64 - bit);
            v |= hi & u64::MAX as u128;
            if k == N - 1 {
                overflow |= hi >> 64 != 0;
            }
        }
        let t = v + carry;
        out[k] = t as u64;
        carry = t >> 64;
    }
    // Limbs of the product wholly above the window overflow it as well.
    overflow |= prod[(word + N + 1).min(2 * N)..2 * N].iter().any(|&x| x != 0);
    debug_assert!(
        carry == 0 && !overflow,
        "mul_limbs overflow (N={N}, frac={frac}): the integer part is undersized"
    );
    let neg = xor_neg && out.iter().any(|&x| x != 0);
    (out, neg)
}

#[inline]
fn mul_limbs<const N: usize>(
    prod: &mut [u64],
    a: &[u64; N],
    aneg: bool,
    b: &[u64; N],
    bneg: bool,
    frac: u32,
) -> ([u64; N], bool) {
    mul_prod_limbs::<N>(prod, a, b);
    round_limbs::<N>(&prod[..2 * N], aneg ^ bneg, frac)
}

#[inline]
fn sq_limbs<const N: usize>(
    prod: &mut [u64],
    a: &[u64; N],
    frac: u32,
) -> ([u64; N], bool) {
    sq_prod_limbs::<N>(prod, a);
    round_limbs::<N>(&prod[..2 * N], false, frac)
}

fn shade_fixed<const N: usize>(
    cx: &FxN,
    cy: &FxN,
    frac: u32,
    max_iter: u32,
    palette: &Palette,
) -> u32 {
    let mut cxv = *cx;
    let mut cyv = *cy;
    if cxv.frac != frac || cyv.frac != frac {
        if cxv.frac < frac {
            cxv.rescale_up(frac);
        }
        if cyv.frac < frac {
            cyv.rescale_up(frac);
        }
        if cxv.frac > frac {
            cxv = cxv.trunc_frac(frac);
        }
        if cyv.frac > frac {
            cyv = cyv.trunc_frac(frac);
        }
    }
    let mut cxm = [0u64; N];
    let mut cym = [0u64; N];
    let (lx, nx) = cxv.limbs();
    let (ly, ny) = cyv.limbs();
    debug_assert!(lx.len() <= N && ly.len() <= N);
    cxm[..lx.len()].copy_from_slice(lx);
    cym[..ly.len()].copy_from_slice(ly);
    let cxs = (cxm, nx && lx.iter().any(|&x| x != 0));
    let cys = (cym, ny && ly.iter().any(|&x| x != 0));
    let mut zx = ([0u64; N], false);
    let mut zy = ([0u64; N], false);
    let mut scratch = [0u64; PROD_SCRATCH_LIMBS];
    let mut iter = 0u32;
    while iter < max_iter {
        let x2 = sq_limbs::<N>(&mut scratch, &zx.0, frac);
        let y2 = sq_limbs::<N>(&mut scratch, &zy.0, frac);
        let m = limbs_to_f64(&x2.0, frac) + limbs_to_f64(&y2.0, frac);
        if m > BAIL_SQUARED {
            return palette.color(smooth_count(iter, m));
        }
        let zxy = mul_limbs::<N>(&mut scratch, &zx.0, zx.1, &zy.0, zy.1, frac);
        let nx = add_signed_limbs::<N>(add_signed_limbs(x2, (y2.0, !y2.1)), cxs);
        let zxy2 = (zxy.0, zxy.1);
        let zxy_plus = add_signed_limbs::<N>(zxy2, zxy2);
        zy = add_signed_limbs::<N>(zxy_plus, cys);
        zx = nx;
        iter += 1;
    }
    palette.interior
}

/// Fast exact direct-path entry point: dispatches the dynamic limb count
/// needed by this frame's fixed-point grid. Falls back to the generic FxN
/// loop in DE mode (derivative orbit) or for absurdly out-of-range centres.
pub(crate) fn shade_rederive(cx: &FxN, cy: &FxN, max_iter: u32, palette: &Palette) -> u32 {
    shade_fast(cx, cy, max_iter, palette, true)
}

#[inline]
fn shade_fast(cx: &FxN, cy: &FxN, max_iter: u32, palette: &Palette, count_rederive: bool) -> u32 {
    if DISTANCE_ESTIMATE.load(Ordering::Relaxed) {
        let frac = cx.frac.max(cy.frac);
        return shade_direct_from(FxN::zero(frac), FxN::zero(frac), *cx, *cy, 0, max_iter, palette);
    }
    let fx = cx.to_f64();
    let fy = cy.to_f64();
    if !(fx.abs() <= 16.0 && fy.abs() <= 16.0) {
        let frac = cx.frac.max(cy.frac);
        return shade_direct_from(FxN::zero(frac), FxN::zero(frac), *cx, *cy, 0, max_iter, palette);
    }
    #[cfg(test)]
    if count_rederive {
        EXACT_REDERIVATIONS.fetch_add(1, Ordering::Relaxed);
    }
    #[cfg(not(test))]
    let _ = count_rederive;
    let frac = cx.frac.max(cy.frac);
    let limbs = rederive_limbs(frac);
    match limbs {
        0..=2 => shade_fixed::<2>(cx, cy, frac, max_iter, palette),
        3 => shade_fixed::<3>(cx, cy, frac, max_iter, palette),
        4 => shade_fixed::<4>(cx, cy, frac, max_iter, palette),
        5 => shade_fixed::<5>(cx, cy, frac, max_iter, palette),
        6 => shade_fixed::<6>(cx, cy, frac, max_iter, palette),
        7 | 8 => shade_fixed::<8>(cx, cy, frac, max_iter, palette),
        9 | 10 => shade_fixed::<10>(cx, cy, frac, max_iter, palette),
        11 | 12 => shade_fixed::<12>(cx, cy, frac, max_iter, palette),
        13..=16 => shade_fixed::<16>(cx, cy, frac, max_iter, palette),
        // Beyond 19 limbs (never reached: the deepest frame's grid, 1184
        // fractional bits, needs 19) the generic loop is the safe path.
        _ if limbs > 19 => {
            let zx = FxN::zero(frac);
            shade_direct_from(zx, zx, *cx, *cy, 0, max_iter, palette)
        }
        _ => shade_fixed::<19>(cx, cy, frac, max_iter, palette),
    }
}

/// Integer bits the re-derivation loop keeps above the fractional grid.
/// The bail check runs *before* a step's squaring, so the largest value the
/// loop ever squares is an escaped `z`: with `|z| ≤ 16` at the check, the
/// step lands at `|z| ≤ |z|² + |c| ≤ 272` and the next iteration squares
/// it — 73984, which needs 17 integer bits. (The old budget was 12, on the
/// mistaken reading that `|z|² < 512` bounds every square: at the scale bands
/// whose grid left only 12–16 integer bits — every 64 bits of precision,
/// i.e. every ~19 decades, starting near depth 18 — the squares wrapped
/// modulo the short integer part and a third of the re-derived escaping
/// pixels came back with the wrong colour.) 24 leaves `|z| < 4096` of room
/// while still fitting the deepest frame's 1184-bit grid in 19 limbs.
pub(crate) const REDERIVE_INT_BITS: usize = 24;
/// Widest [`shade_fixed`] instantiation (the deepest frame's grid plus
/// [`REDERIVE_INT_BITS`] fits in 19 limbs).
const REDERIVE_MAX_LIMBS: usize = 19;

/// The limb count [`shade_fixed`] needs for a grid of `frac` fractional
/// bits — at least two limbs, always enough for the integer part above.
fn rederive_limbs(frac: u32) -> usize {
    (frac as usize + REDERIVE_INT_BITS).div_ceil(64).max(2)
}

/// Wild threshold for the NEON loop's tail verification. The scalar
/// and AVX2 paths gate tail probing on the tracked tail-start error
/// (`tail_zerr`) instead; the NEON loop has not been ported to error
/// tracking yet and still uses this wild gate with fixed probe
/// epsilons (see the NEON port note in REWRITE.md).
pub(crate) const TAIL_VERIFY_WILD: u32 = 256;

/// March z <- z^2 + c in fixed point from state (zx, zy) at step `iter`,
/// checking |z|^2 (via f64 approximations of the squares, as
/// [`shade_direct_from`] does) at each step. Returns `Some((it, m))` on
/// escape, `None` when the budget runs out (interior).
pub(crate) fn march_fxn(
    mut zx: FxN,
    mut zy: FxN,
    cx: &FxN,
    cy: &FxN,
    mut iter: u32,
    max_iter: u32,
) -> Option<(u32, f64)> {
    let mut scratch = [0u64; MUL_LIMBS];
    while iter < max_iter {
        let m = zx.sqr_into(&mut scratch).to_f64() + zy.sqr_into(&mut scratch).to_f64();
        if m > BAIL_SQUARED {
            return Some((iter, m));
        }
        let zxy = zx.mul_into(&zy, &mut scratch);
        let x2 = zx.sqr_into(&mut scratch);
        let y2 = zy.sqr_into(&mut scratch);
        let next_x = x2.sub(&y2).add(cx);
        let next_y = zxy.add(&zxy).add(cy);
        zx = next_x;
        zy = next_y;
        iter += 1;
    }
    None
}

/// Whether the crossover tail's interior declaration from start (zx0, zy0)
/// at step `wild - 1` is unreliable: march from starts perturbed by
/// ±`probe_eps` in each axis (the tracked error scale of the tail start,
/// floored at 1e-8); any escaping probe means the true start — within
/// the error scale of the perturbed one — may escape too, so the pixel
/// must be re-derived exactly from z_0. The base march must already
/// have returned `None` (interior) for this to be called.
pub(crate) fn tail_start_unreliable(
    zx0: FxN,
    zy0: FxN,
    cx: &FxN,
    cy: &FxN,
    wild: u32,
    max_iter: u32,
    probe_eps: f64,
) -> bool {
    let frac = cx.frac.max(cy.frac);
    let eps = FxN::from_f64(probe_eps, frac);
    let march_from = |zx: FxN, zy: FxN| -> Option<(u32, f64)> {
        let mut scratch = [0u64; MUL_LIMBS];
        let m0 = zx.sqr_into(&mut scratch).to_f64() + zy.sqr_into(&mut scratch).to_f64();
        if m0 > BAIL_SQUARED {
            return Some((wild - 1, m0));
        }
        let zxy = zx.mul_into(&zy, &mut scratch);
        let x2 = zx.sqr_into(&mut scratch);
        let y2 = zy.sqr_into(&mut scratch);
        let next_x = x2.sub(&y2).add(cx);
        let next_y = zxy.add(&zxy).add(cy);
        march_fxn(next_x, next_y, cx, cy, wild, max_iter)
    };
    [
        march_from(zx0.add(&eps), zy0),
        march_from(zx0.sub(&eps), zy0),
        march_from(zx0, zy0.add(&eps)),
        march_from(zx0, zy0.sub(&eps)),
    ]
    .iter()
    .any(|m| m.is_some())
}

/// Whether the crossover tail's *escape* declaration from start (zx0, zy0)
/// at step `wild - 1` is unreliable: march from starts perturbed by
/// ±`probe_eps` in each axis (the tracked error scale of the tail start,
/// floored at 1e-12); any interior probe means the true start — within
/// the error scale of the perturbed one — may stay interior, so the pixel
/// must be re-derived exactly from z_0. The mirror of
/// [`tail_start_unreliable`].
pub(crate) fn tail_escape_unreliable(
    zx0: FxN,
    zy0: FxN,
    cx: &FxN,
    cy: &FxN,
    wild: u32,
    max_iter: u32,
    probe_eps: f64,
) -> bool {
    let frac = cx.frac.max(cy.frac);
    let eps = FxN::from_f64(probe_eps, frac);
    let base = {
        let mut scratch = [0u64; MUL_LIMBS];
        let m0 = zx0.sqr_into(&mut scratch).to_f64() + zy0.sqr_into(&mut scratch).to_f64();
        if m0 > BAIL_SQUARED {
            Some((wild - 1, m0))
        } else {
            let zxy = zx0.mul_into(&zy0, &mut scratch);
            let x2 = zx0.sqr_into(&mut scratch);
            let y2 = zy0.sqr_into(&mut scratch);
            march_fxn(x2.sub(&y2).add(cx), zxy.add(&zxy).add(cy), cx, cy, wild, max_iter)
        }
    };
    let Some((base_it, _)) = base else { return false; };
    let march_from = |zx: FxN, zy: FxN| -> Option<(u32, f64)> {
        let mut scratch = [0u64; MUL_LIMBS];
        let m0 = zx.sqr_into(&mut scratch).to_f64() + zy.sqr_into(&mut scratch).to_f64();
        if m0 > BAIL_SQUARED {
            return Some((wild - 1, m0));
        }
        let zxy = zx.mul_into(&zy, &mut scratch);
        let x2 = zx.sqr_into(&mut scratch);
        let y2 = zy.sqr_into(&mut scratch);
        let next_x = x2.sub(&y2).add(cx);
        let next_y = zxy.add(&zxy).add(cy);
        march_fxn(next_x, next_y, cx, cy, wild, max_iter)
    };
    [
        march_from(zx0.add(&eps), zy0),
        march_from(zx0.sub(&eps), zy0),
        march_from(zx0, zy0.add(&eps)),
        march_from(zx0, zy0.sub(&eps)),
    ]
    .iter()
    .any(|m| match m {
        None => true,
        // Any probe escaping at a different step than the base march
        // means the escape *step* (and hence the colour) is sensitive
        // to the start error — re-derive rather than trust it.
        Some((it, _)) => *it != base_it,
    })
}

/// Iterate z <- z^2 + c for one pixel starting from state (`zx`, `zy`) at
/// step `iter`, and map the result to a color.
///
/// All fixed-point work runs on [`FxN`] with one reused multiplication
/// scratch — the whole function, including the crossover that feeds it,
/// allocates nothing. `pub(crate)` for the group loop in [`crate::simd`]
/// (step 5), whose crossover tail finishes surviving lanes here.
pub(crate) fn shade_direct_from(
    mut zx: FxN,
    mut zy: FxN,
    cx: FxN,
    cy: FxN,
    mut iter: u32,
    max_iter: u32,
    palette: &Palette,
) -> u32 {
    let mut m = 0.0f64; // |z|^2 of the current z
    let mut scratch = [0u64; MUL_LIMBS];
    // DE mode: the derivative orbit in f64 alongside the fixed-point z. The
    // z used by the w update is the f64 approximation of the current point —
    // the same precision the bail-out test already runs at, and w only feeds
    // the colour, never the orbit.
    let de = DISTANCE_ESTIMATE.load(Ordering::Relaxed);
    let mut wre = 0.0f64;
    let mut wim = 0.0f64;
    #[cfg(test)]
    TEMP_STEPS.fetch_add(1, Ordering::Relaxed); // probe marker

    while iter < max_iter {
        #[cfg(test)]
        TEMP_STEPS.fetch_add(1, Ordering::Relaxed);
        let x2 = zx.sqr_into(&mut scratch);
        let y2 = zy.sqr_into(&mut scratch);
        // f64 approximations suffice for the bail-out test: values stay
        // bounded by it, and 2^-53 relative is invisible next to 256.
        m = x2.to_f64() + y2.to_f64();
        if m > BAIL_SQUARED {
            break;
        }
        if de {
            // w' = 2·z·w + 1 at the current point, before stepping z.
            let zr = zx.to_f64();
            let zi = zy.to_f64();
            let nw_re = 2.0 * (zr * wre - zi * wim) + 1.0;
            let nw_im = 2.0 * (zr * wim + zi * wre);
            wre = nw_re;
            wim = nw_im;
        }
        let zxy = zx.mul_into(&zy, &mut scratch);
        let next_x = x2.sub(&y2).add(&cx);
        zy = zxy.add(&zxy).add(&cy);
        zx = next_x;
        iter += 1;
    }

    if iter == max_iter {
        return palette.interior;
    }

    if de {
        return palette.color_dist(de_distance(m, wre, wim));
    }
    palette.color(smooth_count(iter, m))
}

/// Smooth (fractional) iteration count to kill banding. `pub(crate)` for
/// the group loop in [`crate::simd`] (step 5).
pub(crate) fn smooth_count(iter: u32, m: f64) -> f64 {
    let log2_abs_z = 0.5 * m.log2();
    iter as f64 + 1.0 - log2_abs_z.log2()
}

/// How a pixel's orbit finished under the perturbed path. `pub(crate)` for
/// the group loop in [`crate::simd`] (step 5).
#[derive(Clone, Copy)]
pub(crate) enum Outcome {
    /// Escaped the bail-out radius.
    Escaped,
    /// Landed in the set: either it survived the whole iteration budget, or
    /// it converged onto a cycle of the set (period detection).
    Interior,
    /// Crossed into untrustworthy reference territory; finished directly.
    FellBack,
}

// --- The old banding estimator (probe support) ---------------------------
//
// Step 6's escape-time banding pre-pass is deleted (2026-12-17 — banded
// lost every profile frame at the app's regime, `band_revisit`'s table;
// the deletion is the run log's entry). What stays is the estimator itself
// and its parameters, as `#[cfg(test)]` support for `ppx_probe`: its PPS
// section prices the per-pixel-cap reading of davidbau's survey note
// against the post-BLA residue with the *old estimator's own cap* on each
// group's sample pixel, and the closure's numbers (100% EST_LATE on the
// spirals, 0.09% over-cap lane-iters on after-20) are that cap's
// measurements. Nothing on the render side reads it.

/// The estimator's iteration cap. Estimates beyond this are not worth
/// chasing: the cap the mechanism built only grew by the margin, and a
/// pixel still alive at the cap is a late/interior sample anyway.
#[cfg(test)]
const PREPASS_CAP: u32 = 64;

/// The estimator sampled one pixel per 8-pixel group, this many pixels
/// into the group — "every 8th pixel" overall.
#[cfg(test)]
const PREPASS_SAMPLE_OFFSET: usize = 4;

/// Slack the mechanism added to a sample's escape count for the group's
/// cap: neighbours within the group escape within a few iterations of the
/// sample's count, and the slack is what kept those neighbours from
/// falling through.
#[cfg(test)]
const BANDING_MARGIN: u32 = 16;

/// A sample that never escaped inside [`PREPASS_CAP`] (or was cut short by
/// the trust limit): "no estimate — run the full budget."
#[cfg(test)]
const EST_LATE: u32 = u32::MAX;

/// The cheap low-res estimate: one scalar delta loop capped at
/// [`PREPASS_CAP`] iterations, estimating the iteration the orbit crosses
/// [`BAIL_SQUARED`]. The loop is the perturbed delta recurrence without the
/// period probe or the crossover — an estimate, not a verdict. It stops at
/// the trust limit like the real loop does (`plain_end`): past it the f64
/// delta no longer places the pixel, so a sample still alive there is
/// `EST_LATE`. Returns the escape iteration, or [`EST_LATE`].
///
/// Banding's pre-pass ran this per group and capped the group loop with
/// the result; the mechanism is gone (see the section header) and this
/// survives as `ppx_probe`'s PPS cap reading's instrument — the estimator
/// measured from outside, against the residue it once addressed.
#[cfg(test)]
fn estimate_escape(reference: &ReferenceOrbitN, dcx: f64, dcy: f64, plain_end: u32, cap: u32) -> u32 {
    let mut dre = 0.0f64;
    let mut dzi = 0.0f64;
    let end = plain_end.min(cap);
    for iter in 0..end {
        let i = iter as usize;
        let zr = reference.z_re(i) + dre;
        let zi = reference.z_im(i) + dzi;
        if zr * zr + zi * zi > BAIL_SQUARED {
            return iter;
        }
        let rr2 = 2.0 * reference.z_re(i);
        let ri2 = 2.0 * reference.z_im(i);
        let ndre = rr2 * dre - ri2 * dzi + dre * dre - dzi * dzi + dcx;
        let ndzi = rr2 * dzi + ri2 * dre + (dre + dre) * dzi + dcy;
        dre = ndre;
        dzi = ndzi;
    }
    EST_LATE
}

/// The series-approximation seed's probe-grid side: an 8×8 grid of probe
/// pixels, each walked through the delta recurrence until its first event
/// — escape, linear-regime exit (|δ|² past [`SA_LIN_TOL2`]), or the probe
/// budget. The frame's skip is the minimum event step across the grid (the
/// most conservative probe decides for everyone), clamped below the trust
/// limit, trimmed by [`SA_MARGIN`], and floored at [`SA_MIN_SKIP`] — below
/// that the seed's one complex multiply-accumulate per pixel wouldn't pay
/// for itself. Calibrated by `sa_probe`: the deep frames' leading
/// iterations are 74–99% skippable at the strict threshold; the shallow
/// ones (median escape 4–9) floor out at 0.
///
/// Re-swept by `sa_resweep` (2026-12-17) once [`SA_BMAX`] bounded the
/// flips directly: the tolerance is never the binding constraint —
/// 1e-6 / 1e-5 / 1e-4 all choose the same skip on every profile frame —
/// the min-event's escape side and the growth cap decide; the margin is
/// the one lever that moves, and it ships untrimmed.
const SA_PROBE_GRID: usize = 8;
const SA_PROBE_CAP: u32 = SEED_TABLE_CAP as u32;
const SA_LIN_TOL2: f64 = 1e-10;
const SA_MIN_SKIP: u32 = 8;
/// The margin the min-event keeps for the un-probed pixels between
/// probes: `(num, den)` of the skip. The 5% trim the pair used to carry
/// (19/20) measured as pure loss — the untrimmed skip 62 flips *fewer*
/// pixels than the trimmed 58 on the 1e-12 frame (0.184% vs 0.339%,
/// zero on the deep spirals) and renders faster on every spiral frame
/// (see `sa_resweep`) — so the shipped value trims nothing. The pair
/// stays: the margin is the re-sweep's shape, and it rides the
/// [`set_sa_margin`] override.
const SA_MARGIN: (u32, u32) = (20, 20);
/// The seed table's shallow growth cap. The probe grid samples 64 pixels;
/// thin filaments between samples can leave the linear regime long before
/// any probe does, and the flipped-pixel rate tracks the seed coefficient's
/// magnitude: measured on the deep spiral, flat at ~0.5% for
/// |B̂_s| ≤ 3·10⁵ and exploding past it (0.5% → 13% → 31% across
/// s = 61 → 69, |B̂| 2.6·10⁵ → 1.5·10⁶) as the composition amplifies the
/// dropped δ² terms. The skip is bounded by the last step whose
/// |B̂_n| stays under the cap — a bound on the coefficient, not on the
/// probes' luck. (Composition growth is monotone here; the scan stops at
/// the first crossing either way.)
///
/// Ladder-re-swept by `sa_resweep`'s second cut (2026-12-17, the
/// Phylliida depth-adaptive-margin item) — see [`sa_bmax`]: the cap binds
/// at every depth equally (skip 62 on all three spirals), but what
/// loosening buys is depth-class, so the shipped value is a function of
/// the frame's depth, not a constant.
const SA_BMAX: f64 = 5.0e5;
/// The frame's depth (decades from [`BASE_SCALE`]) at which the growth cap
/// steps up to [`SA_DEEP_BMAX`]. It sits in the band between the two
/// measured classes: the 1e-12 boundary frame (12 decades; probe-bound,
/// flips nonzero under any looser cap) and the 1e-18/1e-24 spirals
/// (cap-bound, zero flips at every skip the ladder reached). after-20's
/// notch frames sit at 12.6 — below, and skip 0 under every cell anyway.
const SA_ADAPTIVE_DEPTH: f64 = 15.0;
/// The deep frames' growth cap: the ladder's top rung, measured on
/// 1e-18/1e-24 — skip 76 (from 62), |B̂₇₆| = 8.05·10⁷, zero flips over
/// 153,720 true-walk samples, 99.9995–100% of full-res pixels identical
/// to the shipped cap's render, 1.09–1.13× min-of-51 at 720p.
const SA_DEEP_BMAX: f64 = 1.0e8;

/// The frame's growth cap — depth-adaptive because the ladder measured
/// the payoff of loosening varying with depth (the Phylliida/fractal
/// finding): the delta recurrence's scale relative to the reference
/// changes with the pixel offset's magnitude, and 8444aaa + the
/// `sa_resweep` ladder agree the cap binds at every depth (skip 62 on
/// all three spirals) — but at 12 decades the probe grid's own min-event
/// binds just below any reachable cap (skip 62 → 65, flips 0.18 → 0.3%),
/// while at 18+ the cap is the only constraint and the loose 1e8 walks
/// the seed to skip 76 with zero measured flips and a 1.09–1.13× win.
/// The frame's own `step` is the frame's depth number; [`set_sa_bmax`]
/// overrides it for the sweep.
fn sa_bmax(step: f64) -> f64 {
    if (BASE_SCALE / step).log10() >= SA_ADAPTIVE_DEPTH {
        SA_DEEP_BMAX
    } else {
        SA_BMAX
    }
}

/// The probe-grid half of [`sa_skip`]: walk the 8×8 grid, returning the
/// conservative minimum first-event step `best` and the reference's
/// `plain_end` trust limit. `lin_tol2` is the resolved linear-regime exit
/// tolerance.
fn sa_probe_best(
    reference: &ReferenceOrbitN,
    width: u32,
    height: u32,
    step: f64,
    max_iter: u32,
    lin_tol2: f64,
) -> (u32, u32) {
    // The probe walks the reference's own stored prefix: past the trust
    // limit (`plain_end`) the storage holds the previous frame's orbit.
    let plain_end = if reference.wild_from <= max_iter {
        reference.wild_from.saturating_sub(1)
    } else {
        max_iter
    };
    let cap = SA_PROBE_CAP.min(max_iter).min(plain_end);
    let (half_w, half_h) = (width as f64 * 0.5, height as f64 * 0.5);
    let row_stride = (height / SA_PROBE_GRID as u32).max(1);
    let col_stride = (width / SA_PROBE_GRID as u32).max(1);
    let mut best = u32::MAX;
    for r in 0..SA_PROBE_GRID {
        let row = (r as u32 * row_stride).min(height - 1);
        let dcy = -(row as f64 - half_h) * step;
        for c in 0..SA_PROBE_GRID {
            let col = (c as u32 * col_stride).min(width - 1);
            let dcx = (col as f64 - half_w) * step;
            // The probe's walk: the delta recurrence from δ = 0, stopping
            // at the first event. The event step *is* the skippable count:
            // an escape at `i` can't be seeded past `i`; a linear-regime
            // exit at `i+1` can't be seeded past `i+1`; neither by the
            // budget, `cap`.
            let mut dre = 0.0f64;
            let mut dzi = 0.0f64;
            let mut sk = cap;
            for i in 0..cap {
                let j = i as usize;
                let zr = reference.z_re(j) + dre;
                let zi = reference.z_im(j) + dzi;
                if zr * zr + zi * zi > BAIL_SQUARED {
                    sk = i;
                    break;
                }
                let rr2 = 2.0 * reference.z_re(j);
                let ri2 = 2.0 * reference.z_im(j);
                let ndre = rr2 * dre - ri2 * dzi + dre * dre - dzi * dzi + dcx;
                let ndzi = rr2 * dzi + ri2 * dre + (dre + dre) * dzi + dcy;
                dre = ndre;
                dzi = ndzi;
                if dre * dre + dzi * dzi > lin_tol2 {
                    sk = i + 1;
                    break;
                }
            }
            best = best.min(sk);
        }
    }
    (best, plain_end)
}

/// How many leading iterations a pixel seeded with `B̂_s·dc` can start
/// past, for this frame: the most conservative probe's first-event step
/// (see the constants), 0 when the frame can't pay. Only called for
/// non-direct, non-periodic frames — the seed composes through the
/// reference's trusted range, and periodic references retire their
/// interior mass through the ring buffer instead.
fn sa_skip(reference: &mut ReferenceOrbitN, width: u32, height: u32, step: f64, max_iter: u32) -> u32 {
    if width < SA_PROBE_GRID as u32 || height < SA_PROBE_GRID as u32 {
        return 0;
    }
    // The three re-sweep constants, read once per frame (the overrides the
    // setters install, or the defaults — see `sa_resweep`).
    let tol2_bits = SA_LIN_TOL2_OVERRIDE.load(Ordering::Relaxed);
    let lin_tol2 = if tol2_bits == u64::MAX {
        SA_LIN_TOL2
    } else {
        f64::from_bits(tol2_bits)
    };
    let margin_bits = SA_MARGIN_OVERRIDE.load(Ordering::Relaxed);
    let (mnum, mden) = if margin_bits == 0 {
        SA_MARGIN
    } else {
        ((margin_bits >> 32) as u32, (margin_bits & 0xFFFF_FFFF) as u32)
    };
    let bmax_bits = SA_BMAX_OVERRIDE.load(Ordering::Relaxed);
    let bmax = if bmax_bits == u64::MAX {
        sa_bmax(step)
    } else {
        f64::from_bits(bmax_bits)
    };
    let (best, plain_end) = sa_probe_best(reference, width, height, step, max_iter, lin_tol2);
    // Clamp below the trust limit (the seed composes through R_0..R_{s−1},
    // all trusted below `wild_from`), the budget, and the seed table's
    // growth cap (see [`SA_BMAX`]), then the margin. The result can only
    // fall as `bbound` falls (s = min(best, plain_end, bbound)·mnum/mden)
    // and the scan reads seed entries in ascending order, stopping at the
    // first |B̂|² > bmax²: entries past `limit = best.min(plain_end)` can
    // never lower min(best, plain_end, bbound), and a crossing past `limit`
    // leaves min = limit either way. If even the largest possible bbound
    // (limit) cannot reach SA_MIN_SKIP, return 0 before touching the seed
    // table. checked_mul keeps the early exit conservative under overrides
    // that would overflow the u32 formula's product.
    let limit = best.min(plain_end);
    if limit == 0 {
        return 0;
    }
    if let Some(prod) = limit.checked_mul(mnum) {
        if prod / mden < SA_MIN_SKIP {
            return 0;
        }
    }
    reference.ensure_seed(limit as usize);
    let mut bbound = 0u32;
    for n in 1..=limit {
        let (br, bi) = reference.seed(n as usize);
        if br * br + bi * bi > bmax * bmax {
            break;
        }
        bbound = n;
    }
    let s = best.min(plain_end).min(bbound) * mnum / mden;
    if s < SA_MIN_SKIP {
        return 0;
    }
    // The seed's absolute δ error (the dropped δ² terms) amplifies
    // chaotically over the *remaining* plain loop. Past ~128 remaining
    // steps it reaches O(1) and escape decisions flip wholesale —
    // measured on the depth-4.1 ladder view (wild 397, skip 12, seed
    // error 4e-6: 82% of pixels wrong with the seed, 99.93% exact
    // without). The verification net re-derives the flips, but at
    // ~7 µs/pixel it costs more than the seed saves on such frames:
    // the gate keeps the seed where it pays (remaining loop short),
    // and verification catches the residue at the boundary.
    if plain_end > s && plain_end - s > SA_REMAIN_MAX {
        return 0;
    }
    s
}

/// The longest plain loop a seeded pixel may still have to run after the
/// seed (see [`sa_skip`]'s remaining-loop gate).
const SA_REMAIN_MAX: u32 = 128;

/// One pixel via perturbation theory: `z_n = R_n + dz_n`, where `R` is the
/// shared reference orbit and `dz` the pixel's delta from the view center,
/// iterated in plain f64:
///
/// ```text
/// dz_{n+1} = 2·R_n·dz_n + dz_n² + dc
/// ```
///
/// The substitution is exact; the only error sources are f64 rounding and
/// the f64 truncation of `R` (~`|R|·2⁻⁵³` per step). `dc = (dcx, dcy)` is
/// the pixel's complex offset from the view center. Once the reference's
/// trust limit falls inside the iteration budget, the pixel crosses over
/// with one exact fixed-point step and finishes in [`shade_direct_from`].
///
/// Unlike v1, the crossover is not tested every iteration: the loop runs
/// `0..plain_end` with the full body (bail-out check, period probe, delta
/// step), and the crossover — when the trust limit is reachable — is the
/// tail after it. v1's `iter + 1 == wild` branch cost one compare per
/// iteration on every pixel; here the common path carries none.
///
/// When the reference orbit is periodic with period `p` (the view center
/// sits in the interior of the set), every pixel's orbit is tested against
/// its own history: a pixel that settles onto *any* cycle of the set obeys
/// `z_n ≈ z_{n−p}` (a fixed point satisfies every period), so the squared
/// gap is sampled once per period and, once it is both shrinking and below
/// [`PERIOD_TOL2`], the pixel is declared interior immediately instead of
/// burning the rest of the iteration budget. The gap shrinks by the cycle's
/// multiplier over each period, so genuine interior pixels trigger within a
/// few periods while escaping pixels — whose orbits pass the cycle once and
/// carry on — fail the shrink test and run it out.
///
/// `PERIODIC` selects that cycle-detection variant; only it instantiates
/// the ring buffer, so the common non-periodic path pays for neither.
#[allow(clippy::too_many_arguments)]
/// Exact pixel coordinate on the frame's fixed-point grid.
#[inline]
fn pixel_coord(
    center_re: &FxN,
    center_im: &FxN,
    frac: u32,
    xoff_px: f64,
    yoff_px: f64,
    step: f64,
) -> (FxN, FxN) {
    let ox = FxN::from_f64(xoff_px, frac).mul_f64(step);
    let oy = FxN::from_f64(yoff_px, frac).mul_f64(step);
    (center_re.add(&ox), center_im.add(&oy))
}

/// Scalar 8-pixel group fallback (non-SIMD architectures).
pub(crate) fn shade_group_scalar(
    ctx: &FrameCtx<'_>,
    col0: usize,
    row_off_px: f64,
    pre: u8,
    palette: &Palette,
    out: &mut [u32; 8],
) -> ([Outcome; 8], u8, u32) {
    let mut outcomes = [Outcome::Interior; 8];
    let mut survivors = 0u8;
    for lane in 0..8usize {
        if pre >> lane & 1 != 0 {
            out[lane] = palette.interior;
            continue;
        }
        let xoff = (col0 + lane) as f64 - ctx.half_w;
        let (color, outcome) = shade_perturbed(ctx, xoff, row_off_px, palette);
        out[lane] = color;
        outcomes[lane] = outcome;
        if matches!(outcome, Outcome::Interior) {
            survivors |= 1 << lane;
        }
    }
    (outcomes, survivors, 0)
}

/// Per-frame render context shared by the scalar and SIMD perturbed loops:
/// the reference orbit, the exact fixed-point grid for pixel reconstruction,
/// and the reference point's offset in pixel units from the view centre
/// (so per-pixel `dc = (pixel_offset − ref_offset) · step` is computed
/// directly and consistently on every path).
#[derive(Clone, Copy)]
pub(crate) struct FrameCtx<'a> {
    pub reference: &'a ReferenceOrbitN,
    pub center_re: &'a FxN,
    pub center_im: &'a FxN,
    pub step: f64,
    pub frac: u32,
    pub half_w: f64,
    pub half_h: f64,
    /// Reference point offset from the view centre in pixel units:
    /// `(ref_col − half_w, half_h − ref_row)`.
    pub ref_x_px: f64,
    pub ref_y_px: f64,
    pub max_iter: u32,
    /// Series-approximation seed: iterations skipped at the start of every
    /// non-periodic orbit, and the rigorous error constants at that skip.
    pub skip: u32,
    pub seed_re: f64,
    pub seed_im: f64,
    pub seed_bmag: f64,
    pub seed_berr: f64,
    pub seed_c2: f64,
    pub seed_rrepr: f64,
    /// Per-frame retirement/lock permission (measured interior-mass probe).
    pub retire: bool,
    /// Bench-only counter sink; `None` on the public/app path.
    pub diag: Option<&'a DiagCounters>,
}

impl<'a> FrameCtx<'a> {
    #[inline]
    pub fn dcx(&self, xoff_px: f64) -> f64 {
        (xoff_px - self.ref_x_px) * self.step
    }
    #[inline]
    pub fn dcy(&self, yoff_px: f64) -> f64 {
        (yoff_px - self.ref_y_px) * self.step
    }
    /// Exact pixel coordinate on the frame's fixed-point grid (used by the
    /// exact fallback and direct path so every path agrees on the grid).
    #[inline]
    pub fn pixel_coord(&self, xoff_px: f64, yoff_px: f64) -> (FxN, FxN) {
        let ox = FxN::from_f64(xoff_px, self.frac).mul_f64(self.step);
        let oy = FxN::from_f64(yoff_px, self.frac).mul_f64(self.step);
        (self.center_re.add(&ox), self.center_im.add(&oy))
    }
    /// Seed delta and its rigorous absolute error bound at step `self.skip`
    /// for a pixel with offset `(dcx, dcy)` from the reference point.
    #[inline]
    pub fn seed_at(&self, dcx: f64, dcy: f64) -> (f64, f64, f64) {
        const EPS: f64 = f64::EPSILON;
        if self.skip == 0 {
            return (0.0, 0.0, 0.0);
        }
        let sre = self.seed_re;
        let sim = self.seed_im;
        let dre = sre * dcx - sim * dcy;
        let dzi = sre * dcy + sim * dcx;
        let dc1 = dcx.abs() + dcy.abs();
        let dc_err = 2.0 * EPS * dc1;
        let _ = self.seed_rrepr;
        let e = self.seed_berr * dc1
            + self.seed_c2 * dc1 * dc1
            + (self.seed_bmag + self.seed_berr) * dc_err
            + 12.0 * EPS * self.seed_bmag * dc1;
        (dre, dzi, e)
    }

    /// Re-derive one pixel through the full-precision fixed-point path.
    #[inline]
    pub fn rederive(&self, xoff_px: f64, yoff_px: f64, palette: &Palette) -> u32 {
        if let Some(diag) = self.diag {
            diag.rederived.fetch_add(1, Ordering::Relaxed);
        }
        let (cx, cy) = self.pixel_coord(xoff_px, yoff_px);
        shade_rederive(&cx, &cy, self.max_iter, palette)
    }
}

/// The reference's last usable index when it escapes from the bailout disk:
/// indices `0..bail_from` are inside (or on) the disk and may be used; the
/// loop rebases before ever reading `bail_from`. `usize::MAX` for references
/// that stay inside the disk for the whole budget.
#[inline]
pub(crate) fn reference_force_last(reference: &ReferenceOrbitN) -> usize {
    if reference.bail_from == u32::MAX {
        usize::MAX
    } else {
        (reference.bail_from as usize).saturating_sub(1)
    }
}

/// Rigorous series-approximation seed setup for a frame. The probe grid's
/// requested skip (`base_requested`) is extended upward while the tracked
/// dropped-nonlinearity bound stays inside a small relative budget and the
/// prefix escape guard holds; `base_requested == 0` keeps the seed off (the
/// probe grid found no frame-wide linear prefix). Returns the chosen skip
/// and the scalar error constants at that skip.
#[allow(clippy::too_many_arguments)]
fn setup_seed(
    reference: &mut ReferenceOrbitN,
    base_requested: u32,
    max_iter: u32,
    dmax_l1: f64,
    allow_extend: bool,
) -> (u32, f64, f64, f64, f64, f64, f64) {
    const EPS: f64 = f64::EPSILON;
    const REL_Q_MAX: f64 = 1.0e-6;
    const BASE_REL_Q_MAX: f64 = 1.0e-6;
    if base_requested == 0 || reference.period.is_some() || dmax_l1 <= 0.0 || dmax_l1.is_nan() {
        return (0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    }
    let force_last = reference_force_last(reference);
    let mut limit = SEED_TABLE_CAP
        .min(max_iter as usize)
        .min(reference.stored_len().saturating_sub(1));
    if force_last != usize::MAX {
        limit = limit.min(force_last);
    }
    if limit == 0 {
        return (0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    }
    let base_eff = (base_requested as usize).min(limit);
    if !allow_extend {
        limit = base_eff;
    }
    reference.ensure_seed(limit);
    let mut berr = 0.0f64;
    let mut enl = 0.0f64;
    let mut best = (0u32, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let mut base_snap = None;
    for n in 0..=limit {
        let rmag = reference.zre[n].hypot(reference.zim[n]);
        let rerr = 0.5 * EPS * rmag;
        let (sre, sim) = reference.seed(n);
        let bmag = sre.hypot(sim);
        let lmax = (bmag + berr) * dmax_l1;
        if n > 0 && bmag > 0.0 {
            let rel_q = enl / (bmag * dmax_l1);
            let c2 = enl / (dmax_l1 * dmax_l1);
            let snap = (n as u32, sre, sim, bmag, berr, c2, EPS * rmag);
            if n == base_eff {
                base_snap = Some(snap);
            }
            if rel_q <= REL_Q_MAX {
                best = snap;
            }
        } else if n == 0 && base_eff == 0 {
            base_snap = Some(best);
        }
        if n == limit {
            break;
        }
        let zbound = rmag + rerr + lmax + enl;
        if allow_extend && (zbound.is_nan() || zbound >= 16.0) {
            break;
        }
        let b_upper = bmag + berr;
        let op_round = 8.0 * EPS * (2.0 * (rmag + rerr) * b_upper + 1.0);
        let berr_next = 2.0 * (rmag + rerr) * berr + 2.0 * rerr * b_upper + op_round;
        let rtrue = rmag + rerr;
        let enl_next = (2.0 * rtrue + 2.0 * lmax + enl) * enl + lmax * lmax;
        berr = berr_next;
        enl = enl_next;
    }
    if let Some(b) = base_snap {
        if !allow_extend {
            return b;
        }
        if b.0 > 0 && b.3 > 0.0 {
            let rel_q_base = b.5 * dmax_l1 / b.3;
            if rel_q_base > BASE_REL_Q_MAX {
                return b;
            }
        }
        if best.0 >= b.0 {
            return best;
        }
        return b;
    }
    best
}

/// The colour of a decisive escape, when the tracked error keeps it within
/// tolerance: the error is mapped through the palette's phase density and
/// must stay within ~8 LUT slots (under 2/255 per channel even under full
/// adaptive stretch). `None` when it cannot be trusted.
#[inline]
pub(crate) fn trusted_escape_color(palette: &Palette, iter: u32, m: f64, zabs: f64, ez: f64) -> Option<u32> {
    let zc = ez + 2.0 * f64::EPSILON * zabs;
    let allowed = (8.0 / palette.inv()) * zabs * std::f64::consts::LN_2 * zabs.ln();
    (zc <= allowed).then(|| palette.color(smooth_count(iter, m)))
}

/// Resolve a pixel the pixel loops could not decide — for the scalar and the
/// group path alike — re-deriving it exactly only when that is needed.
///
/// A seeded frame's marginal pixels are nearly always marginal because of
/// the series seed: its rigorous bound on the dropped δ² terms is a worst
/// case amplified over the whole remaining loop, far looser than the
/// pixel's own rounding. On frames where every orbit stays close to the
/// reference until it escapes (near a Misiurewicz point), that bound made
/// 5–8% of the frame "marginal", and each exact re-derivation costs about a
/// thousand times the iterations the seed saved — the seed was a 2× net
/// loss on such a frame. So the unseeded walk is tried first: the same
/// rigorous loop from step 0, a few hundred cheap steps. A decisive result
/// stands (it is exactly what an unseeded frame would have rendered); only a
/// pixel that is marginal unseeded as well reaches the exact path. An
/// unseeded frame goes straight there.
pub(crate) fn resolve_marginal(ctx: &FrameCtx<'_>, xoff_px: f64, yoff_px: f64, palette: &Palette) -> u32 {
    if let Some(diag) = ctx.diag {
        diag.marginal.fetch_add(1, Ordering::Relaxed);
    }
    if ctx.skip != 0 && !DISTANCE_ESTIMATE.load(Ordering::Relaxed) {
        if let Some(diag) = ctx.diag {
            diag.unseeded_retry.fetch_add(1, Ordering::Relaxed);
        }
        #[cfg(test)]
        UNSEEDED_RETRIES[0].fetch_add(1, Ordering::Relaxed);
        let (dcx, dcy) = (ctx.dcx(xoff_px), ctx.dcy(yoff_px));
        let resolved = match walk_delta::<true>(ctx.reference, dcx, dcy, 0.0, 0.0, 0.0, 0, ctx.max_iter) {
            Walk::Escaped { iter, m, zabs, ez } => trusted_escape_color(palette, iter, m, zabs, ez),
            Walk::Interior => Some(palette.interior),
            Walk::Marginal => None,
        };
        if let Some(color) = resolved {
            if let Some(diag) = ctx.diag {
                diag.unseeded_resolved.fetch_add(1, Ordering::Relaxed);
            }
            #[cfg(test)]
            UNSEEDED_RETRIES[1].fetch_add(1, Ordering::Relaxed);
            return color;
        }
    }
    ctx.rederive(xoff_px, yoff_px, palette)
}

/// One pixel via perturbation theory with Zhuoran rebasing and a tracked
/// absolute error bound. See the module-level notes / REWRITE.md.
///
/// The pixel's orbit is [`walk_delta`]: `z_n = R_k + d_n` against the
/// reference with rebasing, carrying an absolute error radius `e` on `d`
/// propagated with the exact complex derivative (`2|z|`) plus conservative
/// rounding injections. A decisive escape still has to pass the colour check
/// — the error mapped through the palette's phase density must stay within a
/// few LUT slots — and anything not decisive goes through
/// [`resolve_marginal`]; no frame-level proxy gates.
fn shade_perturbed(ctx: &FrameCtx<'_>, xoff_px: f64, yoff_px: f64, palette: &Palette) -> (u32, Outcome) {
    const EPS: f64 = f64::EPSILON;
    let reference = ctx.reference;
    let dcx = ctx.dcx(xoff_px);
    let dcy = ctx.dcy(yoff_px);
    let (dre, dzi, e) = ctx.seed_at(dcx, dcy);

    match walk_delta::<true>(reference, dcx, dcy, dre, dzi, e, ctx.skip, ctx.max_iter) {
        Walk::Escaped { iter, m, zabs, ez } => {
            if DISTANCE_ESTIMATE.load(Ordering::Relaxed) {
                // DE needs the derivative orbit, which only the exact path
                // carries; the margin only sorts the diagnostic outcome.
                let trusted = ez <= 0.01;
                let color = ctx.rederive(xoff_px, yoff_px, palette);
                return (color, if trusted { Outcome::Escaped } else { Outcome::FellBack });
            }
            if let Some(color) = trusted_escape_color(palette, iter, m, zabs, ez) {
                return (color, Outcome::Escaped);
            }
            (resolve_marginal(ctx, xoff_px, yoff_px, palette), Outcome::FellBack)
        }
        Walk::Interior => (palette.interior, Outcome::Interior),
        Walk::Marginal => (resolve_marginal(ctx, xoff_px, yoff_px, palette), Outcome::FellBack),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::palette::interior_color;
    use std::time::Instant;

    /// Restores every process-global render flag and the palette/cycle
    /// globals to their defaults when a test unwinds, so a failed assertion
    /// cannot leak state into a neighbouring test.
    struct TestGlobals;
    impl Drop for TestGlobals {
        fn drop(&mut self) {
            crate::palette::set_cycle_phase(0.0);
            crate::palette::reset_palette();
            set_adaptive_norm(true);
            set_sa_skip(true);
            set_bla(false);
            set_distance_estimate(false);
            set_analytic_interior(true);
            set_simd_groups(true);
            set_tail_f64(true);
        }
    }

    fn channels(p: u32) -> (u32, u32, u32) {
        ((p >> 16) & 0xFF, (p >> 8) & 0xFF, p & 0xFF)
    }

    fn max_channel_diff(a: u32, b: u32) -> u32 {
        (a >> 16 & 0xFF)
            .abs_diff(b >> 16 & 0xFF)
            .max((a >> 8 & 0xFF).abs_diff(b >> 8 & 0xFF))
            .max((a & 0xFF).abs_diff(b & 0xFF))
    }

    /// Fraction of pixels within 2 per RGB channel — the parity tolerance
    /// v1's tests use (REWRITE.md: ≥ 99.9%).
    fn near_fraction(a: &[u32], b: &[u32]) -> f64 {
        a.iter()
            .zip(b)
            .filter(|(&p, &q)| max_channel_diff(p, q) <= 2)
            .count() as f64
            / a.len() as f64
    }

    /// Write a u32 framebuffer (0x00RRGGBB) as a binary PPM. Diagnostic helper.
    fn write_ppm(path: &str, buf: &[u32], w: u32, h: u32) {
        let (w, h) = (w as usize, h as usize);
        let mut bytes = Vec::with_capacity(w * h * 3 + 64);
        bytes.extend_from_slice(format!("P6\n{w} {h}\n255\n").as_bytes());
        for &p in buf.iter().take(w * h) {
            bytes.extend_from_slice(&[(p >> 16) as u8, (p >> 8) as u8, p as u8]);
        }
        std::fs::write(path, bytes).unwrap();
    }

    /// Headless sample renderer — a diagnostic for the distance-estimation
    /// work: renders a depth ladder to PPMs (converted to PNG for viewing) so
    /// the current escape-time output can be inspected at each depth and the
    /// DE change has a before/after baseline. Probe only — no production
    /// changes. Run with
    /// `cargo test --release -- --ignored render_samples --nocapture`.
    #[test]
    #[ignore]
    fn render_samples() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (w, h) = (1280u32, 720u32);
        let mut buf = vec![0u32; (w * h) as usize];
        let dir = "/tmp/opencode";
        std::fs::create_dir_all(dir).unwrap();

        const SPIRAL: (f64, f64) = (-1.749_438_805_518_34, 6e-16);
        let samples: Vec<(&str, View)> = vec![
            ("initial", View::default()),
            ("spiral1e-9", View::new(SPIRAL.0, SPIRAL.1, 1e-9)),
            ("spiral1e-12", View::new(SPIRAL.0, SPIRAL.1, 1e-12)),
            ("spiral4e-13", View::new(SPIRAL.0, SPIRAL.1, 4e-13)), // depth 10, the adaptive gate
            ("spiral3e-15", View::new(SPIRAL.0, SPIRAL.1, 3.34e-15)), // ~1.2e12x, the reported band
            ("spiral1e-15", View::new(SPIRAL.0, SPIRAL.1, 1e-15)),
            ("spiral1e-18", View::new(SPIRAL.0, SPIRAL.1, 1e-18)),
            ("spiral1e-19", View::new(SPIRAL.0, SPIRAL.1, 1e-19)),
            ("spiral4e-20", View::new(SPIRAL.0, SPIRAL.1, 4e-20)),
            ("spiral1e-22", View::new(SPIRAL.0, SPIRAL.1, 1e-22)),
            ("spiral1e-24", View::new(SPIRAL.0, SPIRAL.1, 1e-24)),
        ];
        // The ladder twice: escape-time (DE off, the `zooman_` baseline) then
        // distance-estimation (DE on, `zooman_de_`), so the two can be
        // compared side by side. DE-on also routes the frame through the
        // scalar path (the group loops gate out on the flag) until SIMD DE
        // lands.
        for &(de, adp) in &[(false, false), (false, true), (true, false)] {
            set_distance_estimate(de);
            set_adaptive_norm(adp);
            let prefix = match (de, adp) {
                (false, false) => "zooman_",
                (false, true) => "zooman_ad_",
                _ => "zooman_de_",
            };
            for (label, v) in &samples {
                let t0 = Instant::now();
                render(v, w, h, &mut buf);
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                let colors: std::collections::HashSet<u32> = buf.iter().copied().collect();
                let path = format!("{dir}/{prefix}{label}.ppm");
                write_ppm(&path, &buf, w, h);
                println!(
                    "{prefix}{label:<12} depth {:>5.1}  max_iter {:>5}  {:>5} colors  {:>7.2} ms  -> {path}",
                    v.depth(),
                    v.max_iter(),
                    colors.len(),
                    ms
                );
            }
        }
        set_distance_estimate(false);
        set_adaptive_norm(false);

        // Diagnostic: the same deep frames through the direct (non-perturbed)
        // path. If direct recovers structure the perturbed render lost, the
        // collapse is a perturbation/trust-limit artifact; if direct is flat
        // too, it is inherent to the view or the colour mapping.
        let mut dbuf = vec![0u32; (w * h) as usize];
        for (label, v) in &[("spiral1e-18", 1e-18f64), ("spiral1e-24", 1e-24)] {
            let view = View::new(SPIRAL.0, SPIRAL.1, *v);
            render_direct(&view, w, h, &mut dbuf);
            let colors: std::collections::HashSet<u32> = dbuf.iter().copied().collect();
            let path = format!("{dir}/zooman_direct_{label}.ppm");
            write_ppm(&path, &dbuf, w, h);
            println!(
                "direct_{label:<8} depth {:>5.1}  max_iter {:>5}  {:>5} colors  -> {path}",
                view.depth(),
                view.max_iter(),
                colors.len()
            );
        }
    }

    /// The adaptive escape-range stretch engages only where it is needed:
    /// a frame whose escape counts genuinely span the ramp's natural scale
    /// renders bit-identically with the flag on or off, while a genuinely
    /// collapsed deep frame — every pixel escaping at the same iteration,
    /// |z| at escape matching to one part in a million (the 1e-24 spiral) —
    /// gains colours as the stretched window fills the ramp. Guards the
    /// "classic look untouched, deep collapse fixed" contract. (The stretch
    /// used to engage on frames like the 1e-18 spiral, whose window the
    /// stale sampler mis-measured as narrow; its real window is four and a
    /// half counts wide and it is correctly left alone.)
    #[test]
    fn adaptive_norm_stretches_deep_not_shallow() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (w, h) = (96u32, 96u32);
        let shallow = View::new(0.3221, 0.0493, crate::view::BASE_SCALE);
        let deep = View::new(-1.749_438_805_518_34, 6e-16, 1e-24);
        let n = (w * h) as usize;
        let mut a = vec![0u32; n];
        let mut b = vec![0u32; n];
        let mut c = vec![0u32; n];
        let mut d = vec![0u32; n];
        set_adaptive_norm(false);
        render(&shallow, w, h, &mut a);
        render(&deep, w, h, &mut b);
        set_adaptive_norm(true);
        render(&shallow, w, h, &mut c);
        render(&deep, w, h, &mut d);
        assert_eq!(a, c, "a shallow frame changed under the adaptive norm");
        assert_ne!(b, d, "a collapsed deep frame was unchanged under the adaptive norm");
        let colors = |buf: &[u32]| buf.iter().copied().collect::<std::collections::HashSet<u32>>().len();
        assert!(
            colors(&d) > colors(&b) * 4,
            "the stretch did not fill the ramp: {} -> {} colors",
            colors(&b),
            colors(&d)
        );
        // The collapsed frame's pixels are still the direct oracle's.
        let mut oracle = vec![0u32; n];
        render_direct(&deep, w, h, &mut oracle);
        assert_eq!(exact_fraction(&d, &oracle), 1.0, "the stretched deep frame left the oracle");
        set_adaptive_norm(true);
    }

    /// Reproduces the user-reported view (center -0.47496…, 0.61394…, scale
    /// 5.3267e-16, ~7.5e12x) and slight zoom steps around it, to characterise
    /// the reported distortion/wobble on zoom-in. Writes PPMs to /tmp/opencode.
    #[test]
    #[ignore]
    fn report_view_probe() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = "/tmp/opencode";
        std::fs::create_dir_all(dir).unwrap();
        let center = (-0.4173523165255606f64, 0.5846491716899038f64);
        let base = 4.0974893019030337e-16;
        let (w, h) = (1280u32, 720u32);
        let mut buf = vec![0u32; (w * h) as usize];
        for (tag, f) in [("base", 1.0f64), ("in0.9", 0.9), ("out1.1", 1.1)] {
            let view = View::new(center.0, center.1, base * f);
            render(&view, w, h, &mut buf);
            let colors: std::collections::HashSet<u32> = buf.iter().copied().collect();
            let path = format!("{dir}/rep3_{tag}.ppm");
            write_ppm(&path, &buf, w, h);
            println!("rep3_{tag:<6} depth {:>5.2}  {:>5} colors  -> {path}", view.depth(), colors.len());
        }
        // Oracle: the exact per-pixel path. If the black disc is genuine
        // interior it appears here too; if it vanishes, the perturbed path
        // misclassified it.
        let view0 = View::new(center.0, center.1, base);
        render_direct(&view0, w, h, &mut buf);
        write_ppm(&format!("{dir}/rep3_direct.ppm"), &buf, w, h);
        println!("rep3_direct written");
        // Bisect the misclassified disc: retirement (the SIMD interior lock)
        // off, then adaptive off, each rendered alone.
        crate::simd::set_retire(false);
        render(&view0, w, h, &mut buf);
        write_ppm(&format!("{dir}/rep3_noretire.ppm"), &buf, w, h);
        crate::simd::set_retire(true);
        set_adaptive_norm(false);
        render(&view0, w, h, &mut buf);
        write_ppm(&format!("{dir}/rep3_noadaptive.ppm"), &buf, w, h);
        set_adaptive_norm(true);
        set_bla(false);
        render(&view0, w, h, &mut buf);
        write_ppm(&format!("{dir}/rep3_nobla.ppm"), &buf, w, h);
        set_bla(true);
        set_sa_skip(false);
        render(&view0, w, h, &mut buf);
        write_ppm(&format!("{dir}/rep3_nosa.ppm"), &buf, w, h);
        set_sa_skip(true);
        println!("rep3_noretire / noadaptive / nobla / nosa written");
    }

    /// Blit-vs-full agreement at the user-reported deep depths (14.2 / 16.3),
    /// seed off and on (the app's pan path runs with the seed on). If the blit
    /// disagrees with a full render here, the drag-blit is the pan tear.
    #[test]
    #[ignore]
    fn blit_deep_probe() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use rayon::ThreadPoolBuilder;
        let pool = ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        let (w, h) = (256u32, 144u32);
        let views = [
            View::new(0.05124443919366991, 0.6556317306998138, 2.0331087593157741e-19),
            View::new(-0.6563080485262716, 0.4747912655206797, 2.2863407290644623e-17),
        ];
        for (vi, view) in views.iter().enumerate() {
            for (skip_on, bla_on) in [(false, false), (false, true), (true, false), (true, true)] {
                set_sa_skip(skip_on);
                set_bla(bla_on);
                let (dpx, dpy) = (7.0f64, -5.0f64);
                let mut panned = view.clone();
                panned.pan(dpx, dpy);
                let mut prev = vec![0u32; (w * h) as usize];
                let mut full = vec![0u32; (w * h) as usize];
                let mut blitted = vec![0u32; (w * h) as usize];
                let prev_meta = render(view, w, h, &mut prev);
                render(&panned, w, h, &mut full);
                let mut orbit = ReferenceOrbitN::new();
                render_blit_in(
                    &pool, &mut orbit, &panned, view.scale, w, h, &prev, prev_meta, dpx as i64, (-dpy) as i64,
                    &mut blitted,
                );
                println!(
                    "blit_deep view{vi} skip_on={skip_on:<5} bla_on={bla_on:<5} exact {:.4}%  near {:.4}%",
                    exact_fraction(&blitted, &full) * 100.0,
                    near_fraction(&blitted, &full) * 100.0,
                );
            }
        }
        set_sa_skip(true);
        set_bla(true);
    }

    /// Motion probe: render the reported ~6.7e10x depth (scale ~6e-14) at full
    /// and reduced resolutions to tell the two residual-crazy candidates apart
    /// — low-res motion aliasing (crazy only at reduced res) vs the adaptive
    /// stretch (crazy at both). Writes PPMs to /tmp/opencode.
    #[test]
    #[ignore]
    fn motion_probe() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = "/tmp/opencode";
        std::fs::create_dir_all(dir).unwrap();
        let view = View::new(-1.749_438_805_518_34, 6e-16, 6e-14);
        for (w, h) in [(1280u32, 720u32), (640, 360), (320, 180)] {
            let mut buf = vec![0u32; (w * h) as usize];
            render(&view, w, h, &mut buf);
            let colors: std::collections::HashSet<u32> = buf.iter().copied().collect();
            let path = format!("{dir}/motion_{w}.ppm");
            write_ppm(&path, &buf, w, h);
            println!("motion {w}x{h}: {} colors -> {path}", colors.len());
        }
    }

    /// A same-scale pan must not move the adaptive stretch: the cache is keyed
    /// on the exact scale, which a pan holds constant, so the colour mapping
    /// (and the drag-blit body) stays stable mid-pan instead of switching as
    /// the per-frame window estimate drifts with the view's content.
    #[test]
    fn adaptive_norm_is_deterministic() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        set_adaptive_norm(true);
        let (w, h) = (96u32, 96u32);
        let a = View::new(-1.749_438_805_518_34, 6e-16, 2.1e-14);
        let mut buf1 = vec![0u32; (w * h) as usize];
        let mut buf2 = vec![0u32; (w * h) as usize];
        render(&a, w, h, &mut buf1);
        // Render an unrelated view in between: no cross-frame state may leak.
        let mut other = vec![0u32; (w * h) as usize];
        render(&View::new(-0.6, 0.0, 1e-18), w, h, &mut other);
        render(&a, w, h, &mut buf2);
        assert_eq!(buf1, buf2, "adaptive mapping must be a pure function of the view");
    }

    #[test]
    fn interior_renders_dark() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // -0.95 sits inside the period-2 bulb; a small view around it is all interior.
        let view = View::new(-0.95, 0.0, crate::view::BASE_SCALE);
        let mut out = vec![0u32; 64 * 64];
        render(&view, 64, 64, &mut out);
        for &p in &out {
            let (r, g, b) = channels(p);
            assert!(r < 24 && g < 24 && b < 24, "pixel {:08x} not dark", p);
        }
    }

    #[test]
    fn deep_interior_zoom_is_all_interior() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // Center of the period-2 bulb, 11 decades down: every pixel is in
        // the interior, and period detection must shade them as interior —
        // identically to the direct render, which burns the full budget.
        let view = View::new(-1.0, 0.0, 1e-15);
        let mut a = vec![0u32; 64 * 64];
        let mut b = vec![0u32; 64 * 64];
        render(&view, 64, 64, &mut a);
        render_direct(&view, 64, 64, &mut b);
        assert_eq!(a, b, "perturbed and direct disagree inside the bulb");
        let interior = interior_color(view.depth());
        assert!(a.iter().all(|&p| p == interior), "not all interior");
    }

    #[test]
    fn exterior_renders_gradient() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // A point on the main-cardioid boundary: escape counts vary widely
        // across the frame, so the smooth gradient must show many colors.
        let view = View::new(0.3221, 0.0493, crate::view::BASE_SCALE);
        let mut out = vec![0u32; 64 * 64];
        render(&view, 64, 64, &mut out);
        let distinct: std::collections::HashSet<u32> = out.iter().copied().collect();
        assert!(distinct.len() >= 8, "only {} distinct colors", distinct.len());
        let brightest = out
            .iter()
            .map(|&p| channels(p).2.max(channels(p).0).max(channels(p).1))
            .max()
            .unwrap();
        assert!(brightest >= 64, "brightest channel = {}", brightest);
    }

    #[test]
    fn deep_zoom_still_resolves_structure() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // The "triple spiral" target near (-1.7494, 0), zoomed 12 orders of
        // magnitude in — fixed-point coordinates keep the filaments distinct.
        let v = View::new(-1.749_438_805_518_34, 6e-16, 1e-12);
        let mut out = vec![0u32; 32 * 32];
        render(&v, 32, 32, &mut out);
        let distinct: std::collections::HashSet<u32> = out.iter().copied().collect();
        assert!(distinct.len() >= 50, "deep frame collapsed to {} colors", distinct.len());
    }

    #[test]
    fn perturbed_matches_direct() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // The f64 delta loop must reproduce the direct fixed-point image:
        // smooth escape counts agree, so only a hairline of pixels right at
        // palette-band boundaries or the escape threshold may differ. The
        // series-approximation seed is pinned off: it is a render-level
        // approximation of its own (see `sa_seed_matches_unseeded`), and
        // this test checks the mechanism underneath it.
        set_sa_skip(false);
        let views = [
            // Boundary view with rich structure at a shallow scale.
            View::new(0.3221, 0.0493, crate::view::BASE_SCALE),
            // Deep triple-spiral target, 12 orders of magnitude down.
            View::new(-1.749_438_805_518_34, 6e-16, 1e-12),
        ];
        for view in views {
            let mut a = vec![0u32; 96 * 96];
            let mut b = vec![0u32; 96 * 96];
            render(&view, 96, 96, &mut a);
            render_direct(&view, 96, 96, &mut b);
            let frac = near_fraction(&a, &b);
            assert!(
                frac > 0.999,
                "scale {}: only {:.4}% of pixels match the direct render",
                view.scale,
                frac * 100.0
            );
        }
        set_sa_skip(true);
    }

    /// BLA against the un-tabled render: the group loops' jumps are a
    /// render-level approximation of their own (the seed's kind), so the
    /// contract started as the SA seed's shape — ≥ 95% exact, ≥ 99% near
    /// at 2/channel — and tightened to what the guard delivers at the
    /// shipping ε: 100% exact on every frame but the 1e-18 spiral, whose
    /// looser-ε blocks drift 0.9% of pixels' shades by ≤ 2/channel
    /// (99.08% exact, 100% near at 96²). The after-20 and cardioid
    /// frames are the no-op columns: their δmax rides above
    /// `BLA_DMAX_MAX`, the table never gets built, and the renders must
    /// be *bit-identical* — BLA-off is today's path, and a gated frame's
    /// loop must not so much as reorder.
    #[test]
    fn bla_matches_unbla() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // BLA's looser-ε drift is a ≤2/channel shade wobble; the adaptive
        // stretch (large `inv` on a narrow escape window) amplifies it into
        // visible slot jumps, so this test pins adaptive off to isolate the
        // jumps' own effect on the shipping absolute mapping.
        set_adaptive_norm(false);
        let mut after20 = View::default();
        for _ in 0..20 {
            after20.zoom_at(1.0 / 1.3, 353.0, 360.0, 1280, 720);
        }
        let frames: [(&str, View, u32, u32); 5] = [
            ("spiral 1e-24", View::new(-1.749_438_805_518_34, 6e-16, 1e-24), 96, 96),
            ("spiral 1e-18", View::new(-1.749_438_805_518_34, 6e-16, 1e-18), 96, 96),
            ("spiral 1e-12", View::new(-1.749_438_805_518_34, 6e-16, 1e-12), 96, 96),
            ("after 20 notches", after20, 128, 128),
            ("cardioid boundary", View::new(0.3221, 0.0493, crate::view::BASE_SCALE), 96, 96),
        ];
        for (label, view, w, h) in frames {
            let mut a = vec![0u32; (w * h) as usize];
            let mut b = vec![0u32; (w * h) as usize];
            set_bla(false);
            render(&view, w, h, &mut a);
            set_bla(true);
            render(&view, w, h, &mut b);
            let exact = (0..a.len()).filter(|&i| a[i] == b[i]).count() as f64 / a.len() as f64;
            let near = near_fraction(&a, &b);
            println!(
                "BLA parity {label:<18} {w}x{h}: exact {ex:.4}%  near {ne:.4}%",
                ex = exact * 100.0, ne = near * 100.0,
            );
            set_bla(true);
            assert!(exact > 0.98, "{label}: only {:.4}% exact", exact * 100.0);
            assert!(near > 0.999, "{label}: only {:.4}% near", near * 100.0);
        }
        set_adaptive_norm(true);
    }

    /// The series-approximation seed against the unseeded render: the seed
    /// is a linear composition, and boundary pixels whose true delta left
    /// the regime before the skip see a delta off by the accumulated δ²
    /// terms — their escape step flips by one and the color moves. The
    /// guard's budget bounds the flips: ≥ 95% of pixels exact, ≥ 99%
    /// within 2/channel (measured on the deep spiral: 96.3% / 99.3%).
    #[test]
    fn sa_seed_matches_unseeded() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let view = View::new(-1.749_438_805_518_34, 6e-16, 1e-12);
        let (w, h) = (96u32, 96u32);
        let mut a = vec![0u32; (w * h) as usize];
        let mut b = vec![0u32; (w * h) as usize];
        set_sa_skip(false);
        render(&view, w, h, &mut a);
        set_sa_skip(true);
        render(&view, w, h, &mut b);
        set_sa_skip(true);
        let exact = (0..a.len())
            .filter(|&i| a[i] == b[i])
            .count() as f64
            / a.len() as f64;
        let near = near_fraction(&a, &b);
        assert!(exact > 0.95, "only {:.4}% of pixels exact", exact * 100.0);
        assert!(near > 0.99, "only {:.4}% of pixels near", near * 100.0);
    }

    #[test]
    fn lazy_seed_work_is_skipped_for_sa_off_periodic_and_direct() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _globals = TestGlobals;
        use rayon::ThreadPoolBuilder;
        let pool = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let (w, h) = (24u32, 24u32);
        let mut orbit = ReferenceOrbitN::new();
        let mut buf = vec![0u32; (w * h) as usize];
        let deep = View::new(-1.749_438_805_518_34, 6e-16, 1e-12);

        // SA off on a non-periodic deep frame: no seed table.
        set_sa_skip(false);
        render_extents_in(&pool, &mut orbit, &deep, deep.scale, w, h, &mut buf);
        assert!(orbit.period.is_none());
        assert_eq!(orbit.seed_len(), 0, "SA-off orbit built a seed table");

        // SA on but a periodic reference: seed table skipped.
        set_sa_skip(true);
        let periodic = View::default();
        render_extents_in(&pool, &mut orbit, &periodic, periodic.scale, w, h, &mut buf);
        assert!(orbit.period.is_some(), "default view must truncate to a cycle");
        assert_eq!(orbit.seed_len(), 0, "periodic orbit built a seed table");

        // Direct path (step below F64_DELTA_FLOOR): no seed table. A shallow
        // escaping view keeps the 8x8 fixed-point direct pixels cheap.
        let direct_view = View::new(0.5, 0.0, BASE_SCALE);
        let mut small = vec![0u32; 8 * 8];
        render_extents_in(&pool, &mut orbit, &direct_view, 1e-306, 8, 8, &mut small);
        assert_eq!(orbit.seed_len(), 0, "direct frame built a seed table");

        // A normal SA-on non-periodic frame fills a capped lazy table.
        render_extents_in(&pool, &mut orbit, &deep, deep.scale, w, h, &mut buf);
        let len = orbit.seed_len();
        assert!(len > 0, "SA frame did not fill the seed table");
        assert!(len <= SEED_TABLE_CAP + 1, "seed table exceeded the cap: {len}");
    }

    /// Test-only reconstruction of the old unbounded `sa_skip` decision
    /// path: full `1..=plain_end` `|B̂|` scan via an independent recurrence
    /// over the stored orbit, then the same clamped/margin/remain formula.
    fn sa_skip_full_reference(
        reference: &ReferenceOrbitN,
        width: u32,
        height: u32,
        step: f64,
        max_iter: u32,
        lin_tol2: f64,
        bmax: f64,
        margin: (u32, u32),
    ) -> u32 {
        let (best, plain_end) =
            sa_probe_best(reference, width, height, step, max_iter, lin_tol2);
        let mut bbound = 0u32;
        let mut br = 0.0f64;
        let mut bi = 0.0f64;
        for n in 1..=plain_end {
            let rr2 = 2.0 * reference.zre[(n - 1) as usize];
            let ri2 = 2.0 * reference.zim[(n - 1) as usize];
            let nr = rr2 * br - ri2 * bi + 1.0;
            let ni = rr2 * bi + ri2 * br;
            br = nr;
            bi = ni;
            if br * br + bi * bi > bmax * bmax {
                break;
            }
            bbound = n;
        }
        let (mnum, mden) = margin;
        let s = best.min(plain_end).min(bbound) * mnum / mden;
        if s < SA_MIN_SKIP {
            return 0;
        }
        if plain_end > s && plain_end - s > SA_REMAIN_MAX {
            return 0;
        }
        s
    }

    #[test]
    fn sa_skip_bounded_scan_matches_full_scan_under_pinned_overrides() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _globals = TestGlobals;
        let mut after20 = View::default();
        for _ in 0..20 {
            after20.zoom_at(1.0 / 1.3, 353.0, 360.0, 1280, 720);
        }
        let views = [
            View::new(-1.749_438_805_518_34, 6e-16, 1e-12),
            View::new(-1.749_438_805_518_34, 6e-16, 1e-18),
            View::new(-1.749_438_805_518_34, 6e-16, 1e-24),
            View::new(0.3221, 0.0493, BASE_SCALE),
            after20,
        ];
        let cells: [(Option<f64>, Option<(u32, u32)>, Option<f64>); 11] = [
            (None, None, None),
            (Some(SA_BMAX), None, None),
            (Some(SA_DEEP_BMAX), None, None),
            (Some(0.5), None, None),
            (Some(1.0e3), None, None),
            (None, Some(SA_MARGIN), None),
            (None, Some((19, 20)), None),
            (None, Some((10, 20)), None),
            (None, Some((1, 20)), None),
            (None, None, Some(1.0e-6)),
            (None, None, Some(1.0e-14)),
        ];
        let (w, h) = (96u32, 96u32);
        for view in &views {
            let max_iter = view.max_iter();
            let mut orbit = ReferenceOrbitN::new();
            orbit.build_into(
                &view.center_re,
                &view.center_im,
                max_iter,
                frac_for_scale(view.scale),
            );
            for &(bmax_ov, margin_ov, tol_ov) in &cells {
                set_sa_bmax(bmax_ov);
                set_sa_margin(margin_ov);
                set_sa_lin_tol2(tol_ov);
                let got = sa_skip(&mut orbit, w, h, view.scale, max_iter);
                set_sa_bmax(None);
                set_sa_margin(None);
                set_sa_lin_tol2(None);
                let bmax = bmax_ov.unwrap_or_else(|| sa_bmax(view.scale));
                let margin = margin_ov.unwrap_or(SA_MARGIN);
                let tol = tol_ov.unwrap_or(SA_LIN_TOL2);
                let want = sa_skip_full_reference(
                    &orbit, w, h, view.scale, max_iter, tol, bmax, margin,
                );
                assert_eq!(
                    got, want,
                    "bounded sa_skip drifted at scale {} bmax {:?} margin {:?} tol {:?}",
                    view.scale, bmax_ov, margin_ov, tol_ov,
                );
            }
            set_sa_bmax(None);
            set_sa_margin(None);
            set_sa_lin_tol2(None);
        }
    }

    #[test]
    fn sa_skip_pinned_overrides_and_cap_behaviour() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _globals = TestGlobals;
        let (w, h) = (1280u32, 720u32);
        let mut buf = vec![0u32; (w * h) as usize];
        // Default full-size rendered skips from the committed baseline
        // manifest (the probe's requested skip after setup_seed's extension).
        for (v, want) in [
            (View::new(-1.749_438_805_518_34, 6e-16, 1e-12), 56u32),
            (View::new(-1.749_438_805_518_34, 6e-16, 1e-18), 79u32),
            (View::new(-1.749_438_805_518_34, 6e-16, 1e-24), 149u32),
        ] {
            let meta = render(&v, w, h, &mut buf);
            assert_eq!(meta.seed_skip, want, "pinned default skip drifted at scale {}", v.scale);
            let mut orbit = ReferenceOrbitN::new();
            orbit.build_into(&v.center_re, &v.center_im, v.max_iter(), frac_for_scale(v.scale));
            let probe_skip = sa_skip(&mut orbit, w, h, v.scale, v.max_iter());
            assert!(probe_skip > 0 && probe_skip <= want, "probe skip {probe_skip} outside (0, {want}]");
            assert!(orbit.seed_len() <= SEED_TABLE_CAP + 1);
        }

        // Pinned growth-cap override: a tiny cap crosses at n=1 and floors
        // out to skip 0; the lazy seed table carries no values past the cap.
        let v = View::new(-1.749_438_805_518_34, 6e-16, 1e-18);
        let mut orbit = ReferenceOrbitN::new();
        orbit.build_into(&v.center_re, &v.center_im, v.max_iter(), frac_for_scale(v.scale));
        set_sa_bmax(Some(0.5));
        let skip = sa_skip(&mut orbit, w, h, v.scale, v.max_iter());
        set_sa_bmax(None);
        assert_eq!(skip, 0, "bmax override did not floor the skip to 0");

        // Pinned SA_OVERRIDE render path: the forced skip reaches RenderMeta
        // and the seed setup uses the forced value (clamped below trust).
        set_sa_override(Some(37));
        let mut small = vec![0u32; 32 * 32];
        let meta = render(&v, 32, 32, &mut small);
        assert_eq!(meta.seed_skip, 37, "SA_OVERRIDE=37 did not reach RenderMeta");
        set_sa_override(Some(0));
        let meta0 = render(&v, 32, 32, &mut small);
        assert_eq!(meta0.seed_skip, 0, "SA_OVERRIDE=0 did not disable the seed");
        set_sa_override(None);
    }

    /// The depth-adaptive growth cap: the default cap for a frame must be
    /// the ladder's winner for its depth class — the shipped 5e5 below
    /// [`SA_ADAPTIVE_DEPTH`], 1e8 at or above — on one frame from each
    /// class. The assertion is default-equals-pinned-override (not a raw
    /// skip value), so it pins the adaptation, not the probe's luck.
    #[test]
    fn sa_bmax_adapts_with_depth() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        for (v, want) in [
            // 12 decades: probe-bound class — the shipped shallow cap.
            (View::new(-1.749_438_805_518_34, 6e-16, 1e-12), SA_BMAX),
            // 18 decades: cap-bound class — the ladder's deep winner.
            (View::new(-1.749_438_805_518_34, 6e-16, 1e-18), SA_DEEP_BMAX),
        ] {
            let mut orbit = ReferenceOrbitN::new();
            orbit.build_into(&v.center_re, &v.center_im, v.max_iter(), frac_for_scale(v.scale));
            let (w, h) = (96u32, 96u32);
            set_sa_bmax(None);
            let auto = sa_skip(&mut orbit, w, h, v.scale, v.max_iter());
            set_sa_bmax(Some(want));
            let pinned = sa_skip(&mut orbit, w, h, v.scale, v.max_iter());
            set_sa_bmax(None);
            assert_eq!(
                auto, pinned,
                "scale {}: the default cap ({}) is not the class's winner ({})",
                v.scale,
                sa_bmax(v.scale),
                want,
            );
            // And the deep frame really did move: the cap is the binding
            // constraint there (8444aaa + the ladder), so the two classes'
            // skips must differ.
            if want == SA_DEEP_BMAX {
                assert!(pinned > 62, "deep frame skipped only {pinned} — the cap isn't binding");
            }
        }
    }

    /// The BLA drift gate ([`BLA_PLAIN_EPS_MAX`]): the frame's effective ε
    /// steps to 2⁻²⁴ past the threshold — on one frame from each measured
    /// class (the 1e-18 spiral at plain_end 154, the notch frame past depth
    /// 42 at plain_end 2673). The default-equals-pinned-override shape of
    /// [`sa_bmax_adapts_with_depth`], plus the step's min semantics: a
    /// probe-forced ε tighter than the step survives it, a looser one
    /// doesn't loosen it back — and on the win class the override rides
    /// through untouched, in both directions (the probes' columns render
    /// there).
    #[test]
    fn bla_eps_adapts_with_plain_end() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // The drift class's frame: the notch view past depth 42
        // (wobble_probe's construction) — the non-wild center orbit,
        // plain_end = the full budget.
        let mut notch = View::default();
        while notch.depth() < 42.0 {
            notch.zoom_at(1.0 / 1.3, 353.0, 360.0, 1280, 720);
        }
        for (v, want) in [
            // 15 decades, wild center: plain_end 154 — ε in effect today.
            (View::new(-1.749_438_805_518_34, 6e-16, 1e-18), 1e-2),
            // 42 decades, non-wild center: plain_end 2673 — the step's ε.
            (notch, 2f64.powi(-24)),
        ] {
            let mut orbit = ReferenceOrbitN::new();
            orbit.build_into(&v.center_re, &v.center_im, v.max_iter(), frac_for_scale(v.scale));
            let plain_end = if orbit.wild_from <= v.max_iter() {
                orbit.wild_from.saturating_sub(1)
            } else {
                v.max_iter()
            };
            // The frame sits in its class — the threshold spans the empty
            // band between the two measured plain_ends.
            if want == 1e-2 {
                assert!(
                    plain_end <= BLA_PLAIN_EPS_MAX,
                    "spiral's plain_end {plain_end} is past the gate — the win class moved",
                );
            } else {
                assert!(
                    plain_end > BLA_PLAIN_EPS_MAX,
                    "notch's plain_end {plain_end} is under the gate — the drift class moved",
                );
            }
            set_bla_eps(None);
            let auto = bla_eps_for(plain_end);
            set_bla_eps(Some(want));
            let pinned = bla_eps_for(plain_end);
            set_bla_eps(None);
            assert_eq!(
                auto, pinned,
                "plain_end {plain_end}: the default ({auto}) is not the class's winner ({want})",
            );
            // The step's min semantics at the frame's plain_end.
            set_bla_eps(Some(2f64.powi(-25)));
            if plain_end > BLA_PLAIN_EPS_MAX {
                // Past the gate: the tighter override survives the step.
                assert_eq!(
                    bla_eps_for(plain_end),
                    2f64.powi(-25),
                    "plain_end {plain_end}: a probe-forced 2⁻²⁵ didn't survive the step",
                );
                set_bla_eps(Some(1e-1));
                assert_eq!(
                    bla_eps_for(plain_end),
                    2f64.powi(-24),
                    "plain_end {plain_end}: a looser override loosened the step back",
                );
            } else {
                // At or under the gate: the override rides through — both
                // directions, the probes' columns render there.
                assert_eq!(bla_eps_for(plain_end), 2f64.powi(-25), "plain_end {plain_end}: the tighter override didn't ride through");
                set_bla_eps(Some(1e-1));
                assert_eq!(bla_eps_for(plain_end), 1e-1, "plain_end {plain_end}: the override didn't ride through");
            }
            set_bla_eps(None);
        }
    }

    /// The f64 crossover march against the fixed-point one: straggler
    /// colors must come out identical — the marches differ only by the
    /// 2^-53-per-step rounding of z and c, and parabolic-boundary orbits
    /// (what stragglers are) amplify it by ~nothing over the budget.
    /// Measured at 720p: 100.0000% exact.
    #[test]
    fn tail_f64_matches_fxn() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let view = View::new(-1.749_438_805_518_34, 6e-16, 1e-12);
        let (w, h) = (128u32, 128u32);
        let mut a = vec![0u32; (w * h) as usize];
        let mut b = vec![0u32; (w * h) as usize];
        set_tail_f64(false);
        render(&view, w, h, &mut a);
        set_tail_f64(true);
        render(&view, w, h, &mut b);
        set_tail_f64(true);
        let frac = near_fraction(&a, &b);
        assert!(
            frac > 0.999,
            "the f64 march matched the fixed-point one on only {:.4}%",
            frac * 100.0
        );
    }

    /// Per-lane cycle retirement against the unretired render: the only
    /// possible change is an escaping lane false-locking and shading
    /// interior, and `retire_probe`'s ladder measured none at any rung
    /// (zero over 77k samples × 3 frames × 5 tolerances to 1e-8; the 720p
    /// retire on/off comparison in `sa_debug` is exact). The after-20
    /// view carries the interior mass (28.5% interior, non-periodic
    /// reference — the only class retirement runs on); the deep spiral
    /// guards a frame where it runs but the interior is empty.
    #[test]
    fn retire_matches_unretired() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (w, h) = (128u32, 128u32);
        let mut after20 = View::default();
        for _ in 0..20 {
            after20.zoom_at(1.0 / 1.3, 353.0, 360.0, 1280, 720);
        }
        let views = [
            after20,
            View::new(-1.749_438_805_518_34, 6e-16, 1e-12),
        ];
        for view in views {
            let mut a = vec![0u32; (w * h) as usize];
            let mut b = vec![0u32; (w * h) as usize];
            crate::simd::set_retire(false);
            render(&view, w, h, &mut a);
            crate::simd::set_retire(true);
            render(&view, w, h, &mut b);
            crate::simd::set_retire(true);
            let exact = (0..a.len())
                .filter(|&i| a[i] == b[i])
                .count() as f64
                / a.len() as f64;
            let frac = near_fraction(&a, &b);
            assert!(
                exact > 0.99,
                "scale {}: only {:.4}% of pixels exact",
                view.scale,
                exact * 100.0
            );
            assert!(
                frac > 0.999,
                "scale {}: only {:.4}% of pixels near",
                view.scale,
                frac * 100.0
            );
        }
    }

    #[test]
    fn wild_center_crossover_matches_direct() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // A centre in the exterior: the reference orbit goes wild early, so
        // the interior pixels the frame still covers outlive the trust limit
        // and must cross over into the direct tail (the hoisted `iter + 1 ==
        // wild` branch) and land on the direct render's colors.
        let view = View::new(-0.9, 0.3, crate::view::BASE_SCALE);
        let mut a = vec![0u32; 96 * 96];
        let mut b = vec![0u32; 96 * 96];
        render(&view, 96, 96, &mut a);
        render_direct(&view, 96, 96, &mut b);
        let (_, _, fb) = perturbation_stats();
        assert!(fb > 0, "no pixel fell back to the direct tail");
        let frac = near_fraction(&a, &b);
        assert!(frac > 0.999, "only {:.4}% of pixels match the direct render", frac * 100.0);
    }

    #[test]
    fn in_interior_matches_full_path_on_grid() {
        // Known points, per region: the cardioid's fat middle, its right
        // lobe, the period-2 bulb, and clear exterior points — including one
        // exactly on the cardioid boundary, which the strict `<` excludes.
        let inside = [
            (0.0, 0.0),    // cardioid, deep
            (-0.6, 0.0),   // cardioid, left of the cusp
            (-0.2, 0.1),   // cardioid, upper middle
            (0.24, 0.0),   // cardioid, near the cusp
            (-1.0, 0.0),   // period-2 bulb, centre
            (-0.95, 0.0),  // period-2 bulb, inside
            (-1.05, 0.05), // period-2 bulb, off-axis
            (-1.2, 0.0),   // period-2 bulb, left edge region
        ];
        for &(x, y) in &inside {
            assert!(in_interior(x, y), "({x}, {y}) should be interior");
        }
        let outside = [
            (0.4, 0.0),    // right of the cardioid
            (0.0, 1.0),    // above the cardioid's top (~0.65)
            (-1.5, 0.5),   // left of the bulb, below the cardioid
            (-0.7, 0.35),  // seahorse valley, in neither component
            (0.25, 0.5),   // exactly on the cardioid: q(q+x−¼) = y²/4
        ];
        for &(x, y) in &outside {
            assert!(!in_interior(x, y), "({x}, {y}) should be exterior");
        }

        // Every classified-interior grid point must also render interior
        // through the full fixed-point path — the pre-classification may
        // never outrun the orbit it replaces.
        let frac = frac_for_scale(crate::view::BASE_SCALE);
        let max_iter = View::default().max_iter();
        let palette = Palette::build(0.0);
        let mut n_inside = 0usize;
        let mut y = -1.3f64;
        while y <= 1.3 {
            let mut x = -2.05f64;
            while x <= 0.8 {
                if in_interior(x, y) {
                    n_inside += 1;
                    let cx = FxN::from_f64(x, frac);
                    let cy = FxN::from_f64(y, frac);
                    assert_eq!(
                        shade(&cx, &cy, max_iter, &palette),
                        palette.interior,
                        "({x:.3}, {y:.3}) classified interior but the full path escaped"
                    );
                }
                x += 0.02;
            }
            y += 0.02;
        }
        assert!(n_inside > 1000, "only {n_inside} grid points classified interior");
    }

    #[test]
    fn preclassify_flag_is_output_invariant() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // Pre-classification replaces orbits with `palette.interior` only
        // for pixels the full path could only shade interior anyway, so the
        // flag must change nothing on screen — on an interior-heavy frame
        // and on a mixed cardioid-boundary frame.
        let views = [
            // Whole view sits inside the period-2 bulb.
            View::new(-0.95, 0.0, crate::view::BASE_SCALE),
            // Centre inside the cardioid, rich exterior structure around.
            View::new(0.3221, 0.0493, crate::view::BASE_SCALE),
        ];
        for view in views {
            let mut off = vec![0u32; 96 * 96];
            let mut on = vec![0u32; 96 * 96];
            set_analytic_interior(false);
            render(&view, 96, 96, &mut off);
            set_analytic_interior(true);
            render(&view, 96, 96, &mut on);
            assert_eq!(
                off, on,
                "pre-classification changed the render at scale {}",
                view.scale
            );
        }
    }

    /// Step-4 benchmark: a shallow interior-heavy frame at BASE_SCALE around
    /// -0.95, pre-classification off (step-3 behaviour) vs on. Run with
    /// `cargo test --release -- --ignored preclassify --nocapture`.
    #[test]
    #[ignore]
    fn preclassify_benchmark() {
        let view = View::new(-0.95, 0.0, crate::view::BASE_SCALE);
        let (w, h) = (256u32, 256u32);
        let reps = 20;
        let mut out = vec![0u32; (w * h) as usize];

        set_analytic_interior(false);
        let t0 = Instant::now();
        for _ in 0..reps {
            render(&view, w, h, &mut out);
        }
        let off = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;

        set_analytic_interior(true);
        let t0 = Instant::now();
        for _ in 0..reps {
            render(&view, w, h, &mut out);
        }
        let on = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;

        println!(
            "shallow interior frame {}x{} (max_iter {}): off {:.3} ms vs on {:.3} ms ({:.1}% faster)",
            w,
            h,
            view.max_iter(),
            off,
            on,
            (off - on) / off * 100.0,
        );
    }


    /// Interior-lock probe: can the group loop's in-loop cycle test retire
    /// interior lanes on a **non-periodic** reference? The after-20-notches
    /// frame is 28.5% interior with `period = None` — the reference-period
    /// lock test never runs there, so every interior lane pays the full
    /// budget. This walks strided pixels' delta orbits under the group
    /// loop's exact shipped rule: sample every 6 steps, retire on
    /// `gap < tol && gap < previous sample's gap` (a cycle whose period
    /// divides 6 has zero gap at that distance). The first calibration ran
    /// the per-p ring version instead — same firing distribution's story:
    /// p = 3 dominated (99.7% of after-20's fires), which is what the
    /// stride-6 rule keeps.
    ///
    /// Per frame it reports: how many interior pixels lock (and by when —
    /// the histogram's first buckets are the retirement win), and how many
    /// *escaping* pixels false-positive-lock before their escape (the
    /// correctness bound). Run with
    /// `cargo test --release -- --ignored lock_probe --nocapture`.
    #[test]
    #[ignore]
    fn lock_probe() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (w, h) = (1280u32, 720u32);
        let (sx, sy) = (3usize, 4usize); // ~77k samples per frame

        for (label, v) in [
            ("initial", View::default()),
            ("after 20", {
                let mut view = View::default();
                for _ in 0..20 {
                    view.zoom_at(1.0 / 1.3, 353.0, 360.0, w, h);
                }
                view
            }),
            ("after 30", {
                let mut view = View::default();
                for _ in 0..30 {
                    view.zoom_at(1.0 / 1.3, 353.0, 360.0, w, h);
                }
                view
            }),
        ] {
            let max_iter = v.max_iter();
            let mut orbit = ReferenceOrbitN::new();
            orbit.build_into(
                &v.center_re,
                &v.center_im,
                max_iter,
                crate::fxn::frac_for_scale(v.scale),
            );
            let (half_w, half_h) = (w as f64 * 0.5, h as f64 * 0.5);
            // Tolerance sweep: the false-lock headroom at 1e-20 decides how
            // loose the test can run — a looser tol locks earlier.
            for &tol in &[PERIOD_TOL2, 1e-16f64, 1e-13] {
            let mut n = 0u64;
            let mut interior = 0u64;
            let mut i_locked = 0u64;
            let mut i_lock_hist = [0u64; 8];
            let mut fp = 0u64; // escaping, lock fired before the escape
            let mut fp_hist = [0u64; 8];
            for y in (0..h).step_by(sy) {
                let dcy = -(y as f64 - half_h) * v.scale;
                for x in (0..w).step_by(sx) {
                    let dcx = (x as f64 - half_w) * v.scale;
                    let mut prev_zr = 0.0f64;
                    let mut prev_zi = 0.0f64;
                    let mut g1 = f64::MAX; // previous sample's gap
                    let mut lock: Option<u32> = None;
                    let mut dre = 0.0f64;
                    let mut dzi = 0.0f64;
                    let mut e = None;
                    for i in 0..max_iter {
                        let j = i as usize;
                        let zr = orbit.z_re(j) + dre;
                        let zi = orbit.z_im(j) + dzi;
                        if zr * zr + zi * zi > BAIL_SQUARED {
                            e = Some(i);
                            break;
                        }
                        if lock.is_none() && i % 6 == 0 {
                            if i == 0 {
                                prev_zr = zr;
                                prev_zi = zi;
                            } else {
                                let dr = zr - prev_zr;
                                let di = zi - prev_zi;
                                let gap = dr * dr + di * di;
                                if gap < tol && gap < g1 {
                                    lock = Some(i);
                                }
                                g1 = gap;
                                prev_zr = zr;
                                prev_zi = zi;
                            }
                        }
                        let rr2 = 2.0 * orbit.z_re(j);
                        let ri2 = 2.0 * orbit.z_im(j);
                        let ndre = rr2 * dre - ri2 * dzi + dre * dre - dzi * dzi + dcx;
                        let ndzi = rr2 * dzi + ri2 * dre + (dre + dre) * dzi + dcy;
                        dre = ndre;
                        dzi = ndzi;
                    }
                    n += 1;
                    let bucket = |s: u32| (s as u64 * 8 / max_iter as u64).min(7) as usize;
                    match (e, lock) {
                        (None, Some(s)) => {
                            i_locked += 1;
                            i_lock_hist[bucket(s)] += 1;
                        }
                        (None, None) => interior += 1, // counted below too
                        (Some(es), Some(s)) if s < es => {
                            fp += 1;
                            fp_hist[bucket(s)] += 1;
                        }
                        _ => {}
                    }
                    if e.is_none() {
                        interior += 1;
                    }
                }
            }
            let pct = |x: u64, d: u64| x as f64 / d.max(1) as f64 * 100.0;
            println!(
                "LOCK {label} tol {:e}: samples {n}  interior {interior} ({:.1}%)  \
                 period {:?}  wild {}",
                tol,
                pct(interior, n),
                orbit.period,
                orbit.wild_from,
            );
            println!(
                "     interior locked {i_locked}/{interior} ({:.1}%)  hist {:?}",
                pct(i_locked, interior),
                i_lock_hist,
            );
            println!(
                "     escape false-locks {fp} ({:.2}% of samples)  hist {:?}",
                pct(fp, n),
                fp_hist,
            );
            }
        }
    }

    /// Retirement-distance probe — the backlog item: the shipped rule's
    /// lock histogram spreads across the whole budget, and a distance-12
    /// test would also cover p = 4. The question is whether covering p = 4
    /// buys earlier or more locks than it costs. (The distance question
    /// closed with the machinery and the probe kept; the tolerance
    /// question the finding pointed at reuses the same harness — the
    /// tolerance list below is the shipping-candidate ladder, and the d6
    /// column is the shipped rule.) Same strided true-walk and frame set
    /// as [`lock_probe`], but each sample pixel's walk runs three
    /// candidate fire streams at once:
    ///
    /// - `d6`  — the shipped rule: sample every 6 steps, retire on
    ///   `gap < tol && gap` shrinking against the last sample (covers
    ///   p = 1, 2, 3, 6 by exact zero, p = 4 and 5 by their alias gaps —
    ///   6 ≡ 2 and 1 (mod p)).
    /// - `d12` — distance 12 alone: the same test at a 12-step interval
    ///   (half the per-sample work; p = 4 and 12 at exact zero).
    /// - `d4`  — the distance-4 side test at the shipped cadence: the
    ///   (i, i−4) gap with its own shrinking register, tested at every
    ///   6-step sample (p = 4 and 2 at exact zero — the ring makes it
    ///   free to walk, so the question it answers is whether the zero
    ///   gap fires *earlier* than d6's alias gap for the same pixels).
    ///
    /// The backlog's "locks later" note assumed a 12-step interval; the
    /// `6|12` column is the two-back variant that doesn't quantize later
    /// — its (i, i−12) pairs and shrinking history are exactly `d12`'s, so
    /// it locks at or before both streams. Each column reports its first
    /// fire; a union can only lock earlier than every member.
    ///
    /// Each fire is attributed to the smallest period p ≤ 24 whose
    /// distance-p gap is under the tolerance (the first calibration's
    /// per-p ring story, so the fire's period is visible rather than
    /// inferred). It's a heuristic — the orbit's structure at the fire
    /// step, while a stream fires on its own distance — so a per-pixel
    /// dissection of the g-series is the ground truth behind any p claim
    /// here. Per frame × tolerance: interior lock rate, lock-step
    /// histogram, median lock step, false locks on escaping pixels (the
    /// correctness bound), the p histogram of fires, and each union's
    /// fires over `d6` alone.
    ///
    /// Run with `cargo test --release -- --ignored retire_probe --nocapture`.
    #[test]
    #[ignore]
    fn retire_probe() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (w, h) = (1280u32, 720u32);
        let (sx, sy) = (3usize, 4usize); // ~77k samples per frame
        // The ring of recent z's for the d4 stream and fire attribution:
        // z at step i lives at ring[i % 25], so distances 1..=24 back are
        // readable at i.
        const RING: usize = 25;

        // Per-column tallies: locked, lock-step hist, false locks, and
        // the p histogram of fires (p = 1..=12, then "other").
        #[derive(Default)]
        struct Tally {
            locked: u64,
            hist: [u64; 8],
            fp: u64,
            phist: [u64; 13],
            steps: Vec<u32>,
        }

        // The columns: the three fire streams and their unions.
        const COLS: [&str; 6] = ["d6     ", "d12    ", "d4     ", "6|12   ", "6|4    ", "6|4|12 "];

        for (label, v) in [
            ("initial", View::default()),
            ("after 20", {
                let mut view = View::default();
                for _ in 0..20 {
                    view.zoom_at(1.0 / 1.3, 353.0, 360.0, w, h);
                }
                view
            }),
            ("after 30", {
                let mut view = View::default();
                for _ in 0..30 {
                    view.zoom_at(1.0 / 1.3, 353.0, 360.0, w, h);
                }
                view
            }),
        ] {
            let max_iter = v.max_iter();
            let mut orbit = ReferenceOrbitN::new();
            orbit.build_into(
                &v.center_re,
                &v.center_im,
                max_iter,
                crate::fxn::frac_for_scale(v.scale),
            );
            let (half_w, half_h) = (w as f64 * 0.5, h as f64 * 0.5);
            // The distance-12 question closed on this harness and the
            // tolerance sweep took it over: the d6 column (the shipped
            // rule verbatim) at the shipping candidates — the default
            // 1e-16, the 1e-13 `lock_probe` placed the wall past, and two
            // decades beyond to find where false locks (the only possible
            // color change) actually appear.
            for &tol in &[1e-16f64, 1e-13, 1e-11, 1e-10, 1e-8] {
                let mut n = 0u64;
                let mut interior = 0u64;
                let mut t: [Tally; 6] = std::array::from_fn(|_| Tally::default());
                // Each union's locks where d6 didn't fire (or fired later).
                let mut adds = [0u64; 3];
                for y in (0..h).step_by(sy) {
                    let dcy = -(y as f64 - half_h) * v.scale;
                    for x in (0..w).step_by(sx) {
                        let dcx = (x as f64 - half_w) * v.scale;
                        let mut ring = [(0.0f64, 0.0f64); RING];
                        // (prev6r, prev6i, prev12r, prev12i)
                        let mut prev = [0.0f64; 4];
                        let mut last6 = f64::MAX;
                        let mut last12 = f64::MAX;
                        let mut last4 = f64::MAX;
                        let mut lock = [None; 3]; // [d6, d12, d4]
                        // Each stream's z at its fire step — the ring has
                        // moved on by the time the walk ends, so the
                        // attribution reads this, not the ring.
                        let mut firez: [Option<(f64, f64)>; 3] = [None; 3];
                        let mut dre = 0.0f64;
                        let mut dzi = 0.0f64;
                        let mut e = None;
                        for i in 0..max_iter {
                            let j = i as usize;
                            let zr = orbit.z_re(j) + dre;
                            let zi = orbit.z_im(j) + dzi;
                            if zr * zr + zi * zi > BAIL_SQUARED {
                                e = Some(i);
                                break;
                            }
                            ring[j % RING] = (zr, zi);
                            if i % 6 == 0 && i > 0 {
                                // The distance-6 gap — d6's stream, the
                                // shipped rule verbatim.
                                let dr = zr - prev[0];
                                let di = zi - prev[1];
                                let g6 = dr * dr + di * di;
                                if lock[0].is_none() && g6 < tol && g6 < last6 {
                                    lock[0] = Some(i);
                                    firez[0] = Some((zr, zi));
                                }
                                last6 = g6;
                                prev[0] = zr;
                                prev[1] = zi;
                                // The distance-12 gap at the same step —
                                // d12's stream and the 6|12 union's side
                                // test, the same (i, i−12) pairs with the
                                // same shrinking history either way.
                                if i % 12 == 0 {
                                    let dr = zr - prev[2];
                                    let di = zi - prev[3];
                                    let g12 = dr * dr + di * di;
                                    if lock[1].is_none() && g12 < tol && g12 < last12 {
                                        lock[1] = Some(i);
                                        firez[1] = Some((zr, zi));
                                    }
                                    last12 = g12;
                                    prev[2] = zr;
                                    prev[3] = zi;
                                }
                                // The distance-4 gap — the zero-gap side
                                // test for the p = 4 majority, straight off
                                // the ring.
                                let (pr, pi) = ring[(j + RING - 4) % RING];
                                let dr = zr - pr;
                                let di = zi - pi;
                                let g4 = dr * dr + di * di;
                                if lock[2].is_none() && g4 < tol && g4 < last4 {
                                    lock[2] = Some(i);
                                    firez[2] = Some((zr, zi));
                                }
                                last4 = g4;
                            } else if i == 0 {
                                prev[0] = zr;
                                prev[1] = zi;
                                prev[2] = zr;
                                prev[3] = zi;
                            }
                            let rr2 = 2.0 * orbit.z_re(j);
                            let ri2 = 2.0 * orbit.z_im(j);
                            let ndre = rr2 * dre - ri2 * dzi + dre * dre - dzi * dzi + dcx;
                            let ndzi = rr2 * dzi + ri2 * dre + (dre + dre) * dzi + dcy;
                            dre = ndre;
                            dzi = ndzi;
                        }
                        n += 1;
                        if e.is_none() {
                            interior += 1;
                        }
                        // The unions: the earliest fire among the streams
                        // (Option's `min` would collapse on a `None`
                        // member — flatten first).
                        let first = |ls: [Option<u32>; 3]| ls.into_iter().flatten().min();
                        let unions = [
                            first([lock[0], lock[1], None]),
                            first([lock[0], None, lock[2]]),
                            first(lock),
                        ];
                        let cols = [lock[0], lock[1], lock[2], unions[0], unions[1], unions[2]];
                        for u in 0..3 {
                            if let Some(s) = unions[u] {
                                if lock[0].is_none_or(|s6| s6 > s) {
                                    adds[u] += 1;
                                }
                            }
                        }
                        // Fire attribution: the smallest p ≤ 24 whose
                        // distance-p gap is under the tolerance, from the
                        // stream's captured fire-step z.
                        let attribute = |i: u32, fz: Option<(f64, f64)>| -> usize {
                            let (zr, zi) = fz.unwrap_or((0.0, 0.0));
                            for p in 1..=(RING - 1).min(i as usize) {
                                let (pr, pi) = ring[((i as usize) + RING - p) % RING];
                                let dr = zr - pr;
                                let di = zi - pi;
                                if dr * dr + di * di < tol {
                                    return p.min(12);
                                }
                            }
                            12 // no distance found under tol: "other"
                        };
                        let bucket = |s: u32| (s as u64 * 8 / max_iter as u64).min(7) as usize;
                        for c in 0..6 {
                            if let Some(s) = cols[c] {
                                let tt = &mut t[c];
                                tt.steps.push(s);
                                match e {
                                    None => {
                                        tt.locked += 1;
                                        tt.hist[bucket(s)] += 1;
                                        // The union columns attribute from
                                        // the stream that fired (the
                                        // earliest one).
                                        let fz = match c {
                                            0 => firez[0],
                                            1 => firez[1],
                                            2 => firez[2],
                                            _ => firez
                                                .iter()
                                                .zip(lock)
                                                .find(|(_, f)| f.is_some_and(|fire| fire == s))
                                                .map(|(z, _)| *z)
                                                .unwrap_or(Some((0.0, 0.0))),
                                        };
                                        tt.phist[attribute(s, fz)] += 1;
                                    }
                                    Some(es) if s < es => tt.fp += 1,
                                    _ => {}
                                }
                            }
                        }
                    }
                }
                let pct = |x: u64, d: u64| x as f64 / d.max(1) as f64 * 100.0;
                let ph = |tally: &Tally| -> String {
                    let mut out = String::new();
                    for (k, c) in tally.phist.iter().enumerate() {
                        if *c > 0 {
                            out.push_str(&format!("  p{} {c}", k + 1));
                        }
                    }
                    out
                };
                let med = |tally: &Tally| -> f64 {
                    let mut s = tally.steps.clone();
                    s.sort_unstable();
                    if s.is_empty() {
                        0.0
                    } else {
                        s[s.len() / 2] as f64
                    }
                };
                println!(
                    "RPX {label} tol {tol:e}: samples {n}  interior {interior} ({:.1}%)  \
                     period {:?}  wild {}",
                    pct(interior, n),
                    orbit.period,
                    orbit.wild_from,
                );
                for c in 0..6 {
                    println!(
                        "     {}: locked {}/{interior} ({:.1}%)  med step {:.0}  \
                         hist {:?}  false {f} ({fpct:.2}%){ph}",
                        COLS[c],
                        t[c].locked,
                        pct(t[c].locked, interior),
                        med(&t[c]),
                        t[c].hist,
                        f = t[c].fp,
                        fpct = pct(t[c].fp, n),
                        ph = ph(&t[c]),
                    );
                }
                println!(
                    "     unions add over d6 alone:  6|12 {a0} ({p0:.1}%)   \
                     6|4 {a1} ({p1:.1}%)   6|4|12 {a2} ({p2:.1}%)",
                    a0 = adds[0],
                    p0 = adds[0] as f64 / t[3].locked.max(1) as f64 * 100.0,
                    a1 = adds[1],
                    p1 = adds[1] as f64 / t[4].locked.max(1) as f64 * 100.0,
                    a2 = adds[2],
                    p2 = adds[2] as f64 / t[5].locked.max(1) as f64 * 100.0,
                );
            }
        }
    }

    /// Retirement tolerance sweep — the shipping question the distance
    /// probe's null result pointed at: 1e-13 moved after-20's median lock
    /// 12 steps earlier with false locks still zero over 77k samples × 3
    /// frames, and the "wall past 1e-13" was left a measured direction,
    /// untested as a shipping change. This is the shipping change,
    /// measured on the shipping machinery through `set_retire_tol2` (the
    /// const stays the default) over the tolerance ladder:
    ///
    /// - **Parity** — full-res after-20 and the 1e-12 spiral rendered
    ///   under each column against the 1e-16 baseline: exact and near
    ///   fractions. A false lock is the only possible color change (a
    ///   retired lane keeps the default Interior outcome), so this is
    ///   what one costs on whole frames; `retire_matches_unretired`'s
    ///   bar (≥ 99% exact, ≥ 99.9% near) is the floor.
    /// - **Timing** — retire-off, the 1e-16 default, and each loosened
    ///   candidate, 720p app regime, columns interleaved round-robin
    ///   min-of-51 (sa_resweep's method: a render's core placement
    ///   persists across a back-to-back block, so every column goes
    ///   through the same lottery). after-20 carries the interior mass —
    ///   the only place an early lock can pay — and the two deep spirals,
    ///   where the reference is non-periodic but the interior is empty:
    ///   retirement runs there and never locks, so those frames show the
    ///   test's cost and nothing else.
    ///
    /// Run with `cargo test --release -- --ignored retire_tol --nocapture`.
    #[test]
    #[ignore]
    fn retire_tol() {
        use std::time::Instant;
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (w, h) = (1280u32, 720u32);
        let mut after20 = View::default();
        for _ in 0..20 {
            after20.zoom_at(1.0 / 1.3, 353.0, 360.0, w, h);
        }
        // The columns: retirement off, the default, and the loosened
        // candidates retire_probe's d6 column walks.
        let cols: [(&str, bool, Option<f64>); 5] = [
            ("retire off ", false, None),
            ("tol 1e-16  ", true, Some(1e-16)),
            ("tol 1e-13  ", true, Some(1e-13)),
            ("tol 1e-11  ", true, Some(1e-11)),
            ("tol 1e-10  ", true, Some(1e-10)),
        ];
        let mut buf = vec![0u32; (w * h) as usize];
        let render_col = |v: &View, on: bool, tol: Option<f64>, out: &mut [u32]| {
            crate::simd::set_retire(on);
            crate::simd::set_retire_tol2(tol);
            render(v, w, h, out);
        };
        for (label, v) in [
            ("after 20", after20),
            ("spiral 1e-12", View::new(-1.749_438_805_518_34, 6e-16, 1e-12)),
            ("spiral 1e-18", View::new(-1.749_438_805_518_34, 6e-16, 1e-18)),
        ] {
            println!("RTS {label}:");
            // Parity first — the correctness gate, before the timing's
            // noise questions.
            let mut base = vec![0u32; (w * h) as usize];
            render_col(&v, true, Some(1e-16), &mut base);
            for &(clabel, on, tol) in &cols {
                let mut out = vec![0u32; (w * h) as usize];
                render_col(&v, on, tol, &mut out);
                let exact = base
                    .iter()
                    .zip(&out)
                    .filter(|(&p, &q)| p == q)
                    .count() as f64
                    / base.len() as f64;
                println!(
                    "   {clabel} vs 1e-16:  exact {e:.4}%  near {n:.4}%",
                    e = exact * 100.0,
                    n = near_fraction(&base, &out) * 100.0,
                );
            }
            // Timing: the columns interleaved round-robin, min and median
            // per column, the 1e-16 default as the reference factor.
            render_col(&v, true, Some(1e-16), &mut buf); // warm
            const ROUNDS: usize = 51;
            let mut times = vec![f64::MAX; cols.len()];
            let mut meds = vec![Vec::with_capacity(ROUNDS); cols.len()];
            for _ in 0..ROUNDS {
                for (i, &(_, on, tol)) in cols.iter().enumerate() {
                    crate::simd::set_retire(on);
                    crate::simd::set_retire_tol2(tol);
                    let t0 = Instant::now();
                    render(&v, w, h, &mut buf);
                    let ms = t0.elapsed().as_secs_f64() * 1e3;
                    times[i] = times[i].min(ms);
                    meds[i].push(ms);
                }
            }
            for m in &mut meds {
                m.sort_by(f64::total_cmp);
            }
            let base_t = times[1];
            for (i, &(clabel, _, _)) in cols.iter().enumerate() {
                println!(
                    "   {clabel} min {:>6.2} ms ({:.3}x vs 1e-16)  med {:>6.2} ms",
                    times[i],
                    base_t / times[i],
                    meds[i][ROUNDS / 2],
                );
            }
        }
        crate::simd::set_retire(true);
        crate::simd::set_retire_tol2(None);
    }

    /// Series-approximation calibration probe. For each of the app's
    /// `--profile` frames, a strided sample of the pixel grid runs the
    /// same f64 delta recurrence as [`shade_perturbed`] (no period ring,
    /// no crossover — statistics, not pixels) and reports what a series-
    /// approximation seed could skip:
    ///
    /// - the linear regime's length: the first step where |δ|² crosses
    ///   0.01 / 1e-4 / 1e-6 (|δ| > 0.1 / 0.01 / 0.001). A seed is only
    ///   as exact as the regime it composes through.
    /// - the skip potential: per escaping sample, `min(lin, wild, esc)`
    ///   steps — capped by the reference's trust limit and the pixel's
    ///   own escape — as a fraction of all escape steps run.
    /// - the escape-step distribution, the late-pixel count, and the
    ///   crossover tail's Σ steps (the fixed-point work pixels living
    ///   past `wild_from` do; ~39 ns/step per `fallback_probe`).
    /// - the reference build time (median of 5).
    ///
    /// Run with `cargo test --release -- --ignored sa_probe --nocapture`.
    #[test]
    #[ignore]
    fn sa_probe() {
        use std::time::Instant;
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (w, h) = (1280u32, 720u32);
        let (sx, sy) = (3usize, 2usize); // ~154k samples per frame
        let nproc = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8);
        let thresholds = [0.01f64, 1e-4, 1e-6];

        let mut views: Vec<(String, View)> = vec![("initial".into(), View::default())];
        let mut view = View::default();
        for n in 1..=40 {
            view.zoom_at(1.0 / 1.3, 353.0, 360.0, w, h);
            if n % 10 == 0 {
                views.push((format!("after {n}"), view.clone()));
            }
        }
        views.push(("spiral 1e-12".into(), View::new(-1.749_438_805_518_34, 6e-16, 1e-12)));
        views.push(("spiral 1e-18".into(), View::new(-1.749_438_805_518_34, 6e-16, 1e-18)));
        views.push(("spiral 1e-24".into(), View::new(-1.749_438_805_518_34, 6e-16, 1e-24)));
        views.push(("bulb 1e-15".into(), View::new(-1.0, 0.0, 1e-15)));

        for (label, v) in &views {
            let max_iter = v.max_iter();
            let frac = frac_for_scale(v.scale);
            let mut build_times = Vec::new();
            let mut reference = ReferenceOrbitN::new();
            for _ in 0..5 {
                let t = Instant::now();
                reference.build_into(&v.center_re, &v.center_im, max_iter, frac);
                build_times.push(t.elapsed().as_secs_f64() * 1e3);
            }
            build_times.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let build_ms = build_times[build_times.len() / 2];

            let wild = reference.wild_from;
            let capped = wild <= max_iter; // a crossover exists at wild−1
            let (half_w, half_h) = (w as f64 * 0.5, h as f64 * 0.5);

            let mut n = 0u64;
            let mut interior = 0u64;
            let mut esc_steps: Vec<u32> = Vec::new();
            let mut late = 0u64;
            let mut tail_steps: u64 = 0;
            let mut sum_esc: u64 = 0;
            let mut skip = [0f64; 3];

            for y in (0..h).step_by(sy) {
                let dcy = -(y as f64 - half_h) * v.scale;
                for x in (0..w).step_by(sx) {
                    let dcx = (x as f64 - half_w) * v.scale;
                    let mut dre = 0.0f64;
                    let mut dzi = 0.0f64;
                    let mut lin = [u32::MAX; 3];
                    let mut esc = None;
                    for iter in 0..max_iter {
                        let i = iter as usize;
                        let zr = reference.z_re(i) + dre;
                        let zi = reference.z_im(i) + dzi;
                        if zr * zr + zi * zi > BAIL_SQUARED {
                            esc = Some(iter);
                            break;
                        }
                        let rr2 = 2.0 * reference.z_re(i);
                        let ri2 = 2.0 * reference.z_im(i);
                        let ndre = rr2 * dre - ri2 * dzi + dre * dre - dzi * dzi + dcx;
                        let ndzi = rr2 * dzi + ri2 * dre + (dre + dre) * dzi + dcy;
                        dre = ndre;
                        dzi = ndzi;
                        let d2 = dre * dre + dzi * dzi;
                        for k in 0..3 {
                            if lin[k] == u32::MAX && d2 > thresholds[k] {
                                lin[k] = iter + 1;
                            }
                        }
                    }
                    n += 1;
                    match esc {
                        Some(e) => {
                            esc_steps.push(e);
                            sum_esc += e as u64 + 1;
                            if capped && e >= wild {
                                // Lives past the crossover: finishes in
                                // fixed-point, ~e − wild + 1 steps.
                                late += 1;
                                tail_steps += e as u64 + 1 - (wild - 1) as u64;
                            }
                            let cap = if capped { wild } else { max_iter };
                            for k in 0..3 {
                                let l = if lin[k] == u32::MAX { max_iter } else { lin[k] };
                                skip[k] += l.min(cap).min(e) as f64;
                            }
                        }
                        None => {
                            interior += 1;
                            if capped {
                                // Runs the budget out directly.
                                tail_steps += max_iter as u64 + 2 - wild as u64;
                            }
                        }
                    }
                }
            }
            esc_steps.sort_unstable();
            let q = |p: f64| esc_steps[(esc_steps.len() as f64 * p) as usize];
            let pct = |x: f64, t: f64| {
                if t > 0.0 { format!("{:>5.1}%", x / t * 100.0) } else { "  --  ".into() }
            };
            println!(
                "SA  {label:<12} max_iter {max_iter:>4}  wild {wild:>5}  build {build_ms:>5.2} ms  \
                 sample {n}  interior {} {}  late {} {}",
                interior,
                pct(interior as f64, n as f64),
                late,
                pct(late as f64, n as f64),
            );
            // The sample Σ scaled to the full frame, at ~39 ns/step
            // (fallback_probe's render_direct) over nproc threads.
            let tail_ms = tail_steps as f64 * (w * h) as f64 / n as f64 * 39.0
                / nproc as f64
                / 1e6;
            println!(
                "    esc med {} p90 {} max {}   Σesc {sum_esc}   tail ~{tail_ms:.1} ms @ {nproc}t",
                if esc_steps.is_empty() { 0 } else { q(0.5) },
                if esc_steps.is_empty() { 0 } else { q(0.9) },
                esc_steps.last().copied().unwrap_or(0),
            );
            println!(
                "    skip potential (Σ min(lin,wild,esc) / Σesc):  |δ|>0.1 {}   \
                 >0.01 {}   >0.001 {}",
                pct(skip[0], sum_esc as f64),
                pct(skip[1], sum_esc as f64),
                pct(skip[2], sum_esc as f64),
            );
        }
    }

    /// TEMP: SA parity + timing diagnosis. Dual true-walk (plain vs seeded)
    /// for integer escape-count parity and the interior fraction; min-of-9
    /// timings; a skip sweep for the time-vs-skip curve; the SA × pre ×
    /// group matrix.
    ///
    /// The walk always strided the 720p window (it is the frame's sample
    /// frame), but the render/diff/timing sections render at each entry's
    /// own `(fw, fh)` into buffers sized `(fw, fh)` too — the 96² entry
    /// used to render its 96² pixels into the 720p buffers, and the diffs
    /// then ran over all 921,600 of them: the 9,216 rendered pixels'
    /// flips divided by the whole window, the unrendered rest matching
    /// zero-for-zero. Its exact% read 99.994% diluted where the crop
    /// itself is 99.36% (2026-12-17 re-run) — and it is read as a gate:
    /// the BLA-era verdicts quoted it. The tables below are the record;
    /// only the buffer sizes moved.
    #[test]
    #[ignore]
    fn sa_debug() {
        use std::time::Instant;
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (w, h) = (1280u32, 720u32);
        for (label, v, fw, fh) in [
            ("1e-12", View::new(-1.749_438_805_518_34, 6e-16, 1e-12), w, h),
            ("after 20", {
                let mut view = View::default();
                for _ in 0..20 {
                    view.zoom_at(1.0 / 1.3, 353.0, 360.0, w, h);
                }
                view
            }, w, h),
            ("96²", View::new(-1.749_438_805_518_34, 6e-16, 1e-12), 96, 96),
        ] {
            let max_iter = v.max_iter();
            let mut orbit = ReferenceOrbitN::new();
            orbit.build_into(&v.center_re, &v.center_im, max_iter, frac_for_scale(v.scale));
            orbit.ensure_seed(60);
            let skip = sa_skip(&mut orbit, fw, fh, v.scale, max_iter);
            // Dual true-walk over a strided grid, for the auto skip and a
            // few forced ones: the plain delta recurrence from δ=0, and the
            // seeded one from B̂_sk·dc starting at step `sk`. Per sk:
            // early = plain-escaped below the seed (guaranteed wrong),
            // broken = plain-interior but seeded-escaped (the seed itself
            // knocked the lane out), flips = any count mismatch.
            let (half_w, half_h) = (w as f64 * 0.5, h as f64 * 0.5);
            let mut n = 0u64;
            let mut interior = 0u64;
            let mut stats = std::collections::BTreeMap::new(); // sk -> [early, broken, flips]
            for sk in {
                let mut s = vec![skip, 15, 30, 60];
                s.sort_unstable();
                s.dedup();
                s
            } {
                stats.insert(sk, [0u64; 3]);
            }
            for y in (0..h).step_by(2) {
                let dcy = -(y as f64 - half_h) * v.scale;
                for x in (0..w).step_by(3) {
                    let dcx = (x as f64 - half_w) * v.scale;
                    let mut dre = 0.0f64;
                    let mut dzi = 0.0f64;
                    let mut e = None;
                    for i in 0..max_iter {
                        let j = i as usize;
                        let zr = orbit.z_re(j) + dre;
                        let zi = orbit.z_im(j) + dzi;
                        if zr * zr + zi * zi > BAIL_SQUARED {
                            e = Some(i);
                            break;
                        }
                        let rr2 = 2.0 * orbit.z_re(j);
                        let ri2 = 2.0 * orbit.z_im(j);
                        let ndre = rr2 * dre - ri2 * dzi + dre * dre - dzi * dzi + dcx;
                        let ndzi = rr2 * dzi + ri2 * dre + (dre + dre) * dzi + dcy;
                        dre = ndre;
                        dzi = ndzi;
                    }
                    n += 1;
                    if e.is_none() {
                        interior += 1;
                    }
                    for (sk, st) in stats.iter_mut() {
                        let (sre, sim) = orbit.seed(*sk as usize);
                        let mut sdr = sre * dcx - sim * dcy;
                        let mut sdi = sre * dcy + sim * dcx;
                        let mut es = None;
                        for i in *sk..max_iter {
                            let j = i as usize;
                            let zr = orbit.z_re(j) + sdr;
                            let zi = orbit.z_im(j) + sdi;
                            if zr * zr + zi * zi > BAIL_SQUARED {
                                es = Some(i);
                                break;
                            }
                            let rr2 = 2.0 * orbit.z_re(j);
                            let ri2 = 2.0 * orbit.z_im(j);
                            let ndre = rr2 * sdr - ri2 * sdi + sdr * sdr - sdi * sdi + dcx;
                            let ndzi = rr2 * sdi + ri2 * sdr + (sdr + sdr) * sdi + dcy;
                            sdr = ndre;
                            sdi = ndzi;
                        }
                        if let Some(e) = e {
                            if e < *sk {
                                st[0] += 1; // early escape: under the seed
                            }
                        } else if es.is_some() {
                            st[1] += 1; // interior broken out by the seed
                        }
                        if e != es {
                            st[2] += 1;
                        }
                    }
                }
            }
            println!(
                "SAD {label}: auto-skip {skip}  wild {}  period {:?}  interior \
                 {interior}/{n} ({:.1}%)",
                orbit.wild_from,
                orbit.period,
                interior as f64 / n as f64 * 100.0,
            );
            for (sk, st) in &stats {
                let (sre, sim) = orbit.seed(*sk as usize);
                println!(
                    "     sk {sk:>3}: early {:>7}  interior-broken {:>7}  flips {:>7} ({:.3}%)  \
                     |B̂| {:.3e}",
                    st[0],
                    st[1],
                    st[2],
                    st[2] as f64 / n as f64 * 100.0,
                    (sre * sre + sim * sim).sqrt(),
                );
            }
            // Timing: min of 9 single renders per cell (a 5-run mean carries
            // ±7% noise on these frames). Every render/diff buffer below is
            // the entry's own `(fw, fh)` — see the doc.
            let mut buf = vec![0u32; (fw * fh) as usize];
            let timed = |v: &View, buf: &mut [u32]| -> f64 {
                render(v, fw, fh, buf);
                let mut best = f64::MAX;
                for _ in 0..9 {
                    let t0 = Instant::now();
                    render(v, fw, fh, buf);
                    best = best.min(t0.elapsed().as_secs_f64() * 1e3);
                }
                best
            };
            // Colour-diff stats: SA off vs on.
            set_sa_override(None);
            set_sa_skip(false);
            let mut a = vec![0u32; (fw * fh) as usize];
            render(&v, fw, fh, &mut a);
            let off_ms = timed(&v, &mut buf);
            set_sa_skip(true);
            let mut b = vec![0u32; (fw * fh) as usize];
            render(&v, fw, fh, &mut b);
            let on_ms = timed(&v, &mut buf);
            let diff = |x: u32, y: u32| {
                (x >> 16 & 0xFF).abs_diff(y >> 16 & 0xFF)
                    .max((x >> 8 & 0xFF).abs_diff(y >> 8 & 0xFF))
                    .max((x & 0xFF).abs_diff(y & 0xFF))
            };
            let exact = (0..a.len()).filter(|&i| a[i] == b[i]).count() as f64 / a.len() as f64;
            let near =
                (0..a.len()).filter(|&i| diff(a[i], b[i]) <= 2).count() as f64 / a.len() as f64;
            let mut hist = [0u64; 8];
            for i in 0..a.len() {
                if a[i] != b[i] {
                    hist[diff(a[i], b[i]).min(7) as usize] += 1;
                }
            }
            println!(
                "     off {off_ms:.2} ms  on {on_ms:.2} ms  ({:.2}x)  exact {:.3}%  \
                 near(<=2) {:.3}%  diff-hist {hist:?}",
                off_ms / on_ms,
                exact * 100.0,
                near * 1e2,
            );
            // The f64 crossover march vs the fixed-point one: same SA seed,
            // march precision only.
            set_tail_f64(false);
            let mut c = vec![0u32; (fw * fh) as usize];
            render(&v, fw, fh, &mut c);
            let fx_ms = timed(&v, &mut buf);
            set_tail_f64(true);
            let ex2 = (0..b.len()).filter(|&i| b[i] == c[i]).count() as f64 / b.len() as f64;
            let near2 =
                (0..b.len()).filter(|&i| diff(b[i], c[i]) <= 2).count() as f64 / b.len() as f64;
            let mut hist2 = [0u64; 8];
            for i in 0..b.len() {
                if b[i] != c[i] {
                    hist2[diff(b[i], c[i]).min(7) as usize] += 1;
                }
            }
            println!(
                "     tail: f64 {on_ms:.2} ms vs fxn {fx_ms:.2} ms ({:.2}x)  \
                 exact {:.4}%  near(<=2) {:.3}%  diff-hist {hist2:?}",
                fx_ms / on_ms,
                ex2 * 100.0,
                near2 * 1e2,
            );
            // The skip sweep: forced skip values, min-of-9 each, with the
            // group-loop trip count from one counted render.
            print!("     sweep:");
            for s in [0u32, 15, 30, 45, 60, 90, 120] {
                set_sa_override(Some(s));
                let ms = timed(&v, &mut buf);
                render(&v, fw, fh, &mut buf);
                crate::simd::set_lane_iters(true);
                render(&v, fw, fh, &mut buf);
                let _lanes = crate::simd::lane_iters();
                let groups = crate::simd::group_iters();
                let surv = crate::simd::survivors();
                print!("  {s}:{ms:.2}ms/{groups}g/{surv}s");
            }
            set_sa_override(None);
            println!(" trips");
            // Retirement on/off: colors must agree everywhere except
            // false-lock false positives; count colors each way.
            let n_colors = |buf: &[u32]| {
                let set: std::collections::HashSet<u32> = buf.iter().copied().collect();
                set.len()
            };
            crate::simd::set_retire(false);
            let mut off_buf = vec![0u32; (fw * fh) as usize];
            render(&v, fw, fh, &mut off_buf);
            let ret_off_ms = timed(&v, &mut off_buf);
            let off_colors = n_colors(&off_buf);
            crate::simd::set_retire(true);
            let mut ret_buf = vec![0u32; (fw * fh) as usize];
            render(&v, fw, fh, &mut ret_buf);
            let ret_on_ms = timed(&v, &mut ret_buf);
            let on_colors = n_colors(&ret_buf);
            let rfrac = (0..ret_buf.len())
                .filter(|&i| ret_buf[i] == off_buf[i])
                .count() as f64
                / ret_buf.len() as f64;
            println!(
                "     retire: off {ret_off_ms:.2} ms/{off_colors} colors  on {ret_on_ms:.2} \
                 ms/{on_colors} colors  same {rfrac:.4}%  ({:.2}x)",
                ret_off_ms / ret_on_ms,
            );
            // Trap floors: 2 = setup only (no row render), 1 = everything
            // up to the group loop, 3 = loop without the crossover tail,
            // 0 = full.
            print!("     traps:");
            for t in [0u32, 1, 2, 3] {
                crate::simd::set_group_trap(t);
                let ms = timed(&v, &mut buf);
                print!("  t{t}:{ms:.2}");
            }
            crate::simd::set_group_trap(0);
            println!(" ms");
            // The SA × pre × group matrix (auto skip).
            for (sa, pre, grp) in [
                (false, true, true),
                (true, true, true),
                (true, false, true),
                (true, true, false),
                (false, false, true),
            ] {
                set_sa_skip(sa);
                set_analytic_interior(pre);
                set_simd_groups(grp);
                let ms = timed(&v, &mut buf);
                println!("       sa={} pre={} grp={}: {ms:.2} ms", sa, pre, grp);
            }
            set_sa_skip(true);
            set_analytic_interior(true);
            set_simd_groups(true);
        }
    }

    /// SA skip-constant re-sweep. Two cuts of the same harness over the
    /// same frame set — the 1e-12 boundary, after-20's notches, and the
    /// two deep spirals:
    ///
    /// - **2026-12-17, the tolerance/margin re-sweep** (the backlog item:
    ///   `SA_LIN_TOL2` and `SA_MARGIN` were set while the probe grid
    ///   under-guarded): 6 cells — the tolerance loosened a decade at a
    ///   time, the margin trimmed 5% or not at all. Findings: the
    ///   tolerance never moves the chosen skip (the probe's escape side
    ///   and `SA_BMAX` bind), the margin ships untrimmed, 8444aaa.
    /// - **2026-12-17, the growth-cap ladder** (the Phylliida reference:
    ///   depth-adaptive SA margin). The re-sweep's own measurement says
    ///   the binding constraint is `SA_BMAX` — bbound 62, |B̂₆₂| =
    ///   4.44·10⁵, just under the 5·10⁵ ceiling — on the spirals, and a
    ///   constant cap is conservative at some depths and loose at others:
    ///   the delta recurrence's scale relative to the reference changes
    ///   with the pixel offset's magnitude (scales 1e-12 to 1e-24 here),
    ///   so whether a looser growth cap buys skip — and what flip headroom
    ///   it costs against `sa_seed_matches_unseeded`'s 95%/99% contract —
    ///   can vary with depth. The ladder: 5·10⁵ (shipped) / 1e6 / 3e6 /
    ///   1e7 / 1e8 at margin (20,20), plus the margin as the secondary
    ///   axis at the shipped cap (19/20, 15/20) and at the loose cap
    ///   (1e8, 19/20).
    ///
    /// Per cell:
    ///
    /// - the skip `sa_skip` picks under the cell's overrides, and the |B̂|
    ///   at that skip (the growth-cap story),
    /// - the dual true-walk stats at each distinct skip — early escapes,
    ///   interior-broken, flips — on sa_debug's strided grid (the walk is
    ///   the expensive part, so it runs once per distinct skip, not per
    ///   cell),
    /// - the full-res color diff vs the shipped cell — exact / near /
    ///   diff-hist (sa_debug's shape): the flips the walk counts are the
    ///   seed's drift, and this is what they do to whole frames,
    /// - the interleaved min-of-51 single-render ms with the cell active
    ///   (SA on), and the factor against the shipped cell.
    ///
    /// Decision rule for the ladder cut: ship a depth-adaptive cap only if
    /// some frame wins beyond the ±4–5% noise floor with its exact/near
    /// inside the parity contract and no frame regresses beyond noise;
    /// equal binds at every depth are the null and the constant stays.
    ///
    /// Run with `cargo test --release -- --ignored sa_resweep --nocapture`.
    #[test]
    #[ignore]
    fn sa_resweep() {
        use std::time::Instant;
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (w, h) = (1280u32, 720u32);
        // The ladder cut's grid: the growth cap up a decade at a time at
        // the shipped margin, with the margin as the secondary axis at the
        // shipped cap (the trim direction, for calibration against
        // 8444aaa's numbers) and at the loose cap (the interaction).
        // Cell 0 is the shipped cell — the timing reference.
        let cells: [(&str, f64, (u32, u32)); 8] = [
            ("ship 5e5 20/20", 5.0e5, (20, 20)),
            ("bmax 1e6 20/20", 1.0e6, (20, 20)),
            ("bmax 3e6 20/20", 3.0e6, (20, 20)),
            ("bmax 1e7 20/20", 1.0e7, (20, 20)),
            ("bmax 1e8 20/20", 1.0e8, (20, 20)),
            ("ship 5e5 19/20", 5.0e5, (19, 20)),
            ("ship 5e5 15/20", 5.0e5, (15, 20)),
            ("bmax 1e8 19/20", 1.0e8, (19, 20)),
        ];
        let mut after20 = View::default();
        for _ in 0..20 {
            after20.zoom_at(1.0 / 1.3, 353.0, 360.0, w, h);
        }
        for (label, v) in [
            ("1e-12", View::new(-1.749_438_805_518_34, 6e-16, 1e-12)),
            ("after 20", after20),
            ("1e-18", View::new(-1.749_438_805_518_34, 6e-16, 1e-18)),
            ("1e-24", View::new(-1.749_438_805_518_34, 6e-16, 1e-24)),
        ] {
            let max_iter = v.max_iter();
            let mut orbit = ReferenceOrbitN::new();
            orbit.build_into(&v.center_re, &v.center_im, max_iter, frac_for_scale(v.scale));
            orbit.ensure_seed(SEED_TABLE_CAP);
            println!(
                "SRS {label}: max_iter {max_iter}  wild {}  period {:?}",
                orbit.wild_from, orbit.period,
            );
            // The skip each cell's overrides pick, and the |B̂| there.
            let mut skips = Vec::with_capacity(cells.len());
            for &(clabel, bmax, margin) in &cells {
                set_sa_bmax(Some(bmax));
                set_sa_margin(Some(margin));
                let s = sa_skip(&mut orbit, w, h, v.scale, max_iter);
                let (br, bi) = orbit.seed(s as usize);
                println!(
                    "   {clabel}: skip {s:>4}  |B̂| {:.3e}",
                    (br * br + bi * bi).sqrt(),
                );
                skips.push(s);
            }
            // Dual true-walk on the strided grid — the plain delta
            // recurrence from δ=0 once, and the seeded one from B̂_s·dc
            // starting at `sk` per distinct skip: early = plain-escaped
            // below the seed, broken = plain-interior but seeded-escaped,
            // flips = any count mismatch (sa_debug's definitions).
            let mut distinct = skips.clone();
            distinct.sort_unstable();
            distinct.dedup();
            let mut stats: std::collections::BTreeMap<u32, [u64; 3]> =
                distinct.iter().map(|&sk| (sk, [0u64; 3])).collect();
            let (half_w, half_h) = (w as f64 * 0.5, h as f64 * 0.5);
            let mut n = 0u64;
            let mut interior = 0u64;
            for y in (0..h).step_by(2) {
                let dcy = -(y as f64 - half_h) * v.scale;
                for x in (0..w).step_by(3) {
                    let dcx = (x as f64 - half_w) * v.scale;
                    let mut dre = 0.0f64;
                    let mut dzi = 0.0f64;
                    let mut e = None;
                    for i in 0..max_iter {
                        let j = i as usize;
                        let zr = orbit.z_re(j) + dre;
                        let zi = orbit.z_im(j) + dzi;
                        if zr * zr + zi * zi > BAIL_SQUARED {
                            e = Some(i);
                            break;
                        }
                        let rr2 = 2.0 * orbit.z_re(j);
                        let ri2 = 2.0 * orbit.z_im(j);
                        let ndre = rr2 * dre - ri2 * dzi + dre * dre - dzi * dzi + dcx;
                        let ndzi = rr2 * dzi + ri2 * dre + (dre + dre) * dzi + dcy;
                        dre = ndre;
                        dzi = ndzi;
                    }
                    n += 1;
                    if e.is_none() {
                        interior += 1;
                    }
                    for sk in &distinct {
                        let (sre, sim) = orbit.seed(*sk as usize);
                        let mut sdr = sre * dcx - sim * dcy;
                        let mut sdi = sre * dcy + sim * dcx;
                        let mut es = None;
                        for i in *sk..max_iter {
                            let j = i as usize;
                            let zr = orbit.z_re(j) + sdr;
                            let zi = orbit.z_im(j) + sdi;
                            if zr * zr + zi * zi > BAIL_SQUARED {
                                es = Some(i);
                                break;
                            }
                            let rr2 = 2.0 * orbit.z_re(j);
                            let ri2 = 2.0 * orbit.z_im(j);
                            let ndre = rr2 * sdr - ri2 * sdi + sdr * sdr - sdi * sdi + dcx;
                            let ndzi = rr2 * sdi + ri2 * sdr + (sdr + sdr) * sdi + dcy;
                            sdr = ndre;
                            sdi = ndzi;
                        }
                        let st = stats.get_mut(sk).unwrap();
                        if let Some(e) = e {
                            if e < *sk {
                                st[0] += 1; // early escape: under the seed
                            }
                        } else if es.is_some() {
                            st[1] += 1; // interior broken out by the seed
                        }
                        if e != es {
                            st[2] += 1;
                        }
                    }
                }
            }
            println!(
                "   walk: n {n}  interior {interior} ({:.1}%)",
                interior as f64 / n as f64 * 100.0,
            );
            for (sk, st) in &stats {
                let (sre, sim) = orbit.seed(*sk as usize);
                println!(
                    "     sk {sk:>4}: early {:>7}  interior-broken {:>7}  flips {:>7} ({:.3}%)  \
                     |B̂| {:.3e}",
                    st[0],
                    st[1],
                    st[2],
                    st[2] as f64 / n as f64 * 100.0,
                    (sre * sre + sim * sim).sqrt(),
                );
            }
            // Parity: the full-res color diff vs the shipped cell. The
            // walk's flips are the seed's drift; this is what they do to
            // whole frames (sa_debug's exact/near/diff-hist shape), read
            // against sa_seed_matches_unseeded's contract — ≥ 95% exact,
            // ≥ 99% within 2/channel.
            let diff = |x: u32, y: u32| {
                (x >> 16 & 0xFF).abs_diff(y >> 16 & 0xFF)
                    .max((x >> 8 & 0xFF).abs_diff(y >> 8 & 0xFF))
                    .max((x & 0xFF).abs_diff(y & 0xFF))
            };
            let mut base_px = vec![0u32; (w * h) as usize];
            set_sa_bmax(Some(cells[0].1));
            set_sa_margin(Some(cells[0].2));
            render(&v, w, h, &mut base_px);
            for &(clabel, bmax, margin) in &cells {
                set_sa_bmax(Some(bmax));
                set_sa_margin(Some(margin));
                let mut px = vec![0u32; (w * h) as usize];
                render(&v, w, h, &mut px);
                let exact = base_px
                    .iter()
                    .zip(&px)
                    .filter(|(&p, &q)| p == q)
                    .count() as f64
                    / base_px.len() as f64;
                let mut hist = [0u64; 8];
                for i in 0..px.len() {
                    if base_px[i] != px[i] {
                        hist[diff(base_px[i], px[i]).min(7) as usize] += 1;
                    }
                }
                println!(
                    "     {clabel}: vs ship  exact {e:.4}%  near {n:.4}%  diff-hist {hist:?}",
                    e = exact * 100.0,
                    n = near_fraction(&base_px, &px) * 100.0,
                );
            }
            // Timing: SA on, each cell's overrides active, the cells
            // interleaved round-robin with the min and median taken per cell.
            // The first cut ran each cell's min-of-9 back-to-back; on this
            // P+E machine a single-threaded render's time swings 25%+ with
            // the core it lands on, and back-to-back cells share one
            // placement draw — after-20 picks skip 0 under every cell (one
            // render, six ways) yet spread 2.6–3.4 ms that way. Interleaving
            // puts every cell through the same lottery, so the per-cell
            // mins are comparable.
            let mut buf = vec![0u32; (w * h) as usize];
            render(&v, w, h, &mut buf); // warm
            const ROUNDS: usize = 51;
            let mut times = vec![f64::MAX; cells.len()];
            let mut meds = vec![Vec::with_capacity(ROUNDS); cells.len()];
            for _ in 0..ROUNDS {
                for (i, &(_, bmax, margin)) in cells.iter().enumerate() {
                    set_sa_bmax(Some(bmax));
                    set_sa_margin(Some(margin));
                    let t0 = Instant::now();
                    render(&v, w, h, &mut buf);
                    let ms = t0.elapsed().as_secs_f64() * 1e3;
                    times[i] = times[i].min(ms);
                    meds[i].push(ms);
                }
            }
            for m in &mut meds {
                m.sort_by(f64::total_cmp);
            }
            let base = times[0];
            for (i, &(clabel, _, _)) in cells.iter().enumerate() {
                println!(
                    "     {clabel}: min {:>6.2} ms ({:.3}x)  med {:>6.2} ms",
                    times[i],
                    base / times[i],
                    meds[i][ROUNDS / 2],
                );
            }
        }
        set_sa_bmax(None);
        set_sa_margin(None);
        // The tolerance axis's restore: the ladder cut pins it at the
        // shipped 1e-6 (8444aaa: it never moves the chosen skip).
        set_sa_lin_tol2(None);
    }

    /// BLA probe — mandalart's bivariate linear approximation against the
    /// current seed's residue. The backlog bullet: "2.5–3.3× on top of an
    /// SA-style seed **if the seed underdelivers on some frame class**"
    /// (Phylliida/fractal's CPU measurement, on top of their SA). BLA is
    /// not a second seed — it's the seed's mechanism generalized: a binary
    /// table of composed affine blocks Δ' = A·Δ + B·δc with per-block
    /// validity radii (mandalart.net/learn/deep-zoom: single-step radius
    /// from ε = 2⁻²⁴, merge rule r = min(r_x, (r_y − |B_x|·δmax)/|A_x|)),
    /// so a pixel jumps whole linear runs *throughout* the orbit instead
    /// of once from step 0. zooman has no rebasing — one delta run per
    /// pixel — so the post-rebase phases Phylliida's BLA attacks don't
    /// exist here; the question is whether the radius-adaptive skipping
    /// beats the frame-wide seed skip on the residue that survives it.
    /// Three sections over the frame set:
    ///
    /// - **BLP re-baseline** — the seven profile frames at 720p in the app
    ///   regime (the worker's pool shape, reused orbit, shipped SA and
    ///   retirement), shipped vs SA-off columns interleaved round-robin
    ///   min-of-51 with a second shipped column as the identical-render
    ///   noise floor. The run log's last full-frame numbers predate the
    ///   margin untrim, retirement 1e-10, and the adaptive cap.
    /// - **BLD dissection** — the seed-live frames split by the trap floors
    ///   (2 setup / 1 loop-floor / 4 first-removal / 3 no-tail / 0 full,
    ///   interleaved min-of-21 single-threaded), with the counted
    ///   lane/trip/survivor tallies and the interleaved SA on/off pair:
    ///   where the deep frames' time actually goes now that the f64 march
    ///   killed the stragglers.
    /// - **BLM model** — the BLA mechanism walked against that residue:
    ///   the frame's binary table built from the reference alone, every
    ///   strided sample pixel walked from the seed state taking the
    ///   longest aligned radius-admitted block per step — per frame, the
    ///   share of the loop's iterations BLA admits as jumps, and the
    ///   ceiling that share implies against the dissection's loop cost.
    ///
    /// Run with `cargo test --release -- --ignored bla_probe --nocapture`.
    #[test]
    #[ignore]
    fn bla_probe() {
        use rayon::ThreadPoolBuilder;
        use std::time::Instant;
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (w, h) = (1280u32, 720u32);
        // The app's pool: `spawn_render_worker`'s starting size.
        let nproc = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).clamp(2, 32);
        let pool = ThreadPoolBuilder::new().num_threads(nproc).build().unwrap();
        let mut orbit = ReferenceOrbitN::new();
        let mut after20 = View::default();
        for _ in 0..20 {
            after20.zoom_at(1.0 / 1.3, 353.0, 360.0, w, h);
        }
        let frames: [(&str, View); 7] = [
            ("spiral 1e-12", View::new(-1.749_438_805_518_34, 6e-16, 1e-12)),
            ("spiral 1e-18", View::new(-1.749_438_805_518_34, 6e-16, 1e-18)),
            ("spiral 1e-24", View::new(-1.749_438_805_518_34, 6e-16, 1e-24)),
            ("after 20 notches", after20.clone()),
            ("cardioid boundary", View::new(0.3221, 0.0493, crate::view::BASE_SCALE)),
            ("seahorse valley", View::new(-0.75, 0.1, crate::view::BASE_SCALE)),
            ("periodic interior 1e-15", View::new(-1.0, 0.0, 1e-15)),
        ];
        let mut buf = vec![0u32; (w * h) as usize];

        // ---- BLP: the re-baseline. Columns interleaved round-robin
        // (sa_resweep's method); column 2 is the identical-render pair
        // that states the noise floor under the mins. ----
        println!("BLP re-baseline: 720p, pool {nproc}t, ship / SA-off / ship2 interleaved:");
        const ROUNDS: usize = 51;
        for (label, v) in &frames {
            let mut mins = [f64::MAX; 3];
            let mut meds: [Vec<f64>; 3] = std::array::from_fn(|_| Vec::with_capacity(ROUNDS));
            for _ in 0..ROUNDS {
                for col in 0..3 {
                    set_sa_skip(col != 1);
                    let t0 = Instant::now();
                    render_extents_in(&pool, &mut orbit, v, v.scale, w, h, &mut buf);
                    let ms = t0.elapsed().as_secs_f64() * 1e3;
                    mins[col] = mins[col].min(ms);
                    meds[col].push(ms);
                }
            }
            set_sa_skip(true);
            for m in &mut meds {
                m.sort_by(f64::total_cmp);
            }
            let floor = (mins[0].max(mins[2]) - mins[0].min(mins[2])) / mins[0].min(mins[2]) * 100.0;
            println!(
                "BLP {label:<22} ship {:>6.2} ms  SA-off {:>7.2} ms ({:.2}x)  ship2 {:>6.2} ms  \
                 noise ±{floor:>4.1}%  med {:>6.2} / {:>7.2} / {:>6.2}",
                mins[0],
                mins[1],
                mins[0] / mins[1],
                mins[2],
                meds[0][ROUNDS / 2],
                meds[1][ROUNDS / 2],
                meds[2][ROUNDS / 2],
            );
        }

        // ---- BLD: the residue dissection on the seed-live frames. The
        // trap floors are single-threaded (the pool's dispatch noise would
        // swamp a 0.2 ms setup floor); the counters come from one counted
        // render per SA state, the on/off pair interleaved min-of-9. ----
        println!("BLD dissection: trap floors (interleaved min-of-21, 1 thread) + counters:");
        let dissect: [(&str, View); 4] = [
            ("1e-12", View::new(-1.749_438_805_518_34, 6e-16, 1e-12)),
            ("1e-18", View::new(-1.749_438_805_518_34, 6e-16, 1e-18)),
            ("1e-24", View::new(-1.749_438_805_518_34, 6e-16, 1e-24)),
            ("after 20", after20.clone()),
        ];
        let trap_names = ["t2 setup     ", "t1 loop-floor", "t4 first-rm ", "t3 no-tail   ", "t0 full     "];
        // The loop's cost per frame ((t3−t1) and the full t0), kept for
        // the model section's ceiling arithmetic.
        let mut loop_cost: Vec<(&str, f64, f64)> = Vec::new();
        let groups_total = (w / 8) * h;
        for (label, v) in &dissect {
            let max_iter = v.max_iter();
            let mut reference = ReferenceOrbitN::new();
            reference.build_into(&v.center_re, &v.center_im, max_iter, frac_for_scale(v.scale));
            let skip = sa_skip(&mut reference, w, h, v.scale, max_iter);
            // Counted renders: lane/trip/survivor tallies + outcome mix,
            // SA on then off (off's lane count is the seed's cut, stated).
            let _ = perturbation_stats();
            crate::simd::set_lane_iters(true);
            render(v, w, h, &mut buf);
            let lanes = crate::simd::lane_iters();
            let trips = crate::simd::group_iters();
            let surv = crate::simd::survivors();
            let outcomes = perturbation_stats();
            let _ = crate::simd::lane_iters();
            set_sa_skip(false);
            crate::simd::set_lane_iters(true);
            render(v, w, h, &mut buf);
            let lanes_off = crate::simd::lane_iters();
            let _ = crate::simd::lane_iters();
            set_sa_skip(true);
            // Trap floors, interleaved across the five levels.
            let traps = [2u32, 1, 4, 3, 0];
            render(v, w, h, &mut buf); // warm
            const TROUNDS: usize = 21;
            let mut tmin = [f64::MAX; 5];
            for _ in 0..TROUNDS {
                for (i, &t) in traps.iter().enumerate() {
                    crate::simd::set_group_trap(t);
                    let t0 = Instant::now();
                    render(v, w, h, &mut buf);
                    tmin[i] = tmin[i].min(t0.elapsed().as_secs_f64() * 1e3);
                }
            }
            crate::simd::set_group_trap(0);
            // SA on/off, interleaved min-of-9.
            let mut sa = [f64::MAX; 2];
            for _ in 0..9 {
                for (j, slot) in sa.iter_mut().enumerate() {
                    set_sa_skip(j == 0);
                    let t0 = Instant::now();
                    render(v, w, h, &mut buf);
                    *slot = (*slot).min(t0.elapsed().as_secs_f64() * 1e3);
                }
            }
            set_sa_skip(true);
            let full = tmin[4];
            let seg = [tmin[0], tmin[1] - tmin[0], tmin[2] - tmin[1], tmin[3] - tmin[2], tmin[4] - tmin[3]];
            println!(
                "BLD {label}: max_iter {max_iter}  wild {}  period {:?}  skip {skip}  \
                 esc/inter/fb {:?}  lanes {lanes} (SA off {lanes_off})  trips/group {:.1}  surv {surv}",
                reference.wild_from,
                reference.period,
                outcomes,
                trips as f64 / groups_total as f64,
            );
            for i in 0..5 {
                println!(
                    "     {} {:>7.2} ms  {:>5.1}%",
                    trap_names[i],
                    tmin[i],
                    tmin[i] / full * 100.0,
                );
            }
            println!(
                "     split: setup {:.1}%  seed+overhead {:.1}%  to-first-removal {:.1}%  \
                 mid-flight {:.1}%  tail {:.1}%   |  SA off {sa_off:.2} / on {sa_on:.2} ms ({ratio:.2}x)  \
                 loop {ns_trip:.2} ns/trip",
                seg[0] / full * 100.0,
                seg[1] / full * 100.0,
                seg[2] / full * 100.0,
                seg[3] / full * 100.0,
                seg[4] / full * 100.0,
                sa_off = sa[1],
                sa_on = sa[0],
                ratio = sa[1] / sa[0],
                ns_trip = (tmin[3] - tmin[1]) * 1e6 / trips as f64,
            );
            loop_cost.push((label, tmin[3] - tmin[1], full));
        }
        set_sa_skip(true);

        // ---- BLM: the model. BLA's mechanism walked against the residue:
        // each frame's binary table of composed affine blocks, built from
        // the reference alone (mandalart's rules — level 0: A = 2·R_n,
        // B = 1, radius ε|A|; merge: A = A_y·A_x, B = A_y·B_x + B_y,
        // r = min(r_x, (r_y − |B_x|·δmax)/|A_x|), clamped at 0), and every
        // strided sample walked from the seed state taking the longest
        // aligned radius-admitted block per step. A true walk from the
        // same seed state states the denominator: the iterations the
        // shipped loop runs. Addressable % = jumped / Σtrue. ----
        println!("BLM model: BLA tables + strided walks from the seed state (153,720 samples/frame):");
        #[derive(Clone, Copy)]
        struct Blk {
            ar: f64,
            ai: f64,
            br: f64,
            bi: f64,
            r: f64,
        }
        fn bla_table(reference: &ReferenceOrbitN, plain_end: u32, eps: f64, dmax: f64) -> Vec<Vec<Blk>> {
            let n = plain_end as usize;
            let mut levels: Vec<Vec<Blk>> = vec![Vec::with_capacity(n)];
            for i in 0..n {
                let (ar, ai) = (2.0 * reference.z_re(i), 2.0 * reference.z_im(i));
                levels[0].push(Blk { ar, ai, br: 1.0, bi: 0.0, r: eps * (ar * ar + ai * ai).sqrt() });
            }
            loop {
                let prev = &levels[levels.len() - 1];
                let mut cur = Vec::new();
                let mut m = 0usize;
                while 2 * m + 1 < prev.len() {
                    let (x, y) = (prev[2 * m], prev[2 * m + 1]);
                    let (ar, ai) = (y.ar * x.ar - y.ai * x.ai, y.ar * x.ai + y.ai * x.ar);
                    let (br, bi) = (y.ar * x.br - y.ai * x.bi + y.br, y.ar * x.bi + y.ai * x.br + y.bi);
                    let ax = (x.ar * x.ar + x.ai * x.ai).sqrt();
                    let bx = (x.br * x.br + x.bi * x.bi).sqrt();
                    let r = x.r.min(((y.r - bx * dmax) / ax).max(0.0));
                    cur.push(Blk { ar, ai, br, bi, r });
                    m += 1;
                }
                if cur.is_empty() {
                    break;
                }
                levels.push(cur);
            }
            levels
        }
        for (label, v) in &dissect {
            let max_iter = v.max_iter();
            let mut reference = ReferenceOrbitN::new();
            reference.build_into(&v.center_re, &v.center_im, max_iter, frac_for_scale(v.scale));
            let skip = sa_skip(&mut reference, w, h, v.scale, max_iter);
            let plain_end =
                if reference.wild_from <= max_iter { reference.wild_from.saturating_sub(1) } else { max_iter };
            // δmax: the frame's largest |dc| — the merge rule's pixel-offset bound.
            let dmax = v.scale * ((w as f64 / 2.0).powi(2) + (h as f64 / 2.0).powi(2)).sqrt();
            let (loop_ms, full_ms) = loop_cost
                .iter()
                .find(|(l, _, _)| *l == *label)
                .map(|&(_, l, f)| (l, f))
                .unwrap_or((0.0, 1.0));
            println!(
                "BLM {label}: skip {skip}  plain_end {plain_end}  δmax {:.2e}  loop {loop_ms:.2} of {full_ms:.2} ms (loop share {:.1}%)",
                dmax,
                loop_ms / full_ms * 100.0,
            );
            let (half_w, half_h) = (w as f64 * 0.5, h as f64 * 0.5);
            // The true walk runs once per frame; the BLA walk per ε.
            let mut n = 0u64;
            let mut interior = 0u64;
            let mut sum_true = 0u64;
            let mut true_walk = Vec::with_capacity((w / 3) as usize * (h / 2) as usize);
            for y in (0..h).step_by(2) {
                let dcy = -(y as f64 - half_h) * v.scale;
                for x in (0..w).step_by(3) {
                    let dcx = (x as f64 - half_w) * v.scale;
                    let (sre, sim) = reference.seed(skip as usize);
                    let mut dre = sre * dcx - sim * dcy;
                    let mut dzi = sre * dcy + sim * dcx;
                    let mut esc = None;
                    for i in skip..plain_end {
                        let j = i as usize;
                        let zr = reference.z_re(j) + dre;
                        let zi = reference.z_im(j) + dzi;
                        if zr * zr + zi * zi > BAIL_SQUARED {
                            esc = Some(i);
                            break;
                        }
                        let rr2 = 2.0 * reference.z_re(j);
                        let ri2 = 2.0 * reference.z_im(j);
                        let ndre = rr2 * dre - ri2 * dzi + dre * dre - dzi * dzi + dcx;
                        let ndzi = rr2 * dzi + ri2 * dre + (dre + dre) * dzi + dcy;
                        dre = ndre;
                        dzi = ndzi;
                    }
                    n += 1;
                    match esc {
                        Some(e) => sum_true += (e - skip) as u64,
                        None => {
                            interior += 1;
                            sum_true += (plain_end - skip) as u64;
                        }
                    }
                    true_walk.push((dcx, dcy, esc));
                }
            }
            println!(
                "    samples {n}  interior {interior} ({:.1}%)  Σtrue {sum_true} (mean {:.1}/px)",
                interior as f64 / n as f64 * 100.0,
                sum_true as f64 / n as f64,
            );
            for (elabel, eps) in [("2^-24", 2f64.powi(-24)), ("1e-2 ", 1e-2)] {
                let levels = bla_table(&reference, plain_end, eps, dmax);
                let mut jumped = 0u64;
                let mut jumped_int = 0u64; // on pixels the true walk never escaped
                let mut exact = 0u64;
                let mut jumps = 0u64;
                let mut rej0 = 0u64; // first block decision at `skip` rejected
                let mut esc_px = 0u64;
                let mut esc_moved = 0u64; // BLA-walk escape ≠ true escape
                for &(dcx, dcy, esc) in &true_walk {
                    let (sre, sim) = reference.seed(skip as usize);
                    let mut ar = sre * dcx - sim * dcy;
                    let mut ai = sre * dcy + sim * dcx;
                    let mut i = skip as usize;
                    let pe = plain_end as usize;
                    let mut first = true;
                    let mut esc_bla = None::<usize>;
                    while i < pe {
                        let zr = reference.z_re(i) + ar;
                        let zi = reference.z_im(i) + ai;
                        if zr * zr + zi * zi > BAIL_SQUARED {
                            esc_bla = Some(i);
                            break;
                        }
                        let rem = pe - i;
                        // The longest aligned block that fits and is
                        // admitted. `r > 0` is load-bearing, not a formality:
                        // a zero-radius block admits `d2 <= 0`, and at the
                        // loop's start (skip 0) d2 *is* 0 — after-20's first
                        // BLM cut jumped every sample 256 steps through a
                        // strangled zero-radius block on that `0 <= 0`, landing
                        // on B·δc ~ 1e46 and "escaping" there (the 109,905 of
                        // 109,907 Δ-escapes). A radius of 0 means the merge
                        // rule strangled the block; it must never admit.
                        let mut k = levels.len() - 1;
                        while k > 0 {
                            let lenk = 1usize << k;
                            let admitted = (i & (lenk - 1)) == 0
                                && lenk <= rem
                                && (i >> k) < levels[k].len()
                                && levels[k][i >> k].r > 0.0
                                && ar * ar + ai * ai <= levels[k][i >> k].r * levels[k][i >> k].r;
                            if admitted {
                                break;
                            }
                            k -= 1;
                        }
                        let lenk = 1usize << k;
                        let blk = levels[k][i >> k];
                        let admitted = (i & (lenk - 1)) == 0
                            && lenk <= rem
                            && (i >> k) < levels[k].len()
                            && blk.r > 0.0
                            && ar * ar + ai * ai <= blk.r * blk.r;
                        // Room: the iterations the shipped loop actually ran
                        // for this pixel — the true escape (or plain_end). A
                        // jump that overshoots it is credited only to there:
                        // the runtime's boundary check can't see an escape it
                        // jumped over, and the drifted Δ̂ never fires the bail
                        // on an already-escaped pixel (the 265%-of-Σtrue
                        // first cut's artifact).
                        let room = esc.map_or(pe, |e| e as usize).saturating_sub(i);
                        if admitted && lenk > 1 {
                            let nr = blk.ar * ar - blk.ai * ai + blk.br * dcx;
                            let ni = blk.ar * ai + blk.ai * ar + blk.bi * dcx;
                            ar = nr;
                            ai = ni;
                            let credit = (lenk as u64).min(room as u64);
                            jumped += credit;
                            jumped_int += if esc.is_none() { credit } else { 0 };
                            jumps += 1;
                            i += lenk;
                        } else {
                            // The exact step: the shipped recurrence.
                            let j = i;
                            let rr2 = 2.0 * reference.z_re(j);
                            let ri2 = 2.0 * reference.z_im(j);
                            let ndre = rr2 * ar - ri2 * ai + ar * ar - ai * ai + dcx;
                            let ndzi = rr2 * ai + ri2 * ar + (ar + ar) * ai + dcy;
                            ar = ndre;
                            ai = ndzi;
                            exact += u64::from(room > 0);
                            i += 1;
                        }
                        if first {
                            rej0 += u64::from(!admitted);
                            first = false;
                        }
                    }
                    if esc.is_some() {
                        esc_px += 1;
                        esc_moved += u64::from(esc_bla.map(|e| e as u32) != esc);
                    }
                }
                let addr = jumped as f64 / sum_true as f64;
                // The ceiling: jumps free, the rest of the loop at its
                // measured cost — full minus the addressable loop share
                // (addr clamped: the walk's drift can credit past Σtrue).
                let best = full_ms - loop_ms.min(full_ms) * addr.min(1.0);
                println!(
                    "    ε {elabel}: jumped {jumped} ({:.1}% of Σtrue; interior mass {jumped_int})  \
                     exact {exact}  mean block {:.1}  first-decision rejected {:.1}%  \
                     esc {esc_px} (Δ-escape {esc_moved})  ceiling best {best:.2} ms ({:.2}x)",
                    addr * 100.0,
                    jumped as f64 / jumps.max(1) as f64,
                    rej0 as f64 / n as f64 * 100.0,
                    full_ms / best,
                );
            }
        }
        set_sa_skip(true);
    }

    /// Step-3 probe, re-cut at the step-9 v1 removal: the v2-only columns
    /// of the old v1-vs-v2 measurement (its v1 numbers are in the run log).
    /// Run with `cargo test --release -- --ignored fallback_probe --nocapture`.
    #[test]
    #[ignore]
    fn fallback_probe() {
        use std::time::Instant;

        // (1) powi with a varying exponent.
        let reps = 2_000_000u128;
        let mut sink = 0.0f64;
        let t0 = Instant::now();
        for i in 0..reps {
            sink += 2.0f64.powi(-((i % 300) as i32 + 1));
        }
        println!("powi varying: {:.2} ns (sink {sink})", t0.elapsed().as_secs_f64() * 1e9 / reps as f64);

        // (2) Full-budget interior pixel step, with/without to_f64.
        let frac = 118u32;
        let cx = FxN::from_f64(-1.0, frac);
        let cy = FxN::from_f64(0.2, frac);
        let reps = 200_000u128;
        let max_iter = 150u32;
        let mut bits = 0u64;

        let t0 = Instant::now();
        for r in 0..reps {
            let mut zx = FxN::zero(frac);
            let mut zy = FxN::zero(frac);
            let mut scratch = [0u64; MUL_LIMBS];
            let mut m = 0.0f64;
            let mut iter = 0u32;
            while iter < max_iter {
                let x2 = zx.sqr_into(&mut scratch);
                let y2 = zy.sqr_into(&mut scratch);
                m = x2.to_f64() + y2.to_f64();
                if m > 256.0 { break; }
                let zxy = zx.mul_into(&zy, &mut scratch);
                let next_x = x2.sub(&y2).add(&cx);
                zy = zxy.add(&zxy).add(&cy);
                zx = next_x;
                iter += 1;
            }
            bits ^= zx.to_f64().to_bits() ^ zy.to_f64().to_bits();
            bits ^= m.to_bits() ^ (iter as u64) ^ (r as u64);
        }
        let v2_full = t0.elapsed().as_secs_f64() * 1e9 / reps as f64 / max_iter as f64;

        let t0 = Instant::now();
        for r in 0..reps {
            let mut zx = FxN::zero(frac);
            let mut zy = FxN::zero(frac);
            let mut scratch = [0u64; MUL_LIMBS];
            let m = 0.0f64; // deliberately never computed — that's the point
            let mut iter = 0u32;
            while iter < max_iter {
                let x2 = zx.sqr_into(&mut scratch);
                let y2 = zy.sqr_into(&mut scratch);
                let zxy = zx.mul_into(&zy, &mut scratch);
                let next_x = x2.sub(&y2).add(&cx);
                zy = zxy.add(&zxy).add(&cy);
                zx = next_x;
                iter += 1;
            }
            bits ^= zx.to_f64().to_bits() ^ zy.to_f64().to_bits();
            bits ^= m.to_bits() ^ (iter as u64) ^ (r as u64);
        }
        let v2_notf64 = t0.elapsed().as_secs_f64() * 1e9 / reps as f64 / max_iter as f64;

        println!(
            "interior full-budget ns/step: {v2_full:.1} (no to_f64: {v2_notf64:.1}) (bits {bits:#x})"
        );

        // (3) Deep frac: single mul.
        let frac = 1184u32;
        let a = FxN::from_f64(-1.749_438_805_518_34, frac);
        let b = FxN::from_f64(6e-16, frac);
        let mut scratch = [0u64; MUL_LIMBS];
        let n = 500_000u128;
        let mut sink = 0u64;
        let t0 = Instant::now();
        for i in 0..n {
            sink ^= a.mul_into(&b, &mut scratch).to_f64().to_bits() ^ (i as u64);
        }
        let v2mul = t0.elapsed().as_secs_f64() * 1e9 / n as f64;
        println!("frac 1184 mul: {v2mul:.1} ns (sink {sink:#x})");

        // (4) The wild-centre direct frame: step count and timing.
        let view = View::new(-0.9, 0.3, crate::view::BASE_SCALE);
        let (w, h) = (128u32, 128u32);
        let reps = 5;
        let mut out = vec![0u32; (w * h) as usize];

        TEMP_STEPS.store(0, Ordering::Relaxed);
        render_direct(&view, w, h, &mut out);
        let steps = TEMP_STEPS.load(Ordering::Relaxed);
        let t0 = Instant::now();
        for _ in 0..reps {
            render_direct(&view, w, h, &mut out);
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;
        println!(
            "render_direct: {steps} steps, {ms:.3} ms ({:.1} ns/step)",
            ms * 1e6 / steps as f64,
        );
    }

    /// Measurement for the step-3 run log, re-cut at the step-9 v1 removal:
    /// the two standard frames single-threaded ([`render`]) vs through the
    /// app worker's shape — [`render_extents_in`] on a budget-sized pool
    /// (here 1 thread, so both columns are single-threaded and the pool
    /// must not change a pixel):
    ///
    /// - the deep interior frame, where the win is the truncated orbit;
    /// - a wild-centre frame, where interior pixels outlive the trust limit
    ///   and fall back to the direct tail.
    ///
    /// Run with `cargo test --release -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn scalar_path_measurement() {
        use rayon::ThreadPoolBuilder;
        let pool = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let (w, h) = (128u32, 128u32);
        let reps = 10;

        let frames = [
            ("deep interior", View::new(-0.95, 0.0, 1e-15)),
            ("wild centre (direct fallback)", View::new(-0.9, 0.3, crate::view::BASE_SCALE)),
        ];
        let mut orbit = ReferenceOrbitN::new();
        for (label, view) in frames {
            let mut a = vec![0u32; (w * h) as usize]; // pooled
            let mut b = vec![0u32; (w * h) as usize]; // single-threaded
            // Outcome mix: how much of the frame the crossover tail actually
            // carries.
            perturbation_stats();
            render_extents_in(&pool, &mut orbit, &view, view.scale, w, h, &mut a);
            let pooled_stats = perturbation_stats();
            render(&view, w, h, &mut b);
            let solo_stats = perturbation_stats();
            assert_eq!(a, b, "{label}: the pool changed pixels");

            let t0 = Instant::now();
            for _ in 0..reps {
                render_extents_in(&pool, &mut orbit, &view, view.scale, w, h, &mut a);
            }
            let pooled = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;

            let t0 = Instant::now();
            for _ in 0..reps {
                render(&view, w, h, &mut b);
            }
            let solo = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;

            println!(
                "{label} frame {}x{} (max_iter {}): pooled {:.3} ms vs single-threaded {:.3} ms (1-thread pool) | esc/inter/fb pooled {pooled_stats:?}, solo {solo_stats:?}",
                w,
                h,
                view.max_iter(),
                pooled,
                solo,
            );
        }
    }

    // --- Step 9: drag blit -------------------------------------------------

    /// `pan_shift` must realise the mapping `dst[x, y] = src[x + dx,
    /// y − dy]` exactly, and [`pan_strips`] must tile the area it leaves
    /// unwritten: the strips and the mapped body partition the frame with no
    /// gap and no overlap.
    #[test]
    fn pan_shift_and_strips_tile_the_frame() {
        let (w, h) = (7usize, 5usize);
        let src: Vec<u32> = (0..(w * h) as u32).map(|i| i.wrapping_mul(2654435761)).collect();
        for (dx, dy) in [
            (0, 0), (2, 1), (-2, 1), (2, -1), (-3, -2), (6, 0), (0, 4), (-6, 3), (1, 4), (-5, -4),
        ] {
            let mut dst = vec![u32::MAX; w * h];
            pan_shift(&src, &mut dst, w as u32, h as u32, dx, dy);
            let (horiz, vert) = pan_strips(dx, dy, w as u32, h as u32);

            let in_strip = |x: usize, y: usize| {
                horiz.as_ref().is_some_and(|r| r.rows.0 <= y && y < r.rows.1)
                    || vert.as_ref().is_some_and(|r| {
                        r.rows.0 <= y && y < r.rows.1 && r.cols.0 <= x && x < r.cols.1
                    })
            };
            let mut mapped = 0usize;
            for y in 0..h {
                for x in 0..w {
                    let sx = x as i64 + dx;
                    let sy = y as i64 - dy;
                    if sx >= 0 && sx < w as i64 && sy >= 0 && sy < h as i64 {
                        mapped += 1;
                        assert!(!in_strip(x, y), "(x={x}, y={y}) is both body and strip");
                        assert_eq!(
                            dst[y * w + x],
                            src[sy as usize * w + sx as usize],
                            "(dx={dx}, dy={dy}) at (x={x}, y={y})"
                        );
                    } else {
                        // Outside the mapping: a strip pixel, left for the
                        // render pass.
                        assert!(in_strip(x, y), "(dx={dx}, dy={dy}) at (x={x}, y={y}) neither body nor strip");
                    }
                }
            }
            // No gap, no overlap: strips + mapped body = the whole frame.
            let strip_px = horiz.map_or(0, |r| (r.cols.1 - r.cols.0) * (r.rows.1 - r.rows.0))
                + vert.map_or(0, |r| (r.cols.1 - r.cols.0) * (r.rows.1 - r.rows.0));
            assert_eq!(strip_px + mapped, w * h, "(dx={dx}, dy={dy}) strips + body ≠ frame");
        }
    }

    /// Render explicit sub-rectangles through [`render_impl`] into a sentinel
    /// buffer, with a fresh orbit, for the region/tiling exactness tests.
    fn render_regions_exact(
        pool: Option<&rayon::ThreadPool>,
        view: &View,
        w: u32,
        h: u32,
        regions: &[Region],
        direct: bool,
    ) -> (Vec<u32>, RenderMeta) {
        let mut orbit = ReferenceOrbitN::new();
        let mut out = vec![u32::MAX; (w * h) as usize];
        let (meta, _) = render_impl(
            view,
            view.scale,
            w,
            h,
            &mut out,
            direct,
            pool,
            &mut orbit,
            regions,
            None,
            None,
        );
        (out, meta)
    }

    /// A combined multi-region render must match rendering each region on
    /// its own (same pixels, same metadata, same summed outcome counters),
    /// and region order must keep any overlap's last-writer result.
    fn assert_combined_regions_match_separate(
        pool: &rayon::ThreadPool,
        view: &View,
        w: u32,
        h: u32,
        regions: &[Region],
        direct: bool,
    ) {
        let _ = perturbation_stats();
        let (combined, meta) = render_regions_exact(Some(pool), view, w, h, regions, direct);
        let combined_stats = perturbation_stats();
        let mut expected = vec![u32::MAX; (w * h) as usize];
        let mut expected_meta = None;
        let mut expected_stats = (0usize, 0usize, 0usize);
        for region in regions {
            let _ = perturbation_stats();
            let (buf, m) =
                render_regions_exact(Some(pool), view, w, h, std::slice::from_ref(region), direct);
            let s = perturbation_stats();
            expected_stats.0 += s.0;
            expected_stats.1 += s.1;
            expected_stats.2 += s.2;
            for y in region.rows.0..region.rows.1 {
                let start = y * w as usize;
                expected[start + region.cols.0..start + region.cols.1]
                    .copy_from_slice(&buf[start + region.cols.0..start + region.cols.1]);
            }
            expected_meta = Some(m);
        }
        assert_eq!(combined, expected, "combined regions changed pixels");
        assert_eq!(meta, expected_meta.unwrap(), "combined regions changed metadata");
        assert_eq!(combined_stats, expected_stats, "combined regions changed outcome counts");
    }

    #[test]
    fn combined_regions_match_separate_region_renders_exact() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _globals = TestGlobals;
        set_adaptive_norm(true);
        set_analytic_interior(true);
        set_sa_skip(false);
        set_simd_groups(true);
        use rayon::ThreadPoolBuilder;
        let pool = ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        let views = [
            View::new(0.3221, 0.0493, crate::view::BASE_SCALE),
            View::new(0.0, 0.0, crate::view::BASE_SCALE),
            View::default(),
        ];
        let sizes = [(67u32, 23u32), (129, 37), (31, 17)];
        let pans = [(1i64, 0i64), (0, 1), (1, 1), (-1, 1), (5, -3), (-7, 4), (12, -9), (0, -2)];
        for view in &views {
            for &(w, h) in &sizes {
                for &(dx, dy) in &pans {
                    let (horizontal, vertical) = pan_strips(dx, dy, w, h);
                    let regions: Vec<Region> = [horizontal, vertical].into_iter().flatten().collect();
                    if regions.is_empty() {
                        continue;
                    }
                    assert_combined_regions_match_separate(&pool, view, w, h, &regions, false);
                }
            }
        }
        // More than two regions (row-disjoint bands with different column
        // spans), plus an overlapping pair whose later region must win.
        let (w, h) = (97u32, 29u32);
        let view = View::new(0.3221, 0.0493, crate::view::BASE_SCALE);
        let bands = [
            Region { cols: (0, 97), rows: (0, 3) },
            Region { cols: (11, 83), rows: (3, 17) },
            Region { cols: (20, 97), rows: (17, 29) },
        ];
        assert_combined_regions_match_separate(&pool, &view, w, h, &bands, false);
        let overlap = [
            Region { cols: (10, 60), rows: (2, 6) },
            Region { cols: (30, 80), rows: (4, 5) },
        ];
        assert_combined_regions_match_separate(&pool, &view, w, h, &overlap, false);
    }

    #[test]
    fn column_tiling_matches_untiled_group_and_scalar_renders() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _globals = TestGlobals;
        set_adaptive_norm(true);
        set_analytic_interior(true);
        set_sa_skip(false);
        use rayon::ThreadPoolBuilder;
        // One thread never column-tiles; eight threads tile the short rows.
        let pool1 = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let pool8 = ThreadPoolBuilder::new().num_threads(8).build().unwrap();
        let (w, h) = (301u32, 41u32);
        let regions_cases: Vec<Vec<Region>> = vec![
            // One full-width row (horizontal drag strip).
            vec![Region { cols: (0, w as usize), rows: (0, 1) }],
            // Non-8-aligned left edge, short row band.
            vec![Region { cols: (133, w as usize), rows: (5, 9) }],
            // The actual two-strip pan shape: tiled horizontal strip, narrow
            // untiled vertical strip.
            vec![
                Region { cols: (0, w as usize), rows: (0, 1) },
                Region { cols: (w as usize - 16, w as usize), rows: (1, h as usize) },
            ],
            // Another odd column start with a shorter span.
            vec![Region { cols: (17, w as usize), rows: (10, 14) }],
        ];
        let views = [
            View::new(0.3221, 0.0493, crate::view::BASE_SCALE),
            View::new(0.0, 0.0, crate::view::BASE_SCALE),
        ];
        let mut saw_interior = false;
        for groups_on in [true, false] {
            set_simd_groups(groups_on);
            for view in &views {
                for regions in &regions_cases {
                    let _ = perturbation_stats();
                    let (untiled, meta_untiled) =
                        render_regions_exact(Some(&pool1), view, w, h, regions, false);
                    let stats_untiled = perturbation_stats();
                    let (tiled, meta_tiled) =
                        render_regions_exact(Some(&pool8), view, w, h, regions, false);
                    let stats_tiled = perturbation_stats();
                    assert_eq!(tiled, untiled, "groups={groups_on}: tiling changed pixels");
                    assert_eq!(meta_tiled, meta_untiled);
                    assert_eq!(stats_tiled, stats_untiled, "groups={groups_on}: tiling changed counts");
                    saw_interior |= stats_tiled.1 > 0;
                }
            }
        }
        assert!(saw_interior, "expected shallow views to exercise analytic interior preclassification");
        // The direct path uses the same shifted column coordinates.
        set_simd_groups(true);
        let (dw, dh) = (301u32, 3u32);
        let direct_region = [Region { cols: (0, dw as usize), rows: (0, 1) }];
        let view = View::new(0.3221, 0.0493, crate::view::BASE_SCALE);
        let _ = perturbation_stats();
        let (direct_untiled, meta_untiled) =
            render_regions_exact(Some(&pool1), &view, dw, dh, &direct_region, true);
        let (direct_tiled, meta_tiled) =
            render_regions_exact(Some(&pool8), &view, dw, dh, &direct_region, true);
        assert_eq!(direct_tiled, direct_untiled, "direct path tiling changed pixels");
        assert_eq!(meta_tiled, meta_untiled);
        assert_eq!(perturbation_stats(), (0, 0, 0));
    }

    /// The pooled row-copy path used by `render_impl` (above the parallel
    /// threshold) must produce the same translated framebuffer as the serial
    /// [`pan_shift`], bit for bit.
    #[test]
    fn pooled_pan_shift_matches_serial() {
        let (w, h) = (512u32, 512u32);
        let src: Vec<u32> = (0..w * h).map(|i| i.wrapping_mul(2654435761)).collect();
        use rayon::ThreadPoolBuilder;
        let pool = ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        for &(dx, dy) in &[(0, 0), (1, 0), (0, 1), (7, -5), (-13, 9), (300, -400)] {
            let mut serial = vec![u32::MAX; (w * h) as usize];
            let mut pooled = vec![u32::MAX; (w * h) as usize];
            pan_shift(&src, &mut serial, w, h, dx, dy);
            pan_shift_in(&src, &mut pooled, w, h, dx, dy, Some(&pool));
            assert_eq!(pooled, serial, "(dx={dx}, dy={dy})");
        }
    }

    /// Step 9 parity: a drag frame must be indistinguishable from a full
    /// re-render of the panned view. Pan by whole screen pixels, render
    /// through [`render_blit_in`] (translate + exposed edge strips through
    /// the normal path), and compare against the full render at the parity
    /// tolerance (≥ 99.9% within 2/channel). The blitted pixels are exact
    /// copies of the previous frame's — same step, hence same depth and
    /// palette — and the strips come out of the ordinary path, so this is
    /// really testing the geometry, not new shading.
    #[test]
    fn drag_blit_matches_full_render() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // The series-approximation seed is pinned off: blit and full render
        // may probe different skips (different centres), and the seed's
        // δ² flips would then differ between the two renders — this test
        // checks the blit geometry, not the seed (see `sa_seed_matches_unseeded`).
        set_sa_skip(false);
        use rayon::ThreadPoolBuilder;
        let pool = ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        let (w, h) = (96u32, 64u32);
        let views = [
            // Cardioid boundary at BASE_SCALE: escape counts vary widely.
            View::new(0.3221, 0.0493, crate::view::BASE_SCALE),
            // Deep triple-spiral target: crossover-heavy frame.
            View::new(-1.749_438_805_518_34, 6e-16, 1e-12),
        ];
        for view in views {
            for &(dpx, dpy) in &[(7.0f64, -5.0), (-3.0, 9.0), (4.0, 0.0), (0.0, -6.0)] {
                // View::pan moves the centre by (dpx · scale, −dpy · scale):
                // the frame content shifts by exactly (dpx, −dpy) pixels, and
                // the blit mapping is new(x, y) = old(x + dpx, y + dpy)… i.e.
                // dx = dpx, dy = −dpy.
                let mut panned = view.clone();
                panned.pan(dpx, dpy);
                let mut prev = vec![0u32; (w * h) as usize];
                let mut full = vec![0u32; (w * h) as usize];
                let mut blitted = vec![0u32; (w * h) as usize];
                let prev_meta = render(&view, w, h, &mut prev);
                render(&panned, w, h, &mut full);
                let mut orbit = ReferenceOrbitN::new();
                render_blit_in(&pool, &mut orbit, &panned, view.scale, w, h, &prev, prev_meta, dpx as i64, (-dpy) as i64, &mut blitted);
                let frac = near_fraction(&blitted, &full);
                assert!(
                    frac > 0.999,
                    "scale {}, pan ({dpx}, {dpy}): the blit matched the full render on only {:.4}%",
                    view.scale,
                    frac * 100.0,
                );
            }
        }
        set_sa_skip(true);
    }

    /// BLA's adoption gate: the shipping question the probe earned,
    /// measured. Per frame — the seven profile frames at 720p in the app
    /// regime (the worker's pool shape, reused orbit, shipped SA and
    /// retirement, `bla_probe`'s BLP method): the reference's shape
    /// (skip, plain_end, δmax, table levels, `admits_jumps`), full-res
    /// exact/near of BLA-on vs BLA-off, rotated nine-render blocks of
    /// off / on (shipping ε) / on (honest ε=2⁻²⁴) / off₂ with the two
    /// off columns' spread as the noise floor, and the counted trip cut.
    ///
    /// Run with `cargo test --release -- --ignored bla_sweep --nocapture`.
    #[test]
    #[ignore]
    fn bla_sweep() {
        use rayon::ThreadPoolBuilder;
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (w, h) = (1280u32, 720u32);
        let nproc = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).clamp(2, 32);
        let pool = ThreadPoolBuilder::new().num_threads(nproc).build().unwrap();
        let mut orbit = ReferenceOrbitN::new();
        let mut after20 = View::default();
        for _ in 0..20 {
            after20.zoom_at(1.0 / 1.3, 353.0, 360.0, w, h);
        }
        let frames: [(&str, View); 7] = [
            ("spiral 1e-12", View::new(-1.749_438_805_518_34, 6e-16, 1e-12)),
            ("spiral 1e-18", View::new(-1.749_438_805_518_34, 6e-16, 1e-18)),
            ("spiral 1e-24", View::new(-1.749_438_805_518_34, 6e-16, 1e-24)),
            ("after 20 notches", after20),
            ("cardioid boundary", View::new(0.3221, 0.0493, crate::view::BASE_SCALE)),
            ("seahorse valley", View::new(-0.75, 0.1, crate::view::BASE_SCALE)),
            ("periodic interior 1e-15", View::new(-1.0, 0.0, 1e-15)),
        ];
        let mut a = vec![0u32; (w * h) as usize];
        let mut b = vec![0u32; (w * h) as usize];
        const ROUNDS: usize = 51;
        // Counting off between frames: the lane counters are atomic RMWs
        // per group — the 0.3 ms-on-256² measurement makes them 10× frame
        // time at 720p — and the parity, timing, and counted renders
        // would otherwise all accumulate into the counted pair's drains.
        let _ = crate::simd::lane_iters();
        for (label, v) in &frames {
            let max_iter = v.max_iter();
            let mut reference = ReferenceOrbitN::new();
            reference.build_into(&v.center_re, &v.center_im, max_iter, frac_for_scale(v.scale));
            let skip = sa_skip(&mut reference, w, h, v.scale, max_iter);
            let plain_end =
                if reference.wild_from <= max_iter { reference.wild_from.saturating_sub(1) } else { max_iter };
            let dmax = v.scale * ((w as f64 / 2.0).powi(2) + (h as f64 / 2.0).powi(2)).sqrt();
            let mut t = crate::orbit::BlaTable::default();
            t.build(&reference, plain_end, BLA_EPS, dmax);
            let admits = t.admits_jumps();
            // Full-res parity first: the two columns' renders, compared.
            set_bla(false);
            render_extents_in(&pool, &mut orbit, v, v.scale, w, h, &mut a);
            set_bla(true);
            render_extents_in(&pool, &mut orbit, v, v.scale, w, h, &mut b);
            let exact = a.iter().zip(&b).filter(|(x, y)| x == y).count() as f64 / a.len() as f64;
            let near = near_fraction(&a, &b);
            // Timing in rotated nine-render blocks. Per-render
            // round-robin was the first scheme and it read badly (a
            // column's times bounced with its neighbour's); nine-render
            // sequential blocks let each column settle, the column order
            // rotates per round so no column is always adjacent to the
            // same neighbour, min + median per column. Four columns:
            // off, on at the shipping ε, on at the honest ε=2⁻²⁴ (the
            // override's column — the probe's honest radius), off₂ —
            // the two off columns' spread is the noise floor.
            // (A label trap cost an afternoon here: `set_bla(col != 1)`
            // maps col 0 — "off" — to *true*. The mislabelled columns
            // read as a mysterious bimodality; the columns were simply
            // on and off, inverted.)
            let mut mins = [f64::MAX; 4];
            let mut meds: [Vec<f64>; 4] = std::array::from_fn(|_| Vec::with_capacity(ROUNDS));
            for r in 0..ROUNDS {
                for k in 0..4 {
                    let col = (r + k) % 4;
                    set_bla(col == 1 || col == 2);
                    set_bla_eps(if col == 2 { Some(2f64.powi(-24)) } else { None });
                    for _ in 0..9 {
                        let t0 = Instant::now();
                        render_extents_in(
                            &pool,
                            &mut orbit,
                            v,
                            v.scale,
                            w,
                            h,
                            if col == 1 || col == 2 { &mut b } else { &mut a },
                        );
                        let ms = t0.elapsed().as_secs_f64() * 1e3;
                        mins[col] = mins[col].min(ms);
                        if k == 0 {
                            meds[col].push(ms);
                        }
                    }
                }
            }
            set_bla(true);
            set_bla_eps(None);
            for m in &mut meds {
                m.sort_by(f64::total_cmp);
            }
            let floor = (mins[0].max(mins[3]) - mins[0].min(mins[3])) / mins[0].min(mins[3]) * 100.0;
            // The counted trip cut: the two renders alone counted (the
            // drain above turns counting off, these two turn it on and
            // off again; `group_iters` drains without disabling).
            crate::simd::set_lane_iters(true);
            set_bla(false);
            render_extents_in(&pool, &mut orbit, v, v.scale, w, h, &mut a);
            let trips_off = crate::simd::group_iters();
            set_bla(true);
            render_extents_in(&pool, &mut orbit, v, v.scale, w, h, &mut b);
            let trips_on = crate::simd::group_iters();
            let _ = crate::simd::lane_iters();
            println!(
                "BLS {label:<22} skip {skip:>3}  plain_end {plain_end:>5}  δmax {dmax:.2e}  \
                 levels {}  admits {admits:<5}  trips {trips_off} → {trips_on} ({:.3}x)",
                t.levels().len(),
                trips_off as f64 / trips_on.max(1) as f64,
            );
            let med = |c: usize| meds[c][meds[c].len() / 2];
            println!(
                "    off  min {:>6.2}  med {:>6.2} | on   min {:>6.2}  med {:>6.2} | ε2⁻²⁴ min {:>6.2}  med {:>6.2} | off2 min {:>6.2}  \
                 | noise ±{floor:.1}%  ratios {:.3}x / {:.3}x  | exact {exact:.4}%  near {near:.4}%",
                mins[0],
                med(0),
                mins[1],
                med(1),
                mins[2],
                med(2),
                mins[3],
                mins[0] / mins[1],
                mins[0] / mins[2],
            );
        }
        set_bla(true);
        set_bla_eps(None);
    }

    /// davidbau's adaptive per-pixel scaling — probe. The backlog bullet
    /// ("the banding idea with the estimate done per pixel instead of per
    /// group") is the survey's framing; the mechanism itself, from
    /// github.com/davidbau/mandelbrot's `docs/ADAPTIVE-SCALING.md` (the
    /// `GpuAdaptiveBoard`/`GlAdaptiveBoard` boards), is **not an estimator
    /// at all**: it is per-pixel *range* management. Each pixel stores its
    /// delta as δ_actual = δ_stored × 2^scale with an integer per-pixel
    /// exponent, rescaling (halve δ_stored, scale += 1) whenever
    /// |δ_stored| > 2 — so a **float32** perturbation loop keeps
    /// representing its delta from ~10⁻⁴⁰ up to escape, where a fixed
    /// global scale underflows and escape detection fails. It buys correct
    /// escape detection past 10³⁰ zoom at ~10–20% compute overhead and
    /// **zero iteration savings** — the same family as Mandala's floatexp
    /// warm-up, and the same problem zooman answers structurally: the delta
    /// loop is f64 down to [`F64_DELTA_FLOOR`] and everything below it runs
    /// on FxN fixed-point, whose grid grows with depth. Like the BLA probe
    /// before it ("binary large orbit" was a garbled note too), the first
    /// job is to name the mechanism; then to measure what it could address
    /// against the post-BLA residue. Four sections over the frame set:
    ///
    /// - **PPB re-baseline** — the seven profile frames at 720p in the app
    ///   regime (the worker's pool shape, reused orbit), shipped columns
    ///   only now (BLA ships on the default): ship / ship2 interleaved
    ///   round-robin min-of-51, the identical-render pair stating the noise
    ///   floor. These are the numbers everything after is measured against.
    /// - **PPR residue** — the post-BLA residue on the four deep frames
    ///   (1e-12, 1e-18, 1e-24, after-20): the frame's BLA table state
    ///   (levels, admits), counted trips/lane-iters/survivors/outcomes BLA
    ///   off vs on, the trap floors as BLA leaves them (interleaved
    ///   min-of-21 single-threaded), and BLA on/off timings min-of-9.
    /// - **PPS per-lane story** — what per-pixel adaptivity would buy over
    ///   the shipped per-lane machinery, from true walks (every 9th row,
    ///   every column, from the seed state): each 8-lane group gets the
    ///   *old banding estimator's* cap on its own sample pixel (the
    ///   mechanism this bullet names, ride-free), and the report is the
    ///   per-lane one — how many lanes outlived their cap and by how much,
    ///   the lane-iters above the cap (a per-pixel cap's ceiling), the
    ///   groups' removal spread, and the same walk's **δ dynamic range**
    ///   against the f64/f32 floors (the actual davidbau model: which
    ///   frames' deltas ever reach the range the mechanism exists for).
    /// - **PPM model** — both readings priced against PPR's loop cost:
    ///   the range reading (addressable = frames whose deltas underflow —
    ///   per the backlog note a fresh serial scan is pre-judged dead, but
    ///   the mechanism's estimate-free truth needs no scan at all) and the
    ///   cap reading (addr = iters-above-cap / Σtrue, the BLM ceiling
    ///   formula).
    ///
    /// Run with `cargo test --release -- --ignored ppx_probe --nocapture`.
    #[test]
    #[ignore]
    fn ppx_probe() {
        use rayon::ThreadPoolBuilder;
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (w, h) = (1280u32, 720u32);
        // The app's pool: `spawn_render_worker`'s starting size.
        let nproc = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).clamp(2, 32);
        let pool = ThreadPoolBuilder::new().num_threads(nproc).build().unwrap();
        let mut orbit = ReferenceOrbitN::new();
        let mut after20 = View::default();
        for _ in 0..20 {
            after20.zoom_at(1.0 / 1.3, 353.0, 360.0, w, h);
        }
        let frames: [(&str, View); 7] = [
            ("spiral 1e-12", View::new(-1.749_438_805_518_34, 6e-16, 1e-12)),
            ("spiral 1e-18", View::new(-1.749_438_805_518_34, 6e-16, 1e-18)),
            ("spiral 1e-24", View::new(-1.749_438_805_518_34, 6e-16, 1e-24)),
            ("after 20 notches", after20.clone()),
            ("cardioid boundary", View::new(0.3221, 0.0493, crate::view::BASE_SCALE)),
            ("seahorse valley", View::new(-0.75, 0.1, crate::view::BASE_SCALE)),
            ("periodic interior 1e-15", View::new(-1.0, 0.0, 1e-15)),
        ];
        let mut buf = vec![0u32; (w * h) as usize];

        // ---- PPB: the re-baseline. Both columns are the shipped frame —
        // ship (col 0) and ship2 (col 1), the identical-render pair whose
        // spread is the noise floor (BLP's method, minus the SA-off column:
        // the seed's standing is `bla_probe`'s, and nothing since moved it).
        // Column labels at every print: col 0 = ship, col 1 = ship2. ----
        println!("PPB re-baseline: 720p, pool {nproc}t, ship / ship2 interleaved (both shipped):");
        const ROUNDS: usize = 51;
        for (label, v) in &frames {
            let mut mins = [f64::MAX; 2];
            let mut meds: [Vec<f64>; 2] = std::array::from_fn(|_| Vec::with_capacity(ROUNDS));
            for _ in 0..ROUNDS {
                for col in 0..2 {
                    // Both columns shipped: no flag flips, only the buffer.
                    let t0 = Instant::now();
                    render_extents_in(&pool, &mut orbit, v, v.scale, w, h, &mut buf);
                    let ms = t0.elapsed().as_secs_f64() * 1e3;
                    mins[col] = mins[col].min(ms);
                    meds[col].push(ms);
                }
            }
            for m in &mut meds {
                m.sort_by(f64::total_cmp);
            }
            let floor = (mins[0].max(mins[1]) - mins[0].min(mins[1])) / mins[0].min(mins[1]) * 100.0;
            println!(
                "PPB {label:<22} ship {:>6.2} ms  ship2 {:>6.2} ms  noise ±{floor:>4.1}%  \
                 med {:>6.2} / {:>6.2}",
                mins[0],
                mins[1],
                meds[0][ROUNDS / 2],
                meds[1][ROUNDS / 2],
            );
        }

        // ---- PPR: the post-BLA residue on the four deep frames. Counted
        // renders (BLA off then on — the trip cut the jump leaves), trap
        // floors as BLA leaves them, and the single-threaded BLA pair. The
        // loop cost ((t3−t1) and t0) feeds PPM's ceilings. ----
        println!("PPR residue: trap floors (interleaved min-of-21, 1 thread) + BLA on/off counters:");
        let dissect: [(&str, View); 4] = [
            ("1e-12", View::new(-1.749_438_805_518_34, 6e-16, 1e-12)),
            ("1e-18", View::new(-1.749_438_805_518_34, 6e-16, 1e-18)),
            ("1e-24", View::new(-1.749_438_805_518_34, 6e-16, 1e-24)),
            ("after 20", after20.clone()),
        ];
        let trap_names = ["t2 setup     ", "t1 loop-floor", "t4 first-rm ", "t3 no-tail   ", "t0 full     "];
        let mut loop_cost: Vec<(&str, f64, f64)> = Vec::new();
        let groups_total = (w / 8) * h;
        for (label, v) in &dissect {
            let max_iter = v.max_iter();
            let mut reference = ReferenceOrbitN::new();
            reference.build_into(&v.center_re, &v.center_im, max_iter, frac_for_scale(v.scale));
            let skip = sa_skip(&mut reference, w, h, v.scale, max_iter);
            let plain_end =
                if reference.wild_from <= max_iter { reference.wild_from.saturating_sub(1) } else { max_iter };
            let dmax = v.scale * ((w as f64 / 2.0).powi(2) + (h as f64 / 2.0).powi(2)).sqrt();
            // The frame's table state as the loops see it.
            let mut t = crate::orbit::BlaTable::default();
            t.build(&reference, plain_end, BLA_EPS, dmax);
            let admits = t.admits_jumps();
            // Counted renders, BLA off then on: trips, lane-iters,
            // survivors, outcome mix.
            let _ = perturbation_stats();
            set_bla(false);
            crate::simd::set_lane_iters(true);
            render(v, w, h, &mut buf);
            let (lanes_off, trips_off, surv_off) =
                (crate::simd::lane_iters(), crate::simd::group_iters(), crate::simd::survivors());
            set_bla(true);
            crate::simd::set_lane_iters(true);
            render(v, w, h, &mut buf);
            let (lanes_on, trips_on, surv_on) =
                (crate::simd::lane_iters(), crate::simd::group_iters(), crate::simd::survivors());
            let outcomes = perturbation_stats();
            // Trap floors, interleaved across the five levels (BLA on —
            // the shipped configuration the dissection reads).
            let traps = [2u32, 1, 4, 3, 0];
            render(v, w, h, &mut buf); // warm
            const TROUNDS: usize = 21;
            let mut tmin = [f64::MAX; 5];
            for _ in 0..TROUNDS {
                for (i, &t) in traps.iter().enumerate() {
                    crate::simd::set_group_trap(t);
                    let t0 = Instant::now();
                    render(v, w, h, &mut buf);
                    tmin[i] = tmin[i].min(t0.elapsed().as_secs_f64() * 1e3);
                }
            }
            crate::simd::set_group_trap(0);
            // BLA on/off, interleaved min-of-9, single-threaded.
            let mut bla = [f64::MAX; 2];
            for _ in 0..9 {
                for (j, slot) in bla.iter_mut().enumerate() {
                    set_bla(j == 0);
                    let t0 = Instant::now();
                    render(v, w, h, &mut buf);
                    *slot = (*slot).min(t0.elapsed().as_secs_f64() * 1e3);
                }
            }
            set_bla(true);
            let full = tmin[4];
            let seg = [tmin[0], tmin[1] - tmin[0], tmin[2] - tmin[1], tmin[3] - tmin[2], tmin[4] - tmin[3]];
            println!(
                "PPR {label}: max_iter {max_iter}  wild {}  period {:?}  skip {skip}  δmax {dmax:.2e}  \
                 levels {}  admits {admits:<5}  esc/inter/fb {outcomes:?}",
                reference.wild_from,
                reference.period,
                t.levels().len(),
            );
            println!(
                "    BLA off: lanes {lanes_off}  trips/group {:.1}  surv {surv_off}   \
                 BLA on: lanes {lanes_on}  trips/group {:.1}  surv {surv_on}  \
                 (trips {:.3}x  lanes {:.3}x cut)",
                trips_off as f64 / groups_total as f64,
                trips_on as f64 / groups_total as f64,
                trips_off as f64 / trips_on.max(1) as f64,
                lanes_off as f64 / lanes_on.max(1) as f64,
            );
            for i in 0..5 {
                println!(
                    "     {} {:>7.2} ms  {:>5.1}%",
                    trap_names[i],
                    tmin[i],
                    tmin[i] / full * 100.0,
                );
            }
            println!(
                "     split: setup {:.1}%  seed+overhead {:.1}%  to-first-removal {:.1}%  \
                 mid-flight {:.1}%  tail {:.1}%   |  BLA off {bla_off:.2} / on {bla_on:.2} ms \
                 (1-thread {ratio:.2}x)",
                seg[0] / full * 100.0,
                seg[1] / full * 100.0,
                seg[2] / full * 100.0,
                seg[3] / full * 100.0,
                seg[4] / full * 100.0,
                bla_off = bla[1],
                bla_on = bla[0],
                ratio = bla[1] / bla[0],
            );
            loop_cost.push((label, tmin[3] - tmin[1], full));
        }
        set_bla(true);

        // ---- PPS + PPM: the per-lane story, the range model, and the
        // pricing — one strided walk per frame carrying all three. Every
        // 9th row, every column, from the seed state (BLA changes the trip
        // structure, not a lane's true escape step — the walk states the
        // denominator the loops run against). Each 8-lane group takes the
        // OLD banding estimator's cap on its own sample pixel (the
        // per-pixel-estimate reading of the bullet, riding no scan at all:
        // the walk *is* the estimate source), the same walk tracks the
        // delta's dynamic range — davidbau's actual subject — and PPM
        // prices both readings against PPR's loop cost. ----
        println!("PPS/PPM per-lane story + range model + pricing: true walks, every 9th row, all columns:");
        for (label, v) in &dissect {
            let max_iter = v.max_iter();
            let mut reference = ReferenceOrbitN::new();
            reference.build_into(&v.center_re, &v.center_im, max_iter, frac_for_scale(v.scale));
            let skip = sa_skip(&mut reference, w, h, v.scale, max_iter);
            let plain_end =
                if reference.wild_from <= max_iter { reference.wild_from.saturating_sub(1) } else { max_iter };
            let (half_w, half_h) = (w as f64 * 0.5, h as f64 * 0.5);
            let (sre, sim) = reference.seed(skip as usize);

            let mut n = 0u64;
            let mut interior = 0u64;
            let mut r_driven = 0u64; // escapes where |R| alone is past bail
            let mut sum_true = 0u64;
            // The range model: δ² at every step the loop tests (seed state
            // included), positive minimum and maximum.
            let mut min_d2 = f64::MAX;
            let mut max_d2 = 0f64;
            // Per-frame tallies.
            let mut groups = 0u64;
            let mut groups_over = 0u64; // any lane past its cap
            let mut groups_interior = 0u64; // a lane ran out the budget
            let mut late_samples = 0u64; // the estimator said EST_LATE
            let mut lanes_over = 0u64; // removal step past the cap
            let mut lanes_over_esc = 0u64; // ... of which escaped (the rest interior)
            let mut iters_over = 0u64; // lane-iters above the cap
            let mut iters_over_esc = 0u64;
            let mut overshoots: Vec<u32> = Vec::new();
            // The stagger the caps were built to trim: per group, the
            // removal-step spread.
            let mut spread_sum = 0f64;
            let mut spread_max = 0u32;
            let mut lane_r = [0u32; 8];

            for row in (0..h).step_by(9) {
                let dcy = -(row as f64 - half_h) * v.scale;
                for x in 0..w {
                    let dcx = (x as f64 - half_w) * v.scale;
                    let mut dre = sre * dcx - sim * dcy;
                    let mut dzi = sre * dcy + sim * dcx;
                    let d0 = dre * dre + dzi * dzi;
                    if d0 > 0.0 {
                        min_d2 = min_d2.min(d0);
                    }
                    max_d2 = max_d2.max(d0);
                    let mut esc = None;
                    let mut r_bail = false;
                    for i in skip..plain_end {
                        let j = i as usize;
                        let zr = reference.z_re(j) + dre;
                        let zi = reference.z_im(j) + dzi;
                        let d2 = dre * dre + dzi * dzi;
                        if d2 > 0.0 {
                            min_d2 = min_d2.min(d2);
                        }
                        max_d2 = max_d2.max(d2);
                        if zr * zr + zi * zi > BAIL_SQUARED {
                            // The reference's own |R|² at the escape step:
                            // past bail means the lane escaped because the
                            // reference blew up, not because its delta grew.
                            r_bail = reference.z_re(j).powi(2) + reference.z_im(j).powi(2) > BAIL_SQUARED;
                            esc = Some(i);
                            break;
                        }
                        let rr2 = 2.0 * reference.z_re(j);
                        let ri2 = 2.0 * reference.z_im(j);
                        let ndre = rr2 * dre - ri2 * dzi + dre * dre - dzi * dzi + dcx;
                        let ndzi = rr2 * dzi + ri2 * dre + (dre + dre) * dzi + dcy;
                        dre = ndre;
                        dzi = ndzi;
                    }
                    let r = esc.unwrap_or(plain_end);
                    lane_r[x as usize % 8] = r;
                    n += 1;
                    sum_true += (r - skip) as u64;
                    match esc {
                        None => interior += 1,
                        Some(_) => r_driven += u64::from(r_bail),
                    }
                    if x % 8 == 7 {
                        // The group's cap: the old estimator on the group's
                        // own sample pixel (PREPASS_SAMPLE_OFFSET in).
                        let col = (x / 8) * 8 + PREPASS_SAMPLE_OFFSET as u32;
                        let sdcx = (col as f64 - half_w) * v.scale;
                        let est = estimate_escape(&reference, sdcx, dcy, plain_end, PREPASS_CAP);
                        let cap = if est == EST_LATE {
                            late_samples += 1;
                            max_iter
                        } else {
                            (est + 1 + BANDING_MARGIN).min(max_iter)
                        };
                        groups += 1;
                        let mut has_over = false;
                        let (mut gmax, mut gmin) = (skip, u32::MAX);
                        let mut has_int = false;
                        for &r in &lane_r {
                            gmax = gmax.max(r);
                            gmin = gmin.min(r);
                            has_int |= r >= plain_end;
                            if r > cap {
                                has_over = true;
                                lanes_over += 1;
                                let over = (r - cap) as u64;
                                iters_over += over;
                                overshoots.push(r - cap);
                                if r < plain_end {
                                    lanes_over_esc += 1;
                                    iters_over_esc += over;
                                }
                            }
                        }
                        groups_over += u64::from(has_over);
                        groups_interior += u64::from(has_int);
                        spread_sum += (gmax - gmin) as f64;
                        spread_max = spread_max.max(gmax - gmin);
                    }
                }
            }
            overshoots.sort_unstable();
            let med_over = overshoots.iter().copied().nth(overshoots.len() / 2).unwrap_or(0);

            println!(
                "PPS {label}: samples {n}  interior {interior} ({:.1}%)  R-driven escapes \
                 {:.1}% of escapers  Σtrue {sum_true}  removal spread mean {:.1} max {spread_max}",
                interior as f64 / n as f64 * 100.0,
                r_driven as f64 / (n - interior).max(1) as f64 * 100.0,
                spread_sum / groups.max(1) as f64,
            );
            println!(
                "    cap story: EST_LATE samples {:.1}%  groups with an interior lane {:.1}%  \
                 groups with a lane over cap {:.1}% ({}/{})  lanes over cap {lanes_over} \
                 ({:.2}% — esc {lanes_over_esc})  lane-iters over cap {iters_over} \
                 ({:.2}% of Σtrue; esc share {iters_over_esc})  median overshoot {med_over}",
                late_samples as f64 / groups.max(1) as f64 * 100.0,
                groups_interior as f64 / groups.max(1) as f64 * 100.0,
                groups_over as f64 / groups.max(1) as f64 * 100.0,
                groups_over,
                groups,
                lanes_over as f64 / n as f64 * 100.0,
                iters_over as f64 / sum_true.max(1) as f64 * 100.0,
            );
            println!(
                "    range: |δ| max {:.2e}  min positive {:.2e}  → f64 normal floor 2.2e-308 \
                 sits {:.0} decades below, f32's 1.2e-38 {:.0} below (davidbau's problem zone)",
                max_d2.sqrt(),
                min_d2.sqrt(),
                (min_d2.sqrt() / 2.2e-308).log10(),
                (min_d2.sqrt() / 1.2e-38).log10(),
            );

            // PPM: both readings priced against PPR's loop cost. The range
            // reading's addressable set is the frames whose deltas underflow
            // the delta loop's storage — step < F64_DELTA_FLOOR sends the
            // frame to FxN outright, and a frame's own deltas live within
            // its step's neighborhood of it; the cap reading is the
            // walk's over-cap share (BLM's formula: jumps free, the rest
            // of the loop at its measured cost).
            let (loop_ms, full_ms) = loop_cost
                .iter()
                .find(|(l, _, _)| *l == *label)
                .map(|&(_, l, f)| (l, f))
                .unwrap_or((0.0, 1.0));
            let under_floor = v.scale < F64_DELTA_FLOOR;
            let addr = (iters_over as f64 / sum_true.max(1) as f64).min(1.0);
            let best = full_ms - loop_ms.min(full_ms) * addr;
            println!(
                "    PPM {label}: loop {loop_ms:.2} of {full_ms:.2} ms  | range reading: step \
                 {:.0e} {} F64_DELTA_FLOOR 1e-305, min |δ| {:.0} decades above the f64 floor → \
                 addr 0%, ceiling {:.2}x  | cap reading: addr {:.2}% → ceiling {best:.2} ms \
                 ({:.2}x)",
                v.scale,
                if under_floor { "<" } else { "≥" },
                (min_d2.sqrt() / F64_DELTA_FLOOR).log10(),
                full_ms / full_ms,
                addr * 100.0,
                full_ms / best,
            );
        }
        set_bla(true);
        set_sa_skip(true);
    }

    // --- wobble_probe's helpers ---------------------------------------------

    /// The probe's mechanism column: the three flags a column's render runs
    /// under (all-true = shipping, all-false = the plain delta loop).
    #[derive(Clone, Copy)]
    struct Mech {
        sa: bool,
        bla: bool,
        retire: bool,
    }

    /// One column's render on the worker-shape pool through the reused orbit.
    fn wobble_render_col(
        pool: &rayon::ThreadPool,
        orbit: &mut ReferenceOrbitN,
        v: &View,
        w: u32,
        h: u32,
        out: &mut [u32],
        m: &Mech,
    ) {
        set_sa_skip(m.sa);
        set_bla(m.bla);
        crate::simd::set_retire(m.retire);
        render_extents_in(pool, orbit, v, v.scale, w, h, out);
    }

    /// Bit-identical pixel fraction.
    fn exact_fraction(a: &[u32], b: &[u32]) -> f64 {
        a.iter().zip(b).filter(|(x, y)| x == y).count() as f64 / a.len() as f64
    }

    /// Outcome breakdown of one column against the truth at 96², the direct
    /// render as the outcome oracle (truth-interior = the direct pixel is
    /// the interior color): I→E = truth-interior, column-escaped; E→I =
    /// truth-escaped, column-interior (the false-lock candidates — the
    /// retirement's and the jumps' standing error); col = both escaped,
    /// color-only.
    fn outcome_breakdown(col: &[u32], direct: &[u32], interior: u32) -> (usize, usize, usize) {
        let (mut ie, mut ei, mut col_only) = (0usize, 0usize, 0usize);
        for (&c, &d) in col.iter().zip(direct) {
            if c == d {
                continue;
            }
            match d == interior {
                true => ie += 1,   // direct says interior; the column differs ⇒ escaped
                false if c == interior => ei += 1,
                false => col_only += 1,
            }
        }
        (ie, ei, col_only)
    }

    /// The density-map character for one cell's differing-pixel count:
    /// '.' at 0, '1'–'9' for 1–9, 'a'–'z' for 10–35, '#' above.
    fn density_char(n: usize) -> char {
        match n {
            0 => '.',
            1..=9 => (b'0' + n as u8) as char,
            10..=35 => (b'a' + (n - 10) as u8) as char,
            _ => '#',
        }
    }

    /// Write the diff-highlighted frame as a P6 PPM: differing pixels in
    /// pure red, the truth's pixels dimmed to 50% — the eyeball view of
    /// where the wobble lives.
    fn write_diff_ppm(path: &str, col: &[u32], truth: &[u32], w: u32, h: u32) {
        let (w, h) = (w as usize, h as usize);
        let mut bytes = Vec::with_capacity(w * h * 3 + 64);
        bytes.extend_from_slice(format!("P6\n{w} {h}\n255\n").as_bytes());
        for i in 0..w * h {
            let p = if col[i] != truth[i] {
                0xFF0000
            } else {
                let (r, g, b) = channels(truth[i]);
                ((r / 2) << 16) | ((g / 2) << 8) | (b / 2)
            };
            bytes.extend_from_slice(&[(p >> 16) as u8, (p >> 8) as u8, p as u8]);
        }
        std::fs::write(path, bytes).unwrap();
    }

    /// The depth-40s wobble dissection — probe. The user zooms interactively
    /// and, at view depths in the 40s and 50s (scale ~1e-40..1e-52,
    /// max_iter ~2400..3300), sees a jello-like wobble and slight zooms
    /// change the fractal's structure significantly. Speed is fine; this is
    /// a correctness artifact. Three mechanisms move rendered pixels: the
    /// SA seed (`set_sa_skip`), BLA's group-loop jumps (`set_bla`), and
    /// retirement's stride-6 gap test (`set_retire`). Every true-walk
    /// validation of the three stops at scale 1e-24 / depth ~31; 40–50 is
    /// an unmeasured class. The probe diffs the shipping render against a
    /// plain-perturbation truth — all three off together (skip 0, no jumps,
    /// no retirement) — per frame, with each mechanism off in turn to name
    /// which one moves pixels, how much, and where. Frames: the deep spiral
    /// at 1e-40/44/48/52 and the notch view at depth 42 / 52. Columns per
    /// frame at 720p and 96²: ship, sa-off, bla-off, retire-off, truth, and
    /// (96² only) `render_direct` — the absolute ground truth, and the
    /// outcome oracle for the 96² diffs' breakdown (I→E: truth-interior,
    /// column-escaped; E→I: the false-lock candidates; col: both escaped,
    /// color-only). Per frame: the metadata line (depth, max_iter, the
    /// skips, wild_from, plain_end, δmax and the BLA table state at each
    /// resolution, built the way render_impl does), exact/near of every
    /// column vs truth, the ship/truth counter drains, the 720p
    /// ship-vs-truth 64×36 density map, and the diff-highlighted PPMs
    /// (/tmp/wobble_&lt;label&gt;.ppm, plus the worst mechanism column's if
    /// it differs). Probe only — no production changes; the re-sweep
    /// overrides are never touched.
    ///
    /// Run with `cargo test --release -- --ignored wobble_probe --nocapture`.
    #[test]
    #[ignore]
    fn wobble_probe() {
        use rayon::ThreadPoolBuilder;
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (w, h) = (1280u32, 720u32);
        let (sw, sh) = (96u32, 96u32);
        let nproc = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).clamp(2, 32);
        let pool = ThreadPoolBuilder::new().num_threads(nproc).build().unwrap();
        let mut orbit = ReferenceOrbitN::new();
        // The notch frames, looped on the depth (≈370 / ≈457 notches).
        let mut notch42 = View::default();
        while notch42.depth() < 42.0 {
            notch42.zoom_at(1.0 / 1.3, 353.0, 360.0, w, h);
        }
        let mut notch52 = View::default();
        while notch52.depth() < 52.0 {
            notch52.zoom_at(1.0 / 1.3, 353.0, 360.0, w, h);
        }
        let spiral = |s: f64| View::new(-1.749_438_805_518_34, 6e-16, s);
        let frames: [(&str, View); 6] = [
            ("spiral 1e-40", spiral(1e-40)),
            ("spiral 1e-44", spiral(1e-44)),
            ("spiral 1e-48", spiral(1e-48)),
            ("spiral 1e-52", spiral(1e-52)),
            ("notch d42", notch42),
            ("notch d52", notch52),
        ];
        let cols = [
            ("ship", Mech { sa: true, bla: true, retire: true }),
            ("sa-off", Mech { sa: false, bla: true, retire: true }),
            ("bla-off", Mech { sa: true, bla: false, retire: true }),
            ("retire-off", Mech { sa: true, bla: true, retire: false }),
            ("truth", Mech { sa: false, bla: false, retire: false }),
        ];
        let mut ship720 = vec![0u32; (w * h) as usize];
        let mut truth720 = vec![0u32; (w * h) as usize];
        let mut col720 = vec![0u32; (w * h) as usize];
        let mut off720: [Vec<u32>; 3] =
            std::array::from_fn(|_| vec![0u32; (w * h) as usize]);
        let mut ship96 = vec![0u32; (sw * sh) as usize];
        let mut truth96 = vec![0u32; (sw * sh) as usize];
        let mut col96 = vec![0u32; (sw * sh) as usize];
        let mut direct96 = vec![0u32; (sw * sh) as usize];
        // Drain convention: `lane_iters` drains and disables; each frame
        // starts from a drain, and the ship/truth 720p renders re-enable.
        let _ = crate::simd::lane_iters();
        for (label, v) in &frames {
            let max_iter = v.max_iter();
            let mut reference = ReferenceOrbitN::new();
            reference.build_into(&v.center_re, &v.center_im, max_iter, frac_for_scale(v.scale));
            let skip720 = sa_skip(&mut reference, w, h, v.scale, max_iter);
            let skip96 = sa_skip(&mut reference, sw, sh, v.scale, max_iter);
            let wild = reference.wild_from;
            let plain_end =
                if wild <= max_iter { wild.saturating_sub(1) } else { max_iter };
            // The table state at each resolution, built the way render_impl
            // does: BLA_EPS at the frame's plain_end and δmax (step · the
            // frame's half-diagonal).
            let dmax720 = v.scale * ((w as f64 / 2.0).powi(2) + (h as f64 / 2.0).powi(2)).sqrt();
            let dmax96 = v.scale * ((sw as f64 / 2.0).powi(2) + (sh as f64 / 2.0).powi(2)).sqrt();
            let mut t720 = crate::orbit::BlaTable::default();
            t720.build(&reference, plain_end, BLA_EPS, dmax720);
            let mut t96 = crate::orbit::BlaTable::default();
            t96.build(&reference, plain_end, BLA_EPS, dmax96);
            let interior = interior_color(v.depth());

            println!(
                "WOB {label}: depth {:.2}  max_iter {max_iter}  skip {skip720} (720p) / {skip96} \
                 (96²)  wild_from {wild}  plain_end {plain_end}",
                v.depth(),
            );
            println!(
                "    720p: δmax {dmax720:.2e}  BLA levels {}  admits {}   |   96²: δmax {dmax96:.2e}  \
                 levels {}  admits {}",
                t720.levels().len(),
                t720.admits_jumps(),
                t96.levels().len(),
                t96.admits_jumps(),
            );

            // 96²: truth first (every 96² column diffs against it as it
            // renders), the direct ground truth beside it (single-threaded;
            // ~1–2 s at these depths).
            wobble_render_col(&pool, &mut orbit, v, sw, sh, &mut truth96, &cols[4].1);
            render_direct(v, sw, sh, &mut direct96);
            println!(
                "  96² {label:<11} {:<10} vs direct: exact {:.4}%  near {:.4}%",
                "truth",
                exact_fraction(&truth96, &direct96) * 100.0,
                near_fraction(&truth96, &direct96) * 100.0,
            );
            for (ci, &(name, m)) in cols.iter().take(4).enumerate() {
                let (into, is_ship) = if ci == 0 { (&mut ship96, true) } else { (&mut col96, false) };
                wobble_render_col(&pool, &mut orbit, v, sw, sh, into, &m);
                let oracle = if is_ship { &ship96 } else { &col96 };
                let (ie, ei, co) = outcome_breakdown(oracle, &direct96, interior);
                println!(
                    "  96² {label:<11} {name:<10} vs truth:  exact {:.4}%  near {:.4}%   \
                     I→E {ie:>4}  E→I {ei:>4}  col {co:>4}",
                    exact_fraction(oracle, &truth96) * 100.0,
                    near_fraction(oracle, &truth96) * 100.0,
                );
            }

            // 720p: ship and truth counted (the drain convention re-enables
            // per column — `lane_iters` drains *and* disables), the three
            // off-columns printed and kept (the worst one's PPM re-reads its
            // buffer below).
            crate::simd::set_lane_iters(true);
            wobble_render_col(&pool, &mut orbit, v, w, h, &mut ship720, &cols[0].1);
            let (lanes_ship, trips_ship, surv_ship) =
                (crate::simd::lane_iters(), crate::simd::group_iters(), crate::simd::survivors());
            crate::simd::set_lane_iters(true);
            wobble_render_col(&pool, &mut orbit, v, w, h, &mut truth720, &cols[4].1);
            let (lanes_truth, trips_truth, surv_truth) =
                (crate::simd::lane_iters(), crate::simd::group_iters(), crate::simd::survivors());
            println!(
                "  720p {label:<11} counters: ship lanes {lanes_ship} trips {trips_ship} surv \
                 {surv_ship}  |  truth lanes {lanes_truth} trips {trips_truth} surv {surv_truth}",
            );
            println!(
                "  720p {label:<11} {:<10} vs truth:  exact {:.4}%  near {:.4}%",
                "ship",
                exact_fraction(&ship720, &truth720) * 100.0,
                near_fraction(&ship720, &truth720) * 100.0,
            );
            let mut worst = (f64::MAX, "", 0usize);
            for (k, &(name, m)) in cols[1..4].iter().enumerate() {
                wobble_render_col(&pool, &mut orbit, v, w, h, &mut col720, &m);
                off720[k].copy_from_slice(&col720);
                let ex = exact_fraction(&col720, &truth720);
                println!(
                    "  720p {label:<11} {name:<10} vs truth:  exact {:.4}%  near {:.4}%",
                    ex * 100.0,
                    near_fraction(&col720, &truth720) * 100.0,
                );
                if ex < worst.0 {
                    worst = (ex, name, k);
                }
            }
            let _ = (lanes_ship, trips_ship, surv_ship, lanes_truth, trips_truth, surv_truth);

            // The spatial picture: ship-vs-truth density map and PPM, then
            // the worst mechanism's if it differs.
            println!("  ship-vs-truth density (64×36, 20×20-pixel cells):");
            for cy in 0..36 {
                let mut line = String::with_capacity(64);
                for cx in 0..64 {
                    let mut n = 0usize;
                    for y in cy * 20..cy * 20 + 20 {
                        for x in cx * 20..cx * 20 + 20 {
                            n += usize::from(ship720[y * w as usize + x] != truth720[y * w as usize + x]);
                        }
                    }
                    line.push(density_char(n));
                }
                println!("    {line}");
            }
            let slug = label.replace(' ', "_");
            write_diff_ppm(&format!("/tmp/wobble_{slug}.ppm"), &ship720, &truth720, w, h);
            println!("    ppm: /tmp/wobble_{slug}.ppm");
            let (ex, name, k) = worst;
            if ex < 1.0 {
                let worst_slug = name.replace(' ', "_");
                write_diff_ppm(
                    &format!("/tmp/wobble_{slug}_{worst_slug}.ppm"),
                    &off720[k],
                    &truth720,
                    w,
                    h,
                );
                println!(
                    "    worst mechanism: {name} (exact {:.4}%) — /tmp/wobble_{slug}_{worst_slug}.ppm",
                    ex * 100.0,
                );
            }
        }
        set_sa_skip(true);
        set_bla(true);
        crate::simd::set_retire(true);
        crate::simd::set_lane_iters(false);
    }

    // --- bla_wobble's helpers ----------------------------------------------

    /// FWX's exactness ladder as consts — the ε ladder (index 0 is the
    /// shipping ε; the ship *column* renders it as the default, no override)
    /// and the cadence ladder — so the column applier and the probe body
    /// share one source.
    const BLA_WOBBLE_EPS: [(f64, &str); 6] = [
        (1e-2, "ship"),
        (3e-3, "3e-3"),
        (1e-3, "1e-3"),
        (3e-4, "3e-4"),
        (1e-4, "1e-4"),
        (5.960_464_477_539_063e-8, "2⁻²⁴"),
    ];
    const BLA_WOBBLE_M: [(u32, &str); 2] = [(2, "2"), (4, "4")];

    /// An FWX exactness column: the ship mechanism with one knob moved.
    #[derive(Clone, Copy)]
    enum FwxCol {
        Ship,
        Eps(usize),
        M(usize),
        Guard,
    }

    /// Apply one FWX column: all four knobs reset first, then the column's
    /// move, so no column can leak into the next.
    fn apply_fwx_col(col: FwxCol) {
        set_sa_skip(true);
        set_bla(true);
        crate::simd::set_retire(true);
        set_bla_eps(None);
        crate::simd::set_bla_m(0);
        crate::simd::set_bla_guard(5);
        match col {
            FwxCol::Ship => {}
            FwxCol::Eps(i) => set_bla_eps(Some(BLA_WOBBLE_EPS[i].0)),
            FwxCol::M(i) => crate::simd::set_bla_m(BLA_WOBBLE_M[i].0),
            FwxCol::Guard => crate::simd::set_bla_guard(2),
        }
    }

    /// An FWY/FWZ timing column: off (and its twin off₂ — the two offs'
    /// spread states the noise floor), ship at ε 1e-2, and the two ladder
    /// bests.
    #[derive(Clone, Copy)]
    enum LadderCol {
        Off,
        Ship,
        BestEps(f64),
        BestM(u32),
        Off2,
    }

    fn apply_ladder_col(col: LadderCol) {
        match col {
            LadderCol::Off | LadderCol::Off2 => {
                set_bla(false);
                set_bla_eps(None);
                crate::simd::set_bla_m(0);
                crate::simd::set_bla_guard(5);
            }
            LadderCol::Ship => {
                set_bla(true);
                set_bla_eps(None);
                crate::simd::set_bla_m(0);
                crate::simd::set_bla_guard(5);
            }
            LadderCol::BestEps(eps) => {
                set_bla(true);
                set_bla_eps(Some(eps));
                crate::simd::set_bla_m(0);
                crate::simd::set_bla_guard(5);
            }
            LadderCol::BestM(m) => {
                set_bla(true);
                set_bla_eps(None);
                crate::simd::set_bla_m(m);
                crate::simd::set_bla_guard(5);
            }
        }
    }

    /// bla_sweep's timing scheme over the five ladder columns: nine renders
    /// per column per round, the column order rotating per round, min over
    /// all rounds and a per-column median. Returns `(mins, medians)` in
    /// column order (off, ship, best-ε, best-m, off₂).
    #[allow(clippy::too_many_arguments)]
    fn time_ladder_cols(
        pool: &rayon::ThreadPool,
        orbit: &mut ReferenceOrbitN,
        v: &View,
        w: u32,
        h: u32,
        a: &mut [u32],
        b: &mut [u32],
        best_eps: f64,
        best_m: u32,
        rounds: usize,
    ) -> ([f64; 5], [f64; 5]) {
        let cols = [
            LadderCol::Off,
            LadderCol::Ship,
            LadderCol::BestEps(best_eps),
            LadderCol::BestM(best_m),
            LadderCol::Off2,
        ];
        let mut mins = [f64::MAX; 5];
        let mut meds: [Vec<f64>; 5] = std::array::from_fn(|_| Vec::with_capacity(rounds));
        for r in 0..rounds {
            for k in 0..5 {
                let c = (r + k) % 5;
                let col = cols[c];
                apply_ladder_col(col);
                for _ in 0..9 {
                    let t0 = Instant::now();
                    render_extents_in(
                        pool,
                        orbit,
                        v,
                        v.scale,
                        w,
                        h,
                        if matches!(col, LadderCol::Off | LadderCol::Off2) { a } else { b },
                    );
                    let ms = t0.elapsed().as_secs_f64() * 1e3;
                    mins[c] = mins[c].min(ms);
                    if k == 0 {
                        meds[c].push(ms);
                    }
                }
            }
        }
        let med = std::array::from_fn(|c| {
            meds[c].sort_by(f64::total_cmp);
            meds[c][meds[c].len() / 2]
        });
        (mins, med)
    }

    /// The noise floor: the two off columns' min spread, as a percent of the
    /// smaller (bla_sweep's convention).
    fn noise_floor(mins: &[f64; 5]) -> f64 {
        let lo = mins[0].min(mins[4]);
        (mins[0].max(mins[4]) - lo) / lo * 100.0
    }

    /// The drift ladder on the broken class — probe. `wobble_probe`
    /// dissected the depth-40s wobble and pinned it on BLA: on notch-path
    /// frames whose center orbit does NOT go wild within budget (wild_from
    /// ≈ max_iter, so plain_end = the full budget 2673–3274), the shipping
    /// render differs from plain-perturbation truth by up to 77% of 720p
    /// pixels, 100% both-escaped color-only — SA seed and retirement move
    /// zero pixels there; bla-off is 100% exact. The spiral frames (wild
    /// center, plain_end 154) are 100% exact at every depth. The reading:
    /// per-block linearization error accumulates over the jump chain,
    /// error ~ (plain_end/32)·ε — ~5% at plain_end 154 (invisible), order
    /// unity at 3274 (visible everywhere). Three sections price the fix
    /// ladder on the broken class (notch d42, d52) without touching the win
    /// class (spiral 1e-18, 1e-24):
    ///
    /// - **FWX — the exactness ladder**: nine columns per broken frame —
    ///   ship (ε 1e-2, m 0, guard 5); ε 3e-3 / 1e-3 / 3e-4 / 1e-4 / 2⁻²⁴;
    ///   cadence m 2 / 4; guard 2 — each rendered at 96² and 720p against
    ///   the all-off truth (sa + bla + retire off), with exact/near per
    ///   resolution, the frame's skip, and the counted trips (720p render,
    ///   wobble_probe's drain convention). Every column resets all four
    ///   knobs first; FLAG_LOCK held throughout.
    /// - **FWY — the speed of the gate**: the wild-center gate is the design
    ///   candidate (build the table only when the reference goes wild within
    ///   budget — every frame BLA ever won on was wild, the broken class is
    ///   precisely non-wild, so on d42/d52 the gate ≡ BLA-off and its cost
    ///   is the off column's timing). Four columns per broken frame — off,
    ///   ship, best-ε (the tightest ε from FWX with ≥ 99.9% 720p exactness
    ///   on both frames, else 1e-4), best-m (≥ 99.9% on both, else 4) — plus
    ///   off₂ as the noise floor's second extreme: rotated nine-render
    ///   blocks, min-of-51, bla_sweep's scheme.
    /// - **FWZ — win preservation**: the spirals' ship-vs-off baseline
    ///   (reproducing the shipping multiples), the same best-ε and best-m
    ///   columns timed (a candidate not flat on a spiral — ≥ 0.95×, ≤ 1.05×
    ///   noise-inclusive — is disqualified), and those two columns'
    ///   exactness vs truth (expected: no movement — plain_end 154 is the
    ///   same for both ladder inputs, but measure).
    ///
    /// Probe only — no production changes; the verdict (gate vs
    /// depth-adaptive ε vs cadence) is read off the tables after.
    ///
    /// Run with `cargo test --release -- --ignored bla_wobble --nocapture`.
    #[test]
    #[ignore]
    fn bla_wobble() {
        use rayon::ThreadPoolBuilder;
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (w, h) = (1280u32, 720u32);
        let (sw, sh) = (96u32, 96u32);
        let nproc =
            std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).clamp(2, 32);
        let pool = ThreadPoolBuilder::new().num_threads(nproc).build().unwrap();
        let mut orbit = ReferenceOrbitN::new();
        let notch = |depth: f64| {
            let mut v = View::default();
            while v.depth() < depth {
                v.zoom_at(1.0 / 1.3, 353.0, 360.0, w, h);
            }
            v
        };
        let spiral = |s: f64| View::new(-1.749_438_805_518_34, 6e-16, s);
        let truth_off = Mech { sa: false, bla: false, retire: false };
        let ship_mech = Mech { sa: true, bla: true, retire: true };
        let mut a = vec![0u32; (w * h) as usize];
        let mut b = vec![0u32; (w * h) as usize];
        let mut truth96 = vec![0u32; (sw * sh) as usize];
        let mut col96 = vec![0u32; (sw * sh) as usize];
        let mut truth720 = vec![0u32; (w * h) as usize];
        let mut col720 = vec![0u32; (w * h) as usize];

        // --- FWX: the exactness ladder on the broken class -------------------
        let mut eps_pass = [[false; 6]; 2];
        let mut m_pass = [[false; 2]; 2];
        for (fi, (label, v)) in [("notch d42", notch(42.0)), ("notch d52", notch(52.0))]
            .into_iter()
            .enumerate()
        {
            let max_iter = v.max_iter();
            let mut reference = ReferenceOrbitN::new();
            reference.build_into(&v.center_re, &v.center_im, max_iter, frac_for_scale(v.scale));
            let skip720 = sa_skip(&mut reference, w, h, v.scale, max_iter);
            let skip96 = sa_skip(&mut reference, sw, sh, v.scale, max_iter);
            let wild = reference.wild_from;
            let plain_end = if wild <= max_iter { wild.saturating_sub(1) } else { max_iter };
            let dmax = v.scale * ((w as f64 / 2.0).powi(2) + (h as f64 / 2.0).powi(2)).sqrt();
            let mut t = crate::orbit::BlaTable::default();
            t.build(&reference, plain_end, BLA_EPS, dmax);

            // Counting off and drained for the frame; the truth renders run
            // uncounted (they are the slowest).
            let _ = crate::simd::lane_iters();
            wobble_render_col(&pool, &mut orbit, &v, sw, sh, &mut truth96, &truth_off);
            wobble_render_col(&pool, &mut orbit, &v, w, h, &mut truth720, &truth_off);

            println!(
                "FWX {label}: depth {:.2}  max_iter {max_iter}  skip {skip720} (720p) / {skip96} \
                 (96²)  wild_from {wild}  plain_end {plain_end}  δmax {dmax:.2e}  levels {}  \
                 admits {}   (truth: sa + bla + retire off, rendered once per resolution)",
                v.depth(),
                t.levels().len(),
                t.admits_jumps(),
            );
            println!(
                "  {:<10}  {:>10} {:>9}  {:>10} {:>9}  {:>5}  {:>7}",
                "col", "96² exact", "96² near", "720p exact", "720p near", "skip", "trips",
            );
            let fwx_cols = [
                (FwxCol::Ship, "ship"),
                (FwxCol::Eps(1), "ε 3e-3"),
                (FwxCol::Eps(2), "ε 1e-3"),
                (FwxCol::Eps(3), "ε 3e-4"),
                (FwxCol::Eps(4), "ε 1e-4"),
                (FwxCol::Eps(5), "ε 2⁻²⁴"),
                (FwxCol::M(0), "m 2"),
                (FwxCol::M(1), "m 4"),
                (FwxCol::Guard, "guard 2"),
            ];
            for &(col, name) in &fwx_cols {
                apply_fwx_col(col);
                wobble_render_col(&pool, &mut orbit, &v, sw, sh, &mut col96, &ship_mech);
                let (e96, n96) = (
                    exact_fraction(&col96, &truth96) * 100.0,
                    near_fraction(&col96, &truth96) * 100.0,
                );
                // The counted trips ride the 720p render (wobble_probe's
                // drain convention: enable, render, drain, disable).
                crate::simd::set_lane_iters(true);
                wobble_render_col(&pool, &mut orbit, &v, w, h, &mut col720, &ship_mech);
                let trips = crate::simd::group_iters();
                crate::simd::set_lane_iters(false);
                let (e720, n720) = (
                    exact_fraction(&col720, &truth720) * 100.0,
                    near_fraction(&col720, &truth720) * 100.0,
                );
                println!(
                    "  {name:<10}  {e96:>9.4}% {n96:>8.4}%  {e720:>9.4}% {n720:>8.4}%  \
                     {skip720:>5}  {trips:>7}",
                );
                if let FwxCol::Eps(i) = col {
                    eps_pass[fi][i] = e720 >= 99.9;
                }
                if let FwxCol::M(i) = col {
                    m_pass[fi][i] = e720 >= 99.9;
                }
            }
        }

        // The selection: best-ε is the tightest rung with ≥ 99.9% 720p
        // exactness on BOTH broken frames (else 1e-4); best-m the smallest
        // cadence passing both (else 4).
        let mut best_eps: Option<f64> = None;
        for ei in 0..BLA_WOBBLE_EPS.len() {
            if eps_pass[0][ei] && eps_pass[1][ei] {
                let val = BLA_WOBBLE_EPS[ei].0;
                if best_eps.is_none_or(|b| val < b) {
                    best_eps = Some(val);
                }
            }
        }
        let best_eps = best_eps.unwrap_or(1e-4);
        let mut best_m = 4;
        for mi in 0..BLA_WOBBLE_M.len() {
            if m_pass[0][mi] && m_pass[1][mi] {
                best_m = BLA_WOBBLE_M[mi].0;
                break;
            }
        }
        let eps_label = BLA_WOBBLE_EPS
            .iter()
            .find(|&&(val, _)| val == best_eps)
            .map_or_else(|| format!("{best_eps:e}"), |&(_, l)| l.to_string());
        println!(
            "\nFWX selection: best-ε {eps_label} (the tightest ε with ≥ 99.9% 720p exactness on \
             both broken frames, else 1e-4)  |  best-m {best_m} (≥ 99.9% on both, else 4)",
        );

        // --- FWY: the speed of the gate on the broken class ------------------
        println!(
            "\nFWY — the gate's cost (on d42/d52 the wild-center gate ≡ BLA-off, so the off \
             column's timing IS the gate's regression; best-ε / best-m ask whether a \
             ladder candidate keeps most of the win)"
        );
        for (label, v) in [("notch d42", notch(42.0)), ("notch d52", notch(52.0))] {
            let _ = crate::simd::lane_iters();
            let (mins, med) =
                time_ladder_cols(&pool, &mut orbit, &v, w, h, &mut a, &mut b, best_eps, best_m, 51);
            let floor = noise_floor(&mins);
            println!(
                "FWY {label}: off min {:>7.2} med {:>7.2} | ship min {:>7.2} med {:>7.2} | \
                 best-ε {eps_label} min {:>7.2} med {:>7.2} | best-m {best_m} min {:>7.2} \
                 med {:>7.2} | off2 min {:>7.2} med {:>7.2} | noise ±{floor:.1}%  | ratios: \
                 ship {:.3}x  best-ε {:.3}x  best-m {:.3}x",
                mins[0],
                med[0],
                mins[1],
                med[1],
                mins[2],
                med[2],
                mins[3],
                med[3],
                mins[4],
                med[4],
                mins[0] / mins[1],
                mins[0] / mins[2],
                mins[0] / mins[3],
            );
        }

        // --- FWZ: win preservation on the spirals ----------------------------
        println!(
            "\nFWZ — win preservation (win class: wild center, plain_end 154; the ladder's \
             bests ride both frames — a candidate not flat within ±5% of ship on a spiral is \
             disqualified)"
        );
        for (label, v) in [("spiral 1e-18", spiral(1e-18)), ("spiral 1e-24", spiral(1e-24))] {
            let max_iter = v.max_iter();
            let mut reference = ReferenceOrbitN::new();
            reference.build_into(&v.center_re, &v.center_im, max_iter, frac_for_scale(v.scale));
            let skip = sa_skip(&mut reference, w, h, v.scale, max_iter);
            let wild = reference.wild_from;
            let plain_end = if wild <= max_iter { wild.saturating_sub(1) } else { max_iter };
            let dmax = v.scale * ((w as f64 / 2.0).powi(2) + (h as f64 / 2.0).powi(2)).sqrt();
            let mut t = crate::orbit::BlaTable::default();
            t.build(&reference, plain_end, BLA_EPS, dmax);

            let _ = crate::simd::lane_iters();
            wobble_render_col(&pool, &mut orbit, &v, sw, sh, &mut truth96, &truth_off);
            wobble_render_col(&pool, &mut orbit, &v, w, h, &mut truth720, &truth_off);
            apply_fwx_col(FwxCol::Ship);
            wobble_render_col(&pool, &mut orbit, &v, w, h, &mut col720, &ship_mech);
            let ship_e = exact_fraction(&col720, &truth720) * 100.0;
            set_bla(true);
            set_bla_eps(Some(best_eps));
            wobble_render_col(&pool, &mut orbit, &v, sw, sh, &mut col96, &ship_mech);
            let eps96 = exact_fraction(&col96, &truth96) * 100.0;
            wobble_render_col(&pool, &mut orbit, &v, w, h, &mut col720, &ship_mech);
            let eps720 = exact_fraction(&col720, &truth720) * 100.0;
            set_bla_eps(None);
            crate::simd::set_bla_m(best_m);
            wobble_render_col(&pool, &mut orbit, &v, sw, sh, &mut col96, &ship_mech);
            let m96 = exact_fraction(&col96, &truth96) * 100.0;
            wobble_render_col(&pool, &mut orbit, &v, w, h, &mut col720, &ship_mech);
            let m720 = exact_fraction(&col720, &truth720) * 100.0;
            crate::simd::set_bla_m(0);
            crate::simd::set_bla_guard(5);

            let (mins, med) =
                time_ladder_cols(&pool, &mut orbit, &v, w, h, &mut a, &mut b, best_eps, best_m, 51);
            let floor = noise_floor(&mins);
            println!(
                "FWZ {label}: skip {skip}  wild_from {wild}  plain_end {plain_end}  δmax \
                 {dmax:.2e}  levels {}  admits {} | off min {:>7.2} med {:>7.2} | ship min \
                 {:>7.2} med {:>7.2} | best-ε min {:>7.2} med {:>7.2} | best-m {best_m} min \
                 {:>7.2} med {:>7.2} | off2 min {:>7.2} med {:>7.2} | noise ±{floor:.1}%  | \
                 ratios: ship {:.3}x  best-ε {:.3}x  best-m {:.3}x",
                t.levels().len(),
                t.admits_jumps(),
                mins[0],
                med[0],
                mins[1],
                med[1],
                mins[2],
                med[2],
                mins[3],
                med[3],
                mins[4],
                med[4],
                mins[0] / mins[1],
                mins[0] / mins[2],
                mins[0] / mins[3],
            );
            println!(
                "FWZ {label}: exact vs truth (720p) — ship {ship_e:.4}%  |  best-ε {eps_label}: \
                 {eps720:.4}% (96² {eps96:.4}%)  |  best-m {best_m}: {m720:.4}% (96² {m96:.4}%)  \
                 (expected: no movement — plain_end 154 is the same for both ladder inputs)",
            );
        }
        set_sa_skip(true);
        set_bla(true);
        set_bla_eps(None);
        crate::simd::set_bla_m(0);
        crate::simd::set_bla_guard(5);
        crate::simd::set_retire(true);
        crate::simd::set_lane_iters(false);
    }

    /// Retirement (expanded-gap form) must not false-lock discs on the
    /// report view: retire-on vs retire-off vs direct oracle at 256².
    #[test]
    fn retire_expanded_gap_no_false_locks() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        set_sa_skip(false);
        set_bla(false);
        set_adaptive_norm(false);
        set_distance_estimate(false);
        set_simd_groups(true);
        let view = View::new(-0.4173523165255606, 0.5846491716899038, 4.0974893019030337e-16);
        let (w, h) = (256u32, 256u32);
        let n = (w * h) as usize;
        let interior = interior_color(view.depth());
        let mut off = vec![0u32; n];
        let mut on = vec![0u32; n];
        let mut d = vec![0u32; n];
        crate::simd::set_retire(false);
        render(&view, w, h, &mut off);
        crate::simd::set_retire(true);
        render(&view, w, h, &mut on);
        render_direct(&view, w, h, &mut d);
        let fi = on.iter().zip(&d).filter(|(&a, &b)| a == interior && b != interior).count();
        assert!(fi <= 2, "retire-on: {fi} false-interior pixels (discs)");
        assert!(
            near_fraction(&on, &off) > 0.999,
            "retire-on vs retire-off: only {:.4}% near",
            near_fraction(&on, &off) * 100.0
        );
        crate::simd::set_retire(false);
        set_sa_skip(true);
        set_bla(true);
    }

    /// Regression: the perturbed path at the disc views (wild 289–515,
    /// depth 13–16) must match the direct oracle — no false-interior
    /// discs, ≥99.9% within 2/channel. The crossover tail's decisions
    /// are probe-verified at the tracked tail-start error scale (see
    /// `tail_start_unreliable`); this pins the result at 256².
    #[test]
    fn perturbed_matches_direct_at_disc_depth() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        set_sa_skip(false);
        set_bla(false);
        crate::simd::set_retire(false);
        set_adaptive_norm(false);
        set_distance_estimate(false);
        let view = View::new(-0.4173523165255606, 0.5846491716899038, 4.0974893019030337e-16);
        let (w, h) = (256u32, 256u32);
        let n = (w * h) as usize;
        let interior = interior_color(view.depth());
        let mut pg = vec![0u32; n];
        let mut ps = vec![0u32; n];
        let mut d = vec![0u32; n];
        set_simd_groups(true);
        render(&view, w, h, &mut pg);
        set_simd_groups(false);
        render(&view, w, h, &mut ps);
        render_direct(&view, w, h, &mut d);
        let fi_g = pg.iter().zip(&d).filter(|(&a, &b)| a == interior && b != interior).count();
        let fi_s = ps.iter().zip(&d).filter(|(&a, &b)| a == interior && b != interior).count();
        // A disc would be hundreds of pixels; a handful of scattered
        // missed-probe pixels is the known residual.
        assert!(fi_g <= 4, "group render: {fi_g} false-interior pixels (discs)");
        assert!(fi_s <= 4, "scalar render: {fi_s} false-interior pixels (discs)");
        // Near (not exact) at 99.5%, not the shallow views' 99.9%: the
        // tail's escape declarations can land ±1 step off from the start
        // error (smooth-count colour noise), though the decisions
        // themselves are now exact (the false-interior counts above).
        assert!(
            near_fraction(&pg, &d) > 0.995,
            "group render matched the oracle on only {:.4}% within 2/channel",
            near_fraction(&pg, &d) * 100.0
        );
        assert!(
            near_fraction(&ps, &d) > 0.995,
            "scalar render matched the oracle on only {:.4}% within 2/channel",
            near_fraction(&ps, &d) * 100.0
        );
        set_simd_groups(true);
        set_sa_skip(true);
        set_bla(true);
    }

    /// TEMP diagnostic: perturbed (all approx flags off) vs direct oracle
    /// at deep views; scalar vs group; where do false-interior pixels
    /// live? Run: cargo test --release deep_disc_probe -- --ignored --nocapture
    #[test]
    #[ignore]
    fn deep_disc_probe() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        set_sa_skip(false);
        set_bla(false);
        crate::simd::set_retire(false);
        set_adaptive_norm(false);
        set_distance_estimate(false);
        let views: Vec<(&str, View)> = vec![
            ("spiral 1e-12", View::new(-1.749_438_805_518_34, 6e-16, 1e-12)),
            ("spiral 1e-14", View::new(-1.749_438_805_518_34, 6e-16, 1e-14)),
            ("spiral 1e-15", View::new(-1.749_438_805_518_34, 6e-16, 1e-15)),
            ("spiral 1e-16", View::new(-1.749_438_805_518_34, 6e-16, 1e-16)),
            ("spiral 1e-18", View::new(-1.749_438_805_518_34, 6e-16, 1e-18)),
            ("spiral 1e-20", View::new(-1.749_438_805_518_34, 6e-16, 1e-20)),
            ("spiral 1e-24", View::new(-1.749_438_805_518_34, 6e-16, 1e-24)),
            ("blit14", View::new(-0.6563080485262716, 0.4747912655206797, 2.2863407290644623e-17)),
            ("blit16", View::new(0.05124443919366991, 0.6556317306998138, 2.0331087593157741e-19)),
            ("report", View::new(-0.4173523165255606, 0.5846491716899038, 4.0974893019030337e-16)),
        ];
        for (label, view) in &views {
            let (w, h) = (1280u32, 720u32);
            let n = (w * h) as usize;
            let mut orbit = ReferenceOrbitN::new();
            orbit.build_into(&view.center_re, &view.center_im, view.max_iter(), crate::fxn::frac_for_scale(view.scale));
            let interior = interior_color(view.depth());
            let mut pg = vec![0u32; n];
            let mut ps = vec![0u32; n];
            let mut d = vec![0u32; n];
            set_simd_groups(true);
            render(view, w, h, &mut pg);
            set_simd_groups(false);
            render(view, w, h, &mut ps);
            render_direct(view, w, h, &mut d);
            let fi_g = pg.iter().zip(&d).filter(|(&a, &b)| a == interior && b != interior).count();
            let fi_s = ps.iter().zip(&d).filter(|(&a, &b)| a == interior && b != interior).count();
            let fe_g = pg.iter().zip(&d).filter(|(&a, &b)| a != interior && b == interior).count();
            println!(
                "{label:<12} depth {:>5.1} scale {:.1e} max_iter {:>5} wild {:>6} period {:?} stored {:>5} | group exact {:.4}% near {:.4}% falseInt {fi_g} falseEsc {fe_g} | scalar exact {:.4}% near {:.4}% falseInt {fi_s} | grp-vs-scalar exact {:.4}%",
                view.depth(), view.scale, view.max_iter(), orbit.wild_from, orbit.period, orbit.stored_len(),
                exact_fraction(&pg, &d) * 100.0, near_fraction(&pg, &d) * 100.0,
                exact_fraction(&ps, &d) * 100.0, near_fraction(&ps, &d) * 100.0,
                exact_fraction(&pg, &ps) * 100.0,
            );
        }
        set_simd_groups(true);
        set_sa_skip(true);
        set_bla(true);
    }

    /// TEMP diagnostic: SHIPPING config (all approx flags on) vs direct
    /// oracle across a depth ladder, scalar and group. Run:
    /// cargo test --release accuracy_ladder_shipping -- --ignored --nocapture
    #[test]
    #[ignore]
    fn accuracy_ladder_shipping() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        set_sa_skip(true);
        set_bla(true);
        crate::simd::set_retire(true);
        set_adaptive_norm(false); // isolate decisions from the palette stretch
        set_distance_estimate(false);
        let mut views: Vec<(String, View)> = Vec::new();
        for exp in [8, 10, 12, 14, 16, 18, 20, 24, 28, 32] {
            views.push((
                format!("spiral 1e-{exp}"),
                View::new(-1.749_438_805_518_34, 6e-16, 10f64.powi(-exp)),
            ));
        }
        for n in [10usize, 20, 30, 42, 52] {
            let mut v = View::default();
            for _ in 0..n {
                v.zoom_at(1.0 / 1.3, 353.0, 360.0, 1280, 720);
            }
            views.push((format!("notch {n}"), v));
        }
        views.extend([
            ("report".to_string(), View::new(-0.4173523165255606, 0.5846491716899038, 4.0974893019030337e-16)),
            ("blit14".to_string(), View::new(-0.6563080485262716, 0.4747912655206797, 2.2863407290644623e-17)),
            ("blit16".to_string(), View::new(0.05124443919366991, 0.6556317306998138, 2.0331087593157741e-19)),
            ("seahorse".to_string(), View::new(-0.75, 0.1, 1e-6)),
            ("seahorse 1e-12".to_string(), View::new(-0.745, 0.113, 1e-12)),
            ("bulb 1e-15".to_string(), View::new(-0.95, 0.0, 1e-15)),
            ("bulb 1e-20".to_string(), View::new(-0.95, 0.0, 1e-20)),
            ("cardioid 1e-18".to_string(), View::new(-0.6, 0.0, 1e-18)),
            ("cusp 1e-10".to_string(), View::new(0.25, 0.0, 1e-10)),
            ("elephant 1e-14".to_string(), View::new(-0.125, 0.65, 1e-14)),
        ]);
        for (label, view) in &views {
            let (w, h) = (256u32, 256u32);
            let n = (w * h) as usize;
            let mut orbit = ReferenceOrbitN::new();
            orbit.build_into(&view.center_re, &view.center_im, view.max_iter(), crate::fxn::frac_for_scale(view.scale));
            let interior = interior_color(view.depth());
            let mut pg = vec![0u32; n];
            let mut ps = vec![0u32; n];
            let mut d = vec![0u32; n];
            let t = std::time::Instant::now();
            set_simd_groups(true);
            render(view, w, h, &mut pg);
            let tg = t.elapsed().as_secs_f64() * 1e3;
            let t = std::time::Instant::now();
            set_simd_groups(false);
            render(view, w, h, &mut ps);
            let ts = t.elapsed().as_secs_f64() * 1e3;
            render_direct(view, w, h, &mut d);
            // Group with BLA off (diagnostic split): isolates BLA from the
            // plain group loop.
            let mut pgn = vec![0u32; n];
            set_bla(false);
            render(view, w, h, &mut pgn);
            set_bla(true);
            let fi_n = pgn.iter().zip(&d).filter(|(&a, &b)| a == interior && b != interior).count();
            let fe_n = pgn.iter().zip(&d).filter(|(&a, &b)| a != interior && b == interior).count();
            println!("    group BLA-off: exact {:.4}% near {:.4}% falseInt {fi_n} falseEsc {fe_n}", exact_fraction(&pgn, &d) * 100.0, near_fraction(&pgn, &d) * 100.0);
            let fi_g = pg.iter().zip(&d).filter(|(&a, &b)| a == interior && b != interior).count();
            let fe_g = pg.iter().zip(&d).filter(|(&a, &b)| a != interior && b == interior).count();
            let fi_s = ps.iter().zip(&d).filter(|(&a, &b)| a == interior && b != interior).count();
            let fe_s = ps.iter().zip(&d).filter(|(&a, &b)| a != interior && b == interior).count();
            println!(
                "{label:<16} depth {:>5.1} max_iter {:>5} wild {:>6} period {:?} | group exact {:.4}% near {:.4}% falseInt {fi_g} falseEsc {fe_g} ({tg:.1}ms) | scalar exact {:.4}% near {:.4}% falseInt {fi_s} falseEsc {fe_s} ({ts:.1}ms)",
                view.depth(), view.max_iter(), orbit.wild_from, orbit.period,
                exact_fraction(&pg, &d) * 100.0, near_fraction(&pg, &d) * 100.0,
                exact_fraction(&ps, &d) * 100.0, near_fraction(&ps, &d) * 100.0,
            );
        }
        set_simd_groups(true);
        set_sa_skip(true);
        set_bla(true);
    }

    /// TEMP calibration: how does the tracked delta-error bound behave?
    /// For each view, walk a strided sample of pixels in the plain loop
    /// (skip=0, no BLA), tracking err, and report err at escape vs the
    /// bail margin, and err for survivors. Run:
    /// cargo test --release err_model_probe -- --ignored --nocapture
    #[test]
    #[ignore]
    fn err_model_probe() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let views: Vec<(&str, View)> = vec![
            ("spiral 1e-10", View::new(-1.749_438_805_518_34, 6e-16, 1e-10)),
            ("spiral 1e-16", View::new(-1.749_438_805_518_34, 6e-16, 1e-16)),
            ("spiral 1e-24", View::new(-1.749_438_805_518_34, 6e-16, 1e-24)),
            ("blit14", View::new(-0.6563080485262716, 0.4747912655206797, 2.2863407290644623e-17)),
            ("blit16", View::new(0.05124443919366991, 0.6556317306998138, 2.0331087593157741e-19)),
            ("report", View::new(-0.4173523165255606, 0.5846491716899038, 4.0974893019030337e-16)),
            ("notch 42", {
                let mut v = View::default();
                for _ in 0..42 {
                    v.zoom_at(1.0 / 1.3, 353.0, 360.0, 1280, 720);
                }
                v
            }),
        ];
        for (label, view) in &views {
            let mut orbit = ReferenceOrbitN::new();
            orbit.build_into(&view.center_re, &view.center_im, view.max_iter(), crate::fxn::frac_for_scale(view.scale));
            let wild = orbit.wild_from;
            let plain_end = if wild <= view.max_iter() { wild.saturating_sub(1) } else { view.max_iter() };
            let skip = sa_skip(&mut orbit, 256, 256, view.scale, view.max_iter());
            println!("{label} skip {skip} plain_end {plain_end}", );
            let (sb_re, sb_im) = orbit.seed(skip as usize);
            let sb_abs = sb_re.hypot(sb_im);
            // sample every 7th pixel of a 256x256 frame
            let (mut n_esc, mut n_surv) = (0u64, 0u64);
            let (mut err_esc_max, mut ratio_esc_max) = (0.0f64, 0.0f64);
            let (mut err_surv_max, mut err_surv_med) = (0.0f64, Vec::new());
            let (mut bad_esc, mut bad_prev) = (0u64, 0u64);
            for row in (0..256).step_by(7) {
                let dcy = -((row as f64) - 128.0) * view.scale;
                for col in (0..256).step_by(7) {
                    let dcx = ((col as f64) - 128.0) * view.scale;
                    // Seed: delta starts at B̂_skip * dc.
                    let (mut dre, mut dzi) = (
                        sb_re * dcx - sb_im * dcy,
                        sb_re * dcy + sb_im * dcx,
                    );
                    // Relative error in delta: seed error from dropped
                    // delta^2 terms, then grows only through the nonlinear
                    // delta^2 term (delta/R ratio) plus rounding.
                    let dc_abs = dcx.hypot(dcy);
                    let mut rel = if skip > 0 {
                        sb_abs * dc_abs
                    } else {
                        0.0
                    };
                    let (mut prev_m, mut prev_zerr) = (0.0f64, 0.0f64);
                    let mut escaped = false;
                    for iter in skip..plain_end {
                        let i = iter as usize;
                        let rr = orbit.z_re(i);
                        let ri = orbit.z_im(i);
                        let zr = rr + dre;
                        let zi = ri + dzi;
                        let m = zr * zr + zi * zi;
                        let zerr = rel * dre.hypot(dzi) + f64::EPSILON * rr.hypot(ri);
                        if m > BAIL_SQUARED {
                            n_esc += 1;
                            err_esc_max = err_esc_max.max(rel);
                            let margin = m.sqrt() - 16.0;
                            if margin > 0.0 {
                                ratio_esc_max = ratio_esc_max.max(zerr / margin);
                            }
                            if zerr > 0.25 * margin {
                                bad_esc += 1;
                            }
                            if prev_zerr > 0.25 * (16.0 - prev_m.sqrt().max(0.0)) && iter > 0 {
                                bad_prev += 1;
                            }
                            escaped = true;
                            break;
                        }
                        prev_m = m;
                        prev_zerr = zerr;
                        let dabs = dre.hypot(dzi);
                        let rabs = rr.hypot(ri);
                        let ratio = if rabs + dabs > 0.0 { dabs / (rabs + dabs) } else { 0.0 };
                        rel = rel * (1.0 + ratio) + 3.0 * f64::EPSILON * (1.0 + rabs);
                        let rr2 = 2.0 * orbit.z_re(i);
                        let ri2 = 2.0 * orbit.z_im(i);
                        let ndre = rr2 * dre - ri2 * dzi + dre * dre - dzi * dzi + dcx;
                        let ndzi = rr2 * dzi + ri2 * dre + (dre + dre) * dzi + dcy;
                        dre = ndre;
                        dzi = ndzi;
                    }
                    if !escaped {
                        n_surv += 1;
                        err_surv_max = err_surv_max.max(rel);
                        err_surv_med.push(rel);
                    }
                }
            }
            err_surv_med.sort_by(f64::total_cmp);
            let med = if err_surv_med.is_empty() { 0.0 } else { err_surv_med[err_surv_med.len() / 2] };
            println!(
                "{label:<14} wild {:>6} plain_end {:>5} | esc {n_esc} err_max {err_esc_max:.3e} ratio_max {ratio_esc_max:.3e} bad_esc(10%margin) {bad_esc} bad_prev {bad_prev} | surv {n_surv} err_med {med:.3e} err_max {err_surv_max:.3e}",
                view.max_iter(), wild
            );
        }
    }

    /// TEMP diagnostic: shallow parity view, groups on/off vs direct.
    #[test]
    #[ignore]
    fn shallow_diag() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        set_sa_skip(false);
        set_bla(true);
        set_adaptive_norm(false);
        set_analytic_interior(false);
        let view = View::new(0.3221, 0.0493, crate::view::BASE_SCALE);
        let (w, h) = (96u32, 96u32);
        let mut g = vec![0u32; (w * h) as usize];
        let mut s = vec![0u32; (w * h) as usize];
        let mut d = vec![0u32; (w * h) as usize];
        set_simd_groups(true);
        render(&view, w, h, &mut g);
        set_simd_groups(false);
        render(&view, w, h, &mut s);
        render_direct(&view, w, h, &mut d);
        println!("group vs direct: exact {:.4}% near {:.4}%", exact_fraction(&g, &d) * 100.0, near_fraction(&g, &d) * 100.0);
        println!("scalar vs direct: exact {:.4}% near {:.4}%", exact_fraction(&s, &d) * 100.0, near_fraction(&s, &d) * 100.0);
        println!("group vs scalar: exact {:.4}% near {:.4}%", exact_fraction(&g, &s) * 100.0, near_fraction(&g, &s) * 100.0);
        let mut n = 0;
        for i in 0..s.len() {
            if max_channel_diff(s[i], d[i]) > 2 && n < 10 {
                println!("scalar diff col {} row {} scalar {:#x} direct {:#x} group {:#x}", i % 96, i / 96, s[i], d[i], g[i]);
                n += 1;
            }
        }
        // Trace pixel (62, 0).
        let mut orbit = ReferenceOrbitN::new();
        orbit.build_into(&view.center_re, &view.center_im, view.max_iter(), crate::fxn::frac_for_scale(view.scale));
        println!("wild {} period {:?} max_iter {}", orbit.wild_from, orbit.period, view.max_iter());
        let palette = Palette::build(view.depth());
        let dcx = (62f64 - 48.0) * view.scale;
        let dcy = -((0f64 - 48.0) * view.scale);
        let frame = FrameCtx {
            reference: &orbit,
            center_re: &view.center_re,
            center_im: &view.center_im,
            step: view.scale,
            frac: view.center_re.frac.max(view.center_im.frac).max(frac_for_scale(view.scale)),
            half_w: 48.0,
            half_h: 48.0,
            ref_x_px: 0.0,
            ref_y_px: 0.0,
            max_iter: view.max_iter(),
            skip: 0,
            seed_re: 0.0,
            seed_im: 0.0,
            seed_bmag: 0.0,
            seed_berr: 0.0,
            seed_c2: 0.0,
            seed_rrepr: 0.0,
            retire: true,
            diag: None,
        };
        let (color, outcome) = shade_perturbed(&frame, dcx / view.scale, dcy / view.scale, &palette);
        println!("pixel (62,0) dcx {dcx} dcy {dcy} -> color {color:#x} outcome {:?}", outcome as u8);
        let frac = crate::fxn::frac_for_scale(view.scale);
        let cx = view.center_re.add(&FxN::from_f64(dcx, frac));
        let cy = view.center_im.add(&FxN::from_f64(dcy, frac));
        println!("shade_reduced: {:#x}", shade_reduced(&cx, &cy, view.max_iter(), &palette));
        println!("shade generic: {:#x}", shade(&cx, &cy, view.max_iter(), &palette));
        set_sa_skip(true);
        set_simd_groups(true);
    }

    /// TEMP diagnostic: trace false-escape pixels on spiral 1e-16.
    #[test]
    #[ignore]
    fn false_esc_trace() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        set_adaptive_norm(false);
        let view = View::new(-1.749_438_805_518_34, 6e-16, 1e-16);
        let (w, h) = (96u32, 96u32);
        let mut p = vec![0u32; (w * h) as usize];
        let mut d = vec![0u32; (w * h) as usize];
        set_simd_groups(false);
        render(&view, w, h, &mut p);
        render_direct(&view, w, h, &mut d);
        let interior = interior_color(view.depth());
        let mut found = 0;
        for i in 0..p.len() {
            if p[i] != interior && d[i] == interior && found < 3 {
                found += 1;
                let (col, row) = (i % 96, i / 96);
                println!("false-esc pixel col {col} row {row}");
                let mut orbit = ReferenceOrbitN::new();
                orbit.build_into(&view.center_re, &view.center_im, view.max_iter(), crate::fxn::frac_for_scale(view.scale));
                let skip = sa_skip(&mut orbit, w, h, view.scale, view.max_iter());
                println!("  wild {} skip {skip} plain_end {}", orbit.wild_from, if orbit.wild_from <= view.max_iter() { orbit.wild_from - 1 } else { view.max_iter() });
                let dcx = ((col as f64) - 48.0) * view.scale;
                let dcy = -((row as f64) - 48.0) * view.scale;
                let (sre, sim) = orbit.seed(skip as usize);
                let (mut dre, mut dzi) = (sre * dcx - sim * dcy, sre * dcy + sim * dcx);
                let mut rel = sre.hypot(sim) * dcx.hypot(dcy);
                let plain_end = orbit.wild_from.saturating_sub(1);
                for iter in skip..plain_end {
                    let i2 = iter as usize;
                    let (rr, ri) = (orbit.z_re(i2), orbit.z_im(i2));
                    let (zr, zi) = (rr + dre, ri + dzi);
                    let m = zr * zr + zi * zi;
                    let zerr = rel * dre.hypot(dzi) + f64::EPSILON * rr.hypot(ri);
                    if m > BAIL_SQUARED {
                        println!("  escapes at iter {iter}: m {m:.3e} zerr {zerr:.3e} margin {:.3e} rel {rel:.3e} |R| {:.3e} |d| {:.3e}", m.sqrt() - 16.0, rr.hypot(ri), dre.hypot(dzi));
                        break;
                    }
                    let dabs = dre.hypot(dzi);
                    let rabs = rr.hypot(ri);
                    let ratio = if rabs + dabs > 0.0 { dabs / (rabs + dabs) } else { 0.0 };
                    rel = rel * (1.0 + ratio) + 3.0 * f64::EPSILON * (1.0 + rabs);
                    let (rr2, ri2) = (2.0 * orbit.z_re(i2), 2.0 * orbit.z_im(i2));
                    dre = rr2 * dre - ri2 * dzi + dre * dre - dzi * dzi + dcx;
                    dzi = rr2 * dzi + ri2 * dre + (dre + dre) * dzi + dcy;
                    if iter % 20 == 0 || iter + 1 == plain_end {
                        println!("  iter {iter}: |R| {rabs:.3e} |d| {dabs:.3e} rel {rel:.3e} zerr {zerr:.3e} m {m:.3e}");
                    }
                }
            }
        }
        set_simd_groups(true);
    }

    /// TEMP diagnostic: report view, retire on/off, group vs direct.
    #[test]
    #[ignore]
    fn retire_diag() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        set_sa_skip(false);
        set_bla(false);
        set_adaptive_norm(false);
        set_distance_estimate(false);
        set_simd_groups(true);
        let view = View::new(-0.4173523165255606, 0.5846491716899038, 4.0974893019030337e-16);
        let (w, h) = (256u32, 256u32);
        let interior = interior_color(view.depth());
        let mut off = vec![0u32; (w * h) as usize];
        let mut on = vec![0u32; (w * h) as usize];
        let mut d = vec![0u32; (w * h) as usize];
        crate::simd::set_retire(false);
        render(&view, w, h, &mut off);
        crate::simd::set_retire(true);
        render(&view, w, h, &mut on);
        render_direct(&view, w, h, &mut d);
        let fi_off = off.iter().zip(&d).filter(|(&a, &b)| a == interior && b != interior).count();
        let fi_on = on.iter().zip(&d).filter(|(&a, &b)| a == interior && b != interior).count();
        println!("retire off: fi {fi_off} exact {:.4}% near {:.4}%", exact_fraction(&off, &d) * 100.0, near_fraction(&off, &d) * 100.0);
        println!("retire on:  fi {fi_on} exact {:.4}% near {:.4}%", exact_fraction(&on, &d) * 100.0, near_fraction(&on, &d) * 100.0);
        println!("on vs off exact {:.4}%", exact_fraction(&on, &off) * 100.0);
        crate::simd::set_retire(false);
        set_sa_skip(true);
        set_bla(true);
    }

    /// The colour-window pre-pass must see the frame's whole escape range,
    /// not just the part before the reference orbit escapes. At this view
    /// (the user's reported "panning makes the colours go wild" location,
    /// zoom 2.6e3) the reference escapes at step ~37 while pixels escape
    /// anywhere up to the budget (355). The sampler once stopped at the old
    /// trust limit, saw only the early escapers, and stretched each pan
    /// frame's colours by a different wild factor (x7.0, x1.2, x6.3, x4.7 on
    /// consecutive pans) although every pixel was correct. The sampler is
    /// now the pixel loop's own rebasing walk: it escapes past the
    /// reference's escape step, the window it measures is wide, and the
    /// colour mapping stays the plain absolute one from pan to pan.
    #[test]
    fn colour_window_sees_the_whole_budget_when_panning() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        set_adaptive_norm(true);
        let base = View::new(-0.5634768433809694, -0.6444034556273662, 1.526720095773717e-6);
        let max_iter = base.max_iter();
        let mut orbit = ReferenceOrbitN::new();
        orbit.build_into(&base.center_re, &base.center_im, max_iter, frac_for_scale(base.scale));
        assert!(
            orbit.wild_from < max_iter / 4,
            "the view's reference must escape early (wild {}) for this test to mean anything",
            orbit.wild_from
        );
        // The sampler walks past the reference's escape by rebasing.
        let samples = escape_samples(&orbit, base.scale, max_iter, None);
        let latest = samples.iter().copied().fold(0.0f64, f64::max);
        assert!(
            latest > orbit.wild_from as f64 + 16.0,
            "the sampler saw no escape past the reference's (wild {}): latest {latest}",
            orbit.wild_from
        );
        // ... so the window is the frame's real, wide one: no stretch.
        let (w, h) = (96u32, 64u32);
        let mut buf = vec![0u32; (w * h) as usize];
        let absolute = crate::palette::PALETTE_STEP.to_bits();
        for (dx, dy) in [(0.0, 0.0), (7.0, -5.0), (-31.0, 17.0), (0.0, 60.0), (250.0, -130.0)] {
            let mut view = base.clone();
            view.pan(dx, dy);
            let meta = render(&view, w, h, &mut buf);
            assert_eq!(
                meta.norm_inv_bits, absolute,
                "pan ({dx}, {dy}): the colour mapping was stretched (lo {}, inv {})",
                f64::from_bits(meta.norm_lo_bits),
                f64::from_bits(meta.norm_inv_bits)
            );
        }
        // And the frames are still exact against the oracle.
        let mut d = vec![0u32; (w * h) as usize];
        render_direct(&base, w, h, &mut d);
        render(&base, w, h, &mut buf);
        assert_eq!(exact_fraction(&buf, &d), 1.0, "the view's pixels differ from the direct render");
        set_adaptive_norm(true);
    }

    /// The colour-window sampler is the pixel loop: on every sample the
    /// rigorous walk resolves decisively, the sampler's light instantiation
    /// of the same loop returns the identical escape (same step, same |z|²
    /// to the bit) — they differ only in what they do with marginal
    /// decisions, which the pixel path re-derives and the sampler reports
    /// as its approximate count. Pins the two against drifting apart again.
    #[test]
    fn colour_window_sampler_is_the_pixel_loop() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // The last view sits inside the period-2 bulb with exterior in
        // frame: its reference is periodic, so the sampler's interior lock
        // runs — and must never take a sample the rigorous walk escapes.
        for view in [
            View::new(-0.5634768433809694, -0.6444034556273662, 1.526720095773717e-6),
            View::new(-1.749_438_805_518_34, 6e-16, 1e-18),
            View::new(-0.75, 0.1, 1e-6),
            View::new(-1.0, 0.0, 0.1),
        ] {
            let max_iter = view.max_iter();
            let mut orbit = ReferenceOrbitN::new();
            orbit.build_into(&view.center_re, &view.center_im, max_iter, frac_for_scale(view.scale));
            let mut decisive = 0usize;
            let fx_extent = SAMPLE_SPAN_PX * view.scale;
            for idx in 0..SAMPLE_NX * SAMPLE_NY {
                let (j, i) = (idx / SAMPLE_NX, idx % SAMPLE_NX);
                let dcx = ((i as f64 + 0.5) / SAMPLE_NX as f64 - 0.5) * fx_extent;
                let dcy = (0.5 - (j as f64 + 0.5) / SAMPLE_NY as f64) * fx_extent;
                if let Walk::Escaped { iter, m, .. } =
                    walk_delta::<true>(&orbit, dcx, dcy, 0.0, 0.0, 0.0, 0, max_iter)
                {
                    decisive += 1;
                    assert_eq!(
                        perturbed_sn(&orbit, dcx, dcy, max_iter),
                        smooth_count(iter, m),
                        "scale {:e}, sample {idx}",
                        view.scale
                    );
                }
            }
            assert!(decisive >= 32, "scale {:e}: only {decisive} decisive samples", view.scale);
        }
        // All-interior frames on periodic references: every sample locks
        // (nothing escapes) — the deep ones in a small fraction of the walk.
        for view in [View::new(-1.0, 0.0, 1e-15), View::new(-0.6, 0.0, 1e-60)] {
            let max_iter = view.max_iter();
            let mut orbit = ReferenceOrbitN::new();
            orbit.build_into(&view.center_re, &view.center_im, max_iter, frac_for_scale(view.scale));
            assert!(orbit.period.is_some(), "scale {:e}: expected a periodic reference", view.scale);
            assert_eq!(escape_samples(&orbit, view.scale, max_iter, None).len(), 0, "scale {:e}", view.scale);
        }
    }

    /// WP-06/P1.5 gate: the hoisted `walk_delta` (reusing the loop-top `rr/ri`
    /// on non-rebase, `+0.0` on rebase) must be bit-identical to the old
    /// post-rebase reload on every step, including rebases forced by both the
    /// cancellation test and an escaping reference. Returns the walk plus
    /// `(rebase_steps, non_rebase_steps)` so the test proves both paths ran.
    #[allow(clippy::too_many_arguments)]
    fn walk_delta_reload_ref<const RIGOROUS: bool>(
        reference: &ReferenceOrbitN,
        dcx: f64,
        dcy: f64,
        dre0: f64,
        dzi0: f64,
        e0: f64,
        skip: u32,
        max_iter: u32,
    ) -> (Walk, usize, usize) {
        const EPS: f64 = f64::EPSILON;
        let force_last = reference_force_last(reference);
        let rerr = reference.cycle_err;
        let dc1 = dcx.abs() + dcy.abs();
        let dc_err = 2.0 * EPS * dc1;
        let (mut dre, mut dzi, mut e) = (dre0, dzi0, e0);
        let mut k = skip as usize;
        let lock_p = if RIGOROUS { 0 } else { reference.period.map_or(0, |p| p as usize) };
        let mut lock_tick = lock_p;
        let mut lock_prev = (0.0f64, 0.0f64);
        let mut lock_gap = f64::MAX;
        let mut rebases = 0usize;
        let mut non_rebases = 0usize;

        for iter in skip..max_iter {
            let rr = reference.z_re(k);
            let ri = reference.z_im(k);
            let zr = rr + dre;
            let zi = ri + dzi;
            let m = zr * zr + zi * zi;
            if lock_p != 0 {
                lock_tick -= 1;
                if lock_tick == 0 {
                    lock_tick = lock_p;
                    let (dr, di) = (zr - lock_prev.0, zi - lock_prev.1);
                    let gap = dr * dr + di * di;
                    let converged = gap < 0.5 * lock_gap || lock_gap < LOCK_FLOOR;
                    if iter as usize >= 2 * lock_p && gap < PERIOD_TOL2 && converged {
                        return (Walk::Interior, rebases, non_rebases);
                    }
                    lock_gap = gap;
                    lock_prev = (zr, zi);
                }
            }
            let zabs = if RIGOROUS { m.sqrt() } else { 0.0 };
            let ez = if RIGOROUS { e + EPS * ((rr.abs() + ri.abs()) + 2.0 * zabs) + rerr } else { 0.0 };

            if m > BAIL_SQUARED {
                if !RIGOROUS {
                    return (Walk::Escaped { iter, m, zabs: 0.0, ez: 0.0 }, rebases, non_rebases);
                }
                let hi = 16.0 + ez;
                if m > hi * hi {
                    return (Walk::Escaped { iter, m, zabs, ez }, rebases, non_rebases);
                }
                return (Walk::Marginal, rebases, non_rebases);
            }
            if RIGOROUS {
                let lo = 16.0 - ez;
                if ez.is_nan() || ez >= 16.0 || m.is_nan() || m > lo * lo {
                    return (Walk::Marginal, rebases, non_rebases);
                }
            } else if m.is_nan() {
                return (Walk::Marginal, rebases, non_rebases);
            }

            let d2 = dre * dre + dzi * dzi;
            let rebase = m < d2 || k >= force_last;
            if rebase {
                rebases += 1;
                dre = zr;
                dzi = zi;
                k = 0;
                if RIGOROUS {
                    e = ez;
                }
            } else {
                non_rebases += 1;
            }

            // The old reload: unchanged `k` on non-rebase, `R_0` on rebase.
            let rr_u = reference.z_re(k);
            let ri_u = reference.z_im(k);
            let ndre = 2.0 * rr_u * dre - 2.0 * ri_u * dzi + dre * dre - dzi * dzi + dcx;
            let ndzi = 2.0 * rr_u * dzi + 2.0 * ri_u * dre + 2.0 * dre * dzi + dcy;
            if RIGOROUS {
                let r1u = rr_u.abs() + ri_u.abs();
                let d1 = dre.abs() + dzi.abs();
                let nd1 = ndre.abs() + ndzi.abs();
                let scale = 2.0 * r1u * d1 + d1 * d1 + dc1 + nd1;
                e = e * (2.0 * (zabs + ez) + e)
                    + 16.0 * EPS * scale
                    + 2.0 * EPS * r1u * d1
                    + dc_err
                    + if rebase { 0.0 } else { 2.0 * rerr * d1 };
            }
            dre = ndre;
            dzi = ndzi;
            k += 1;
        }
        (Walk::Interior, rebases, non_rebases)
    }

    fn walk_bits(w: Walk) -> (u8, u32, u64, u64, u64) {
        match w {
            Walk::Escaped { iter, m, zabs, ez } => {
                (1, iter, m.to_bits(), zabs.to_bits(), ez.to_bits())
            }
            Walk::Interior => (0, 0, 0, 0, 0),
            Walk::Marginal => (2, 0, 0, 0, 0),
        }
    }

    #[test]
    fn walk_delta_matches_unhoisted_reference() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _globals = TestGlobals;
        let mut after20 = View::default();
        for _ in 0..20 {
            after20.zoom_at(1.0 / crate::ZOOM_STEP, 353.0, 360.0, 1280, 720);
        }
        let views = [
            ("initial", View::default()),
            ("cardioid-boundary", View::new(0.3221, 0.0493, crate::view::BASE_SCALE)),
            ("escaping-reference", View::new(-0.9, 0.3, crate::view::BASE_SCALE)),
            ("spiral-1e-12", View::new(-1.749_438_805_518_34, 6e-16, 1e-12)),
            ("after-20", after20),
        ];
        let mut total_rebases = 0usize;
        let mut total_non_rebases = 0usize;
        for (label, view) in views {
            let max_iter = view.max_iter().min(600);
            let frac = frac_for_scale(view.scale);
            let mut orbit = ReferenceOrbitN::new();
            orbit.build_into(&view.center_re, &view.center_im, max_iter, frac);
            // A 17x17 offset grid over ~16 px around the centre exercises
            // escaping, interior and boundary pixels; both seeded and
            // unseeded starts cover the skip phase.
            for (gy, gx) in (0..17u32).flat_map(|y| (0..17u32).map(move |x| (y, x))) {
                let dcx = (gx as f64 - 8.0) * view.scale;
                let dcy = (gy as f64 - 8.0) * view.scale;
                for skip in [0u32, 3] {
                    let skip = skip.min(max_iter.saturating_sub(1));
                    let seeded = if skip > 0 {
                        let (sr, si) = orbit.seed(skip as usize);
                        (sr * dcx - si * dcy, sr * dcy + si * dcx, 0.0)
                    } else {
                        (0.0, 0.0, 0.0)
                    };
                    let (sr, si, se) = seeded;
                    for rigorous in [false, true] {
                        let new = if rigorous {
                            walk_delta::<true>(&orbit, dcx, dcy, sr, si, se, skip, max_iter)
                        } else {
                            walk_delta::<false>(&orbit, dcx, dcy, sr, si, se, skip, max_iter)
                        };
                        let (old, rebases, non_rebases) = if rigorous {
                            walk_delta_reload_ref::<true>(
                                &orbit, dcx, dcy, sr, si, se, skip, max_iter,
                            )
                        } else {
                            walk_delta_reload_ref::<false>(
                                &orbit, dcx, dcy, sr, si, se, skip, max_iter,
                            )
                        };
                        assert_eq!(
                            walk_bits(new),
                            walk_bits(old),
                            "{label} pixel ({gx},{gy}) skip {skip} rigorous {rigorous}: new != reloaded reference",
                        );
                        total_rebases += rebases;
                        total_non_rebases += non_rebases;
                    }
                }
            }
        }
        assert!(total_rebases > 0, "test never exercised a rebase step");
        assert!(total_non_rebases > 0, "test never exercised a non-rebase step");
    }

    /// Scalar (`SIMD_GROUPS=false`) path end-to-end parity vs the fixed-point
    /// direct oracle after the `walk_delta` hoist: agreement must stay within
    /// the existing ≥99.9% near parity contract on shallow and deep fixtures.
    #[test]
    fn scalar_walk_matches_direct_oracle() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _globals = TestGlobals;
        set_sa_skip(false);
        set_adaptive_norm(false);
        set_analytic_interior(false);
        set_simd_groups(false);
        for (label, view, w, h) in [
            ("cardioid-boundary", View::new(0.3221, 0.0493, crate::view::BASE_SCALE), 32u32, 24u32),
            ("initial", View::default(), 24u32, 16u32),
            ("spiral-1e-12", View::new(-1.749_438_805_518_34, 6e-16, 1e-12), 24u32, 16u32),
        ] {
            let mut scalar = vec![0u32; (w * h) as usize];
            let mut direct = vec![0u32; (w * h) as usize];
            render(&view, w, h, &mut scalar);
            render_direct(&view, w, h, &mut direct);
            let near = near_fraction(&scalar, &direct);
            assert!(near > 0.999, "{label}: scalar vs direct near {:.4}%", near * 100.0);
        }
        set_simd_groups(true);
        set_adaptive_norm(true);
        set_analytic_interior(true);
        set_sa_skip(true);
    }

    /// The re-derivation loop's fixed-point squares must hold an escaped
    /// `z`: the bail check runs before the squaring, so the loop squares
    /// values up to `|z|² + |c| ≈ 272`. The integer part of its limb budget
    /// once held only 2^12, so at the grid precisions that left 12–16
    /// integer bits — every 64 bits of precision, i.e. a scale band every
    /// ~19 decades starting near depth 18 (a zoom crosses each in a few
    /// frames) — the squares wrapped and a third of the re-derived escaping
    /// pixels came back with the wrong colour or verdict. Those grids are
    /// `frac ≡ 48..52 (mod 64)`; this pins the escaping pixels of one
    /// exterior region on several of them against the generic loop.
    #[test]
    fn rederive_holds_escaped_squares_on_short_integer_grids() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let palette = Palette::build(18.57);
        // 12-, 13-, 14-, 15- and 16-bit integer parts under the old sizing;
        // 30 and 66 bits are the ample controls.
        for frac in [162u32, 176, 177, 178, 179, 180, 243] {
            let step = if matches!(frac, 162 | 180) { 3 } else { 8 };
            let interior = palette.interior;
            let (mut checked, mut escaping) = (0usize, 0usize);
            for i in (0..60).step_by(step) {
                for j in (0..50).step_by(step) {
                    let cx = FxN::from_f64(0.1 + i as f64 * 0.5 / 60.0, frac);
                    let cy = FxN::from_f64(0.02 + j as f64 * 0.5 / 50.0, frac);
                    let fast = shade_rederive(&cx, &cy, 2000, &palette);
                    let generic = shade_direct_from(
                        FxN::zero(frac),
                        FxN::zero(frac),
                        cx,
                        cy,
                        0,
                        2000,
                        &palette,
                    );
                    assert_eq!(fast, generic, "frac {frac}: pixel ({i}, {j})");
                    checked += 1;
                    escaping += (generic != interior) as usize;
                }
            }
            assert!(escaping >= checked / 3, "frac {frac}: only {escaping} of {checked} pixels escape");
        }
    }

    /// [`escape_window`]: it needs a quorum of decisive samples, trims to
    /// the bulk of the distribution (a handful of outliers cannot move it),
    /// and refuses windows at the signal floor.
    #[test]
    fn escape_window_needs_a_quorum_and_trims_outliers() {
        // Too few samples: no window.
        assert_eq!(escape_window(&mut [10.0, 11.0, 12.0]), None);
        let mut s: Vec<f64> = (0..24).map(|i| 20.0 + i as f64 * 0.1).collect();
        assert_eq!(escape_window(&mut s), None, "under the quorum");
        // A wide, clean window of 1000 samples: the 1% / 99% percentiles.
        let clean = || (0..1000).map(|i| 20.0 + i as f64 * 0.01).collect::<Vec<f64>>();
        let (lo, w) = escape_window(&mut clean()).expect("a quorum with a real window");
        assert!((lo - 20.10).abs() < 1e-9 && (w - 9.80).abs() < 1e-9, "lo {lo} w {w}");
        // Five outliers at either end (0.5% each — inside the trim; the old
        // 0.5%/99.5% trim spanned them) barely move it.
        let mut s = clean();
        s.extend([0.0; 5]);
        s.extend([1e6; 5]);
        let (lo2, w2) = escape_window(&mut s).expect("still a window");
        assert!(
            (lo2 - lo).abs() < 0.15 && (w2 - w).abs() < 0.15,
            "outliers moved the window: lo {lo2} w {w2} vs lo {lo} w {w}"
        );
        // Shuffled input: the window does not depend on sample order.
        let mut s = clean();
        s.reverse();
        assert_eq!(escape_window(&mut s), Some((lo, w)));
        // A collapsed window at the noise floor is not signal.
        let mut s: Vec<f64> = (0..200).map(|i| 1000.0 + i as f64 * 1e-12).collect();
        assert_eq!(escape_window(&mut s), None);
        // ... while one just above it is.
        let mut s: Vec<f64> = (0..200).map(|i| 1000.0 + i as f64 * 1e-10).collect();
        assert!(escape_window(&mut s).is_some());
    }

    /// The unstable window sort must give the exact same finite-value
    /// window/percentiles as the old stable sort, including duplicate-heavy
    /// sample sets and outliers, independent of input order.
    #[test]
    fn escape_window_unstable_sort_matches_stable_with_duplicates_and_outliers() {
        let mut base: Vec<f64> = (0..400).map(|i| 30.0 + (i % 7) as f64 * 0.75).collect();
        base.extend([30.0; 25]);
        base.extend([0.0; 7]);
        base.extend([1.0e9; 9]);
        base.extend([1.5e5; 3]);
        let mut got = base.clone();
        let got_window = escape_window(&mut got);
        let mut stable = base.clone();
        stable.sort_by(f64::total_cmp);
        let n = stable.len();
        let lo = stable[(n as f64 * 0.01) as usize];
        let hi = stable[((n as f64 * 0.99) as usize).min(n - 1)];
        let w = hi - lo;
        let want = (w.is_finite() && w >= ADAPTIVE_MIN_SIGNAL).then_some((lo, w));
        assert_eq!(
            got_window.map(|(a, b)| (a.to_bits(), b.to_bits())),
            want.map(|(a, b)| (a.to_bits(), b.to_bits())),
            "unstable sort changed the escape window",
        );
        assert_eq!(got.len(), stable.len());
        assert!(
            got.iter().zip(&stable).all(|(a, b)| a.total_cmp(b) == std::cmp::Ordering::Equal),
            "unstable sort changed the sorted multiset",
        );
        // Permutation invariance with the same duplicate/outlier mix.
        let mut shuffled = base.clone();
        shuffled.rotate_left(137);
        shuffled.reverse();
        assert_eq!(
            escape_window(&mut shuffled).map(|(a, b)| (a.to_bits(), b.to_bits())),
            got_window.map(|(a, b)| (a.to_bits(), b.to_bits())),
        );
    }

    /// A frame whose centre lies near a Misiurewicz point — the user's
    /// reported "hole" (centre -0.70849,0.30854, zoom 2.5e11) — has no
    /// interior at all: every pixel escapes. Its reference orbit passes
    /// within 2e-11 of a repelling 2-cycle on steps 10–14, which fired the
    /// cycle detection, truncated the reference to 14 fake points and
    /// flagged it periodic; the pixels were then computed against a cycle
    /// the true orbit leaves (0.8% of the frame matched the oracle), and the
    /// group loop's period lock retired every pixel tracking it — the whole
    /// frame black. The detection now commits only attracting cycles; this
    /// pins the frame: reference not truncated, every pixel the oracle's.
    #[test]
    fn misiurewicz_centre_frame_has_no_false_interior() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let view = View::new(-0.7084906202417728, 0.30853658693241465, 1.613335761796826e-14);
        let max_iter = view.max_iter();
        let mut orbit = ReferenceOrbitN::new();
        orbit.build_into(&view.center_re, &view.center_im, max_iter, frac_for_scale(view.scale));
        assert_eq!(orbit.period, None, "a repelling cycle truncated the reference");
        assert!(orbit.wild_from < max_iter, "the centre's orbit escapes (wild {})", orbit.wild_from);
        assert_eq!(orbit.stored_len(), orbit.wild_from as usize + 1);

        // Small frame: the fixed-point oracle is slow in debug builds (the
        // orbit-level test in `orbit` pins the root cause on its own), and
        // odd sizes exercise the group loop's scalar tail lanes too.
        let (w, h) = (40u32, 23u32);
        let interior = interior_color(view.depth());
        let mut d = vec![0u32; (w * h) as usize];
        let mut g = vec![0u32; (w * h) as usize];
        let mut sc = vec![0u32; (w * h) as usize];
        set_simd_groups(true);
        crate::simd::set_retire(true);
        render(&view, w, h, &mut g);
        set_simd_groups(false);
        render(&view, w, h, &mut sc);
        render_direct(&view, w, h, &mut d);
        for (path, buf) in [("group", &g), ("scalar", &sc)] {
            let false_int = buf.iter().zip(&d).filter(|(&a, &b)| a == interior && b != interior).count();
            let false_esc = buf.iter().zip(&d).filter(|(&a, &b)| a != interior && b == interior).count();
            assert_eq!(false_int, 0, "{path}: {false_int} false interior (the hole)");
            assert_eq!(false_esc, 0, "{path}: {false_esc} false escapes");
            let near = near_fraction(buf, &d);
            assert!(near > 0.999, "{path}: only {:.3}% within 2/channel of direct", near * 100.0);
        }
        crate::simd::set_retire(true);
        set_simd_groups(true);
    }

    /// The series seed must not pay for its own worst-case error bound
    /// with exact re-derivations. On a frame whose orbits all stay close to
    /// the reference until it escapes (the "hole" view, near a Misiurewicz
    /// point) the seed's bound made 5–8% of the pixels marginal, and each
    /// exact re-derivation costs about a thousand times the iterations the
    /// seed saved — a 2× net loss. A marginal seeded pixel now retries the
    /// same rigorous walk unseeded first, so a seeded frame re-derives
    /// about as few pixels exactly as an unseeded one, with the same colours.
    #[test]
    fn seeded_marginal_pixels_retry_unseeded_before_the_exact_path() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let view = View::new(-0.7084906202417728, 0.30853658693241465, 1.613335761796826e-14);
        let (w, h) = (160u32, 90u32);
        let n = (w * h) as usize;
        set_simd_groups(true);
        set_sa_skip(true);
        let mut seeded = vec![0u32; n];
        let _ = (exact_rederivations(), unseeded_retries());
        let meta = render(&view, w, h, &mut seeded);
        assert!(meta.seed_skip > 0, "the frame must be seeded for this test to mean anything");
        let seeded_exact = exact_rederivations();
        let (retries, hits) = unseeded_retries();
        set_sa_skip(false);
        let mut unseeded = vec![0u32; n];
        let _ = exact_rederivations();
        render(&view, w, h, &mut unseeded);
        let unseeded_exact = exact_rederivations();
        set_sa_skip(true);
        assert!(
            retries > n / 50,
            "only {retries} marginal pixels retried: the retry is not exercised"
        );
        assert!(
            hits >= retries * 9 / 10,
            "only {hits} of {retries} retries resolved unseeded"
        );
        assert!(
            seeded_exact <= unseeded_exact + retries / 10 + 8,
            "the seeded frame sent {seeded_exact} pixels to the exact path, the unseeded one {unseeded_exact}"
        );
        assert!(
            near_fraction(&seeded, &unseeded) > 0.999,
            "the seeded frame's colours left the unseeded render's"
        );
    }

    /// The fast dynamic-limb re-derivation must agree bit-for-bit with the
    /// generic full-grid FxN direct loop at shallow, deep and extreme depths
    /// (including past the old fixed frac-128 truncation wall).
    #[test]
    fn shade_rederive_matches_generic() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        for view in [
            View::new(-0.4173523165255606, 0.5846491716899038, 4.0974893019030337e-16),
            View::new(-1.749_438_805_518_34, 6e-16, 1e-24),
            View::new(-1.749_438_805_518_34, 6e-16, 1e-40),
            View::new(0.05124443919366991, 0.6556317306998138, 2.0331087593157741e-19),
        ] {
            let palette = Palette::build(view.depth());
            let frac = frac_for_scale(view.scale);
            let step = if view.depth() > 30.0 { 4 } else { 23 };
            for row in (0..48).step_by(step) {
                let dcy = -((row as f64) - 24.0) * view.scale;
                for col in (0..48).step_by(step) {
                    let dcx = ((col as f64) - 24.0) * view.scale;
                    let cx = view.center_re.add(&FxN::from_f64(dcx, frac));
                    let cy = view.center_im.add(&FxN::from_f64(dcy, frac));
                    let fast = shade_rederive(&cx, &cy, view.max_iter(), &palette);
                    let generic = shade_direct_from(
                        FxN::zero(frac),
                        FxN::zero(frac),
                        cx,
                        cy,
                        0,
                        view.max_iter(),
                        &palette,
                    );
                    assert_eq!(fast, generic, "mismatch at depth {:.1} col {col} row {row}", view.depth());
                }
            }
        }
    }

    /// Shipping-config accuracy matrix: every view is checked against the
    /// full-precision direct oracle (group and scalar paths, odd sizes,
    /// adaptive colour mapping on, seeds on). Exact decisions are required —
    /// zero false escapes / false interiors — and colours within 2/channel;
    /// deep views past the old 1e-32 accuracy ladder (1e-40 … 1e-80) and
    /// non-multiple-of-8 widths are included so a new frame class cannot
    /// silently fall through a tuned gate.
    #[test]
    fn shipping_accuracy_matrix() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        set_adaptive_norm(true);
        set_sa_skip(true);
        set_bla(false);
        set_distance_estimate(false);
        let views: Vec<(&str, View)> = vec![
            ("s1e-40", View::new(-1.749_438_805_518_34, 6e-16, 1e-40)),
            ("s1e-52", View::new(-1.749_438_805_518_34, 6e-16, 1e-52)),
            ("s1e-80", View::new(-1.749_438_805_518_34, 6e-16, 1e-80)),
            ("s1e-18", View::new(-1.749_438_805_518_34, 6e-16, 1e-18)),
            ("report", View::new(-0.4173523165255606, 0.5846491716899038, 4.0974893019030337e-16)),
            ("shallow", View::new(0.3221, 0.0493, crate::view::BASE_SCALE)),
            ("seahorse", View::new(-0.75, 0.1, 1e-6)),
            ("cardioid", View::new(-0.6, 0.0, 1e-18)),
            ("bulb", View::new(-0.95, 0.0, 1e-20)),
            ("cusp", View::new(0.25, 0.0, 1e-10)),
            ("elephant", View::new(-0.125, 0.65, 1e-14)),
            ("wild", View::new(-0.9, 0.3, crate::view::BASE_SCALE)),
        ];
        for (label, view) in &views {
            let (w, h) = if view.scale < 1e-30 {
                (24, 17)
            } else if view.scale < 1e-16 {
                (48, 37)
            } else if view.scale < 1e-8 {
                (64, 45)
            } else {
                (73, 53)
            };
            let n = (w * h) as usize;
            let interior = interior_color(view.depth());
            let mut g = vec![0u32; n];
            let mut sc = vec![0u32; n];
            let mut d = vec![0u32; n];
            set_simd_groups(true);
            render(view, w, h, &mut g);
            set_simd_groups(false);
            render(view, w, h, &mut sc);
            render_direct(view, w, h, &mut d);
            for (path, buf) in [("group", &g), ("scalar", &sc)] {
                let false_int = buf
                    .iter()
                    .zip(&d)
                    .filter(|(&a, &b)| a == interior && b != interior)
                    .count();
                let false_esc = buf
                    .iter()
                    .zip(&d)
                    .filter(|(&a, &b)| a != interior && b == interior)
                    .count();
                let near = near_fraction(buf, &d);
                assert_eq!(false_int, 0, "{label} {path}: {false_int} false interior");
                assert_eq!(false_esc, 0, "{label} {path}: {false_esc} false escapes");
                assert!(
                    near > 0.999,
                    "{label} {path}: only {:.4}% within 2/channel of direct",
                    near * 100.0
                );
            }
            assert!(
                near_fraction(&g, &sc) > 0.999,
                "{label}: group vs scalar {:.4}%",
                near_fraction(&g, &sc) * 100.0
            );
        }
        set_simd_groups(true);
        set_sa_skip(true);
        set_bla(true);
        set_adaptive_norm(true);
    }

    /// Resolution invariance of the colour mapping and shading: a half-res
    /// frame covering the same extent must match the full-res frame at every
    /// even sample point. The adaptive range pre-pass samples a fixed central
    /// span in view-scale units, so the motion divisor cannot change the
    /// palette mapping between a moving frame and the settled frame.
    #[test]
    fn reduced_motion_frame_matches_settled_colors() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        set_adaptive_norm(true);
        set_bla(false);
        let (w, h) = (96u32, 64u32);
        let (rw, rh) = (48u32, 32u32);
        let views = [
            View::new(-1.749_438_805_518_34, 6e-16, 1e-18),
            View::new(-1.749_438_805_518_34, 6e-16, 1e-24),
            View::new(-0.4173523165255606, 0.5846491716899038, 4.0974893019030337e-16),
            View::new(-0.75, 0.1, 1e-6),
        ];
        for view in views {
            let step = view.scale * 2.0;
            let mut full = vec![0u32; (w * h) as usize];
            let mut half = vec![0u32; (rw * rh) as usize];
            render(&view, w, h, &mut full);
            render_extents(&view, step, rw, rh, &mut half);
            let mut near = 0usize;
            for y in 0..rh as usize {
                for x in 0..rw as usize {
                    let p = half[y * rw as usize + x];
                    let q = full[(2 * y) * w as usize + 2 * x];
                    if max_channel_diff(p, q) <= 2 {
                        near += 1;
                    }
                }
            }
            let frac = near as f64 / half.len() as f64;
            assert!(
                frac > 0.999,
                "scale {:e}: reduced frame matched only {:.3}%",
                view.scale,
                frac * 100.0
            );
        }
        set_bla(true);
    }

    /// Dragging must never copy stale colours: a blit with mismatched
    /// metadata falls back to a full render, producing the full render's
    /// exact pixels (including when the adaptive stretch differs between
    /// the two centres).
    #[test]
    fn blit_with_mismatched_meta_matches_full_render() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        set_adaptive_norm(true);
        use rayon::ThreadPoolBuilder;
        let pool = ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        let (w, h) = (64u32, 48u32);
        let view = View::new(-0.4173523165255606, 0.5846491716899038, 4.0974893019030337e-16);
        let mut panned = view.clone();
        panned.pan(5.0, -3.0);
        let mut prev = vec![0u32; (w * h) as usize];
        let mut full = vec![0u32; (w * h) as usize];
        let mut blitted = vec![0u32; (w * h) as usize];
        render(&view, w, h, &mut prev);
        render(&panned, w, h, &mut full);
        let bad_meta = RenderMeta { seed_skip: 1, ..RenderMeta::default() };
        let mut orbit = ReferenceOrbitN::new();
        render_blit_in(
            &pool,
            &mut orbit,
            &panned,
            panned.scale,
            w,
            h,
            &prev,
            bad_meta,
            5,
            -3,
            &mut blitted,
        );
        assert!(near_fraction(&blitted, &full) > 0.999);
    }

    /// The static-view setup cache reuses the reference orbit, adaptive
    /// window pre-pass and seed setup for an unchanged view/geometry, and
    /// produces bit-identical output.
    #[test]
    fn static_view_reuses_setup_cache() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        set_adaptive_norm(true);
        set_sa_skip(true);
        use rayon::ThreadPoolBuilder;
        let pool = ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        let (w, h) = (96u32, 64u32);
        let view = View::new(-0.75, 0.1, 1e-6);
        let mut orbit = ReferenceOrbitN::new();
        let mut a = vec![0u32; (w * h) as usize];
        let mut b = vec![0u32; (w * h) as usize];
        let _ = setup_cache_hits();
        let meta_a = render_extents_in(&pool, &mut orbit, &view, view.scale, w, h, &mut a);
        let first = setup_cache_hits();
        assert_eq!(first, [0, 0, 0], "first render must miss every cache");
        let meta_b = render_extents_in(&pool, &mut orbit, &view, view.scale, w, h, &mut b);
        let second = setup_cache_hits();
        assert_eq!(a, b, "cached render changed pixels");
        assert_eq!(meta_a, meta_b, "cached render changed metadata");
        assert_eq!(second, [1, 1, 1], "static view did not reuse all setup caches");
        // A changed view invalidates the orbit/window/seed caches and still
        // matches a fresh render.
        let other = View::new(-0.7, 0.2, 1e-6);
        let mut c = vec![0u32; (w * h) as usize];
        let mut fresh = vec![0u32; (w * h) as usize];
        render_extents_in(&pool, &mut orbit, &other, other.scale, w, h, &mut c);
        render(&other, w, h, &mut fresh);
        assert_eq!(c, fresh, "changed view differs from a fresh render");
        assert_eq!(setup_cache_hits()[0], 0, "changed view reused the old orbit");

        // Flipping the seed flag invalidates the seed cache (the orbit and
        // pre-pass caches stay valid) and still matches a fresh render.
        set_sa_skip(false);
        let mut d = vec![0u32; (w * h) as usize];
        let mut fresh_off = vec![0u32; (w * h) as usize];
        let meta_off = render_extents_in(&pool, &mut orbit, &other, other.scale, w, h, &mut d);
        render(&other, w, h, &mut fresh_off);
        let hits = setup_cache_hits();
        set_sa_skip(true);
        assert_eq!(d, fresh_off, "seed-flag change differs from a fresh render");
        assert_eq!(meta_off.seed_skip, 0);
        assert_eq!(hits[0], 1, "orbit cache should survive a seed-flag change");
        assert_eq!(hits[2], 0, "seed cache should be invalidated by its flag");
    }

    /// Regression (P2.1), deterministic shade-seam reproduction: changing
    /// the color-cycle phase changes the rendered pixels (the ramp offset
    /// and interior tint are built into `Palette`) and now changes
    /// `RenderMeta.cycle_phase_bits`. Passing the old phase's metadata to
    /// `render_blit_in` at the new phase therefore fails the metadata check
    /// and falls back to rendering the frozen phase instead of identity-
    /// copying the stale phase's pixels.
    #[test]
    fn cycle_phase_change_stale_blit_mismatch_meta() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _globals = TestGlobals;
        use rayon::ThreadPoolBuilder;
        let pool = ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        let (w, h) = (32u32, 24u32);
        let view = View::default();

        crate::palette::set_cycle_phase(0.0);
        let mut prev = vec![0u32; (w * h) as usize];
        let prev_meta = render(&view, w, h, &mut prev);
        assert_eq!(prev_meta.seed_skip, 0, "the stale-blit gate needs seed_skip == 0");

        crate::palette::set_cycle_phase(2048.0);
        let mut fresh = vec![0u32; (w * h) as usize];
        let fresh_meta = render(&view, w, h, &mut fresh);

        let mut blitted = vec![0u32; (w * h) as usize];
        let mut orbit = ReferenceOrbitN::new();
        let got_meta = render_blit_in(
            &pool,
            &mut orbit,
            &view,
            view.scale,
            w,
            h,
            &prev,
            prev_meta,
            0,
            0,
            &mut blitted,
        );
        crate::palette::set_cycle_phase(0.0);

        assert_ne!(prev, fresh, "the two cycle phases should render differently");
        assert_eq!(prev_meta.palette_gen, fresh_meta.palette_gen);
        assert_eq!(
            prev_meta.cycle_phase_bits,
            0f64.to_bits(),
            "phase-0 render must stamp phase 0"
        );
        assert_eq!(
            fresh_meta.cycle_phase_bits,
            2048f64.to_bits(),
            "frozen render must stamp its own phase"
        );
        assert_ne!(
            prev_meta, fresh_meta,
            "RenderMeta must distinguish the two cycle phases"
        );
        assert_eq!(got_meta, fresh_meta);
        let differing = blitted.iter().zip(&fresh).filter(|(a, b)| a != b).count();
        assert!(
            differing == 0,
            "identity blit copied the pre-freeze phase over the frozen-phase frame ({differing}/{} pixels differ)",
            fresh.len()
        );
    }

    /// Regression (P2.1): `Palette::build` captures the cycle phase once in
    /// its snapshot and derives both `phase_lut` (ramp offset) and the
    /// interior tint from that same value. Concurrent phase changes can no
    /// longer tear a palette: this stress test builds palettes while a
    /// bounded thread toggles the phase between two known slots (with extra
    /// contention on the override mutex, widening any read gap) and checks
    /// that each built palette's `color(probe)` and `interior` agree with the
    /// SAME reference phase.
    #[test]
    fn palette_build_phase_snapshot_is_atomic() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _globals = TestGlobals;
        let depth = 0.7f64;
        let phase_a = 0.0f64;
        let phase_b = 2048.0f64;
        let probe_sn = 3.25f64;

        crate::palette::set_cycle_phase(phase_a);
        let ref_a = Palette::build(depth);
        crate::palette::set_cycle_phase(phase_b);
        let ref_b = Palette::build(depth);
        let a_color = ref_a.color(probe_sn);
        let b_color = ref_b.color(probe_sn);
        crate::palette::set_cycle_phase(phase_a);
        assert_ne!(ref_a.interior, ref_b.interior, "test phases need distinct interior tints");
        assert_ne!(a_color, b_color, "test phases need distinct ramp slots");

        let stop = AtomicBool::new(false);
        let start = Instant::now();
        let mismatch = std::thread::scope(|s| {
            let toggler = s.spawn(|| {
                while !stop.load(Ordering::Relaxed) {
                    crate::palette::set_cycle_phase(phase_b);
                    crate::palette::set_cycle_phase(phase_a);
                }
            });
            // interior_color takes PALETTE_OVERRIDE; contending on that
            // mutex stretches the gap between build's two cycle_phase reads.
            let mut lockers = Vec::new();
            for _ in 0..2 {
                lockers.push(s.spawn(|| {
                    while !stop.load(Ordering::Relaxed) {
                        std::hint::black_box(crate::palette::palette_gen());
                    }
                }));
            }
            let mut mismatch: Option<(u32, u32, u32)> = None;
            for _ in 0..300_000 {
                let pal = Palette::build(depth);
                let c = pal.color(probe_sn);
                let expected_interior = if c == a_color {
                    Some(ref_a.interior)
                } else if c == b_color {
                    Some(ref_b.interior)
                } else {
                    None
                };
                if let Some(exp) = expected_interior {
                    if pal.interior != exp {
                        mismatch = Some((c, pal.interior, exp));
                        break;
                    }
                }
                if start.elapsed() > std::time::Duration::from_secs(5) {
                    break;
                }
            }
            stop.store(true, Ordering::Relaxed);
            let _ = toggler.join();
            for h in lockers {
                let _ = h.join();
            }
            mismatch
        });
        crate::palette::set_cycle_phase(0.0);
        assert!(
            mismatch.is_none(),
            "torn Palette snapshot: ramp slot / interior tint from different phases: {mismatch:?}"
        );
    }

    /// Regression (P2.1): `Palette::build` captures the palette override
    /// generation and `render_impl` stamps `RenderMeta.palette_gen` from that
    /// same palette snapshot (never re-reading the global after building the
    /// palette). A concurrent `C` palette swap can therefore never stamp one
    /// generation on pixels rendered with another gradient. This stress test
    /// renders the same view while a bounded thread swaps palettes slowly
    /// enough that consecutive frames share a generation; if one `RenderMeta`
    /// ever maps to two different pixel hashes, metadata and pixels disagree.
    #[test]
    fn render_meta_palette_gen_matches_rendered_pixels() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _globals = TestGlobals;
        crate::palette::reset_palette();
        crate::palette::set_cycle_phase(0.0);
        let (w, h) = (24u32, 18u32);
        let view = View::default();
        let stop = AtomicBool::new(false);
        let start = Instant::now();
        let (mismatch, renders, distinct_metas) = std::thread::scope(|s| {
            let swapper = s.spawn(|| {
                while !stop.load(Ordering::Relaxed) {
                    crate::palette::randomize();
                    std::thread::sleep(std::time::Duration::from_micros(150));
                }
            });
            type MetaKey = (u64, u64, u32, u64, u64);
            let key = |m: RenderMeta| -> MetaKey {
                (m.norm_lo_bits, m.norm_inv_bits, m.seed_skip, m.palette_gen, m.cycle_phase_bits)
            };
            let mut seen: std::collections::HashMap<MetaKey, u64> =
                std::collections::HashMap::new();
            let mut mismatch: Option<(MetaKey, u64, u64)> = None;
            let mut buf = vec![0u32; (w * h) as usize];
            let mut renders = 0usize;
            while renders < 5000 && start.elapsed() < std::time::Duration::from_secs(5) {
                let meta = render(&view, w, h, &mut buf);
                let meta_key = key(meta);
                let hash = buf.iter().fold(1469598103934665603u64, |acc, &p| {
                    (acc ^ p as u64).wrapping_mul(1099511628211)
                });
                if let Some(&old_hash) = seen.get(&meta_key) {
                    if old_hash != hash {
                        mismatch = Some((meta_key, old_hash, hash));
                        break;
                    }
                } else {
                    seen.insert(meta_key, hash);
                }
                renders += 1;
            }
            stop.store(true, Ordering::Relaxed);
            let _ = swapper.join();
            (mismatch, renders, seen.len())
        });
        crate::palette::reset_palette();
        crate::palette::set_cycle_phase(0.0);
        assert!(
            mismatch.is_none(),
            "same RenderMeta produced two pixel hashes ({renders} renders, {distinct_metas} distinct metas): {mismatch:?}"
        );
        assert!(renders >= 20, "too few renders ({renders}) to exercise the race");
    }

    /// Regression (P1.3): a d=2 moving frame (`step = 2 * scale`) followed
    /// by its full-res d=1 settle frame (`step = scale`) of the same view
    /// reuses the reference orbit and pre-pass window cache. The settle's
    /// seed key still changes with the frame geometry, so it recomputes.
    #[test]
    fn orbit_cache_survives_reduced_to_full_settle() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _globals = TestGlobals;
        set_adaptive_norm(true);
        set_sa_skip(true);
        use rayon::ThreadPoolBuilder;
        let pool = ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        let (w, h) = (96u32, 64u32);
        let (rw, rh) = (w / 2, h / 2);
        let view = View::new(-0.75, 0.1, 1e-6);
        let mut orbit = ReferenceOrbitN::new();
        let mut moving = vec![0u32; (rw * rh) as usize];
        let mut settle = vec![0u32; (w * h) as usize];

        let _ = setup_cache_hits();
        render_extents_in(&pool, &mut orbit, &view, view.scale * 2.0, rw, rh, &mut moving);
        let first = setup_cache_hits();
        assert_eq!(first, [0, 0, 0], "first render must miss every cache");

        render_extents_in(&pool, &mut orbit, &view, view.scale, w, h, &mut settle);
        let second = setup_cache_hits();
        let mut fresh = vec![0u32; (w * h) as usize];
        render(&view, w, h, &mut fresh);
        assert_eq!(settle, fresh, "settle pixels differ from a fresh render");
        assert_eq!(
            second, [1, 1, 0],
            "d=2 -> d=1 settle must hit the orbit and pre-pass caches and rebuild the seed (hits: {second:?})"
        );
    }

    /// Active gate for the WP-04/P1.3 fix: building an orbit with the
    /// coarser step-derived frac or the effective coordinate frac (the
    /// centre's grid) must produce bit-identical orbit/seed arrays. The
    /// centre addition aligns each state onto the finer grid after step 0,
    /// so the two grids only differ in metadata today. Checked across the
    /// standard bench fixture matrix at both full-res and d=2 steps (the
    /// latter has a strictly coarser step frac than the centre grid).
    #[test]
    fn orbit_build_effective_frac_matches_floor_frac() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _globals = TestGlobals;
        let mut after20 = View::default();
        for _ in 0..20 {
            after20.zoom_at(1.0 / crate::ZOOM_STEP, 353.0, 360.0, 1280, 720);
        }
        let fixtures: [(&str, View); 11] = [
            ("initial", View::default()),
            ("after-20", after20),
            ("cardioid-boundary", View::new(0.3221, 0.0493, crate::view::BASE_SCALE)),
            ("spiral-1e-12", View::new(-1.749_438_805_518_34, 6e-16, 1e-12)),
            ("spiral-1e-18", View::new(-1.749_438_805_518_34, 6e-16, 1e-18)),
            ("spiral-1e-24", View::new(-1.749_438_805_518_34, 6e-16, 1e-24)),
            ("period2-bulb-1e-15", View::new(-1.0, 0.0, 1e-15)),
            ("deep-interior-1e-15", View::new(-0.95, 0.0, 1e-15)),
            ("misiurewicz", View::new(-0.708_490_620_241_772_8, 0.308_536_586_932_414_65, 1.613_335_761_796_826e-14)),
            ("report-view", View::new(-0.417_352_316_525_560_6, 0.584_649_171_689_903_8, 4.097_489_301_903_033_7e-16)),
            ("escaping-reference", View::new(-0.9, 0.3, crate::view::BASE_SCALE)),
        ];
        let mut strictly_finer = 0usize;
        for (label, view) in fixtures {
            let max_iter = view.max_iter();
            for (step_label, step) in [("full", view.scale), ("d2", view.scale * 2.0)] {
                let step_frac = frac_for_scale(step);
                let coord_frac = view.center_re.frac.max(view.center_im.frac).max(step_frac);
                if step_frac < coord_frac {
                    strictly_finer += 1;
                }
                let mut coarse = ReferenceOrbitN::new();
                let mut fine = ReferenceOrbitN::new();
                coarse.build_into(&view.center_re, &view.center_im, max_iter, step_frac);
                fine.build_into(&view.center_re, &view.center_im, max_iter, coord_frac);
                let tag = format!("{label}/{step_label} (step_frac {step_frac}, coord_frac {coord_frac})");
                assert_eq!(coarse.stored_len(), fine.stored_len(), "{tag}: stored_len");
                assert_eq!(coarse.wild_from, fine.wild_from, "{tag}: wild_from");
                assert_eq!(coarse.period, fine.period, "{tag}: period");
                assert_eq!(coarse.cycle_start, fine.cycle_start, "{tag}: cycle_start");
                assert_eq!(coarse.cycle_len, fine.cycle_len, "{tag}: cycle_len");
                assert_eq!(coarse.bail_from, fine.bail_from, "{tag}: bail_from");
                assert_eq!(coarse.cycle_err.to_bits(), fine.cycle_err.to_bits(), "{tag}: cycle_err");
                let n = coarse.stored_len();
                for i in 0..n {
                    assert_eq!(coarse.z_re(i).to_bits(), fine.z_re(i).to_bits(), "{tag}: zre[{i}]");
                    assert_eq!(coarse.z_im(i).to_bits(), fine.z_im(i).to_bits(), "{tag}: zim[{i}]");
                }
                let seed_end = SEED_TABLE_CAP.min(n.saturating_sub(1));
                coarse.ensure_seed(seed_end);
                fine.ensure_seed(seed_end);
                assert_eq!(coarse.seed_len(), fine.seed_len(), "{tag}: seed_len");
                for i in 0..=seed_end {
                    let (cr, ci) = coarse.seed(i);
                    let (fr, fi) = fine.seed(i);
                    assert_eq!(cr.to_bits(), fr.to_bits(), "{tag}: seed_re[{i}]");
                    assert_eq!(ci.to_bits(), fi.to_bits(), "{tag}: seed_im[{i}]");
                }
            }
        }
        assert!(strictly_finer >= 11, "expected the d=2 steps to exercise a coarser grid");
    }

    /// Active drag-blit geometry coverage for odd framebuffers and 1-pixel
    /// horizontal/vertical/diagonal pans: the blitted frame must match a
    /// full render of the panned view at the parity tolerance, proving the
    /// shifted body and exposed odd-width strip tile without gaps or column
    /// misalignment.
    #[test]
    fn blit_geometry_odd_widths_and_unit_pans() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _globals = TestGlobals;
        set_adaptive_norm(true);
        set_sa_skip(false);
        use rayon::ThreadPoolBuilder;
        let pool = ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        let views = [
            View::new(0.3221, 0.0493, crate::view::BASE_SCALE),
            View::default(),
        ];
        let sizes = [(33u32, 21u32), (31u32, 17u32)];
        let pans = [
            (1.0f64, 0.0f64),
            (0.0, 1.0),
            (1.0, 1.0),
            (-1.0, 1.0),
            (0.0, -1.0),
            (-1.0, -1.0),
            (5.0, -3.0),
            (-7.0, 4.0),
        ];
        for view in views {
            for &(w, h) in &sizes {
                for &(dpx, dpy) in &pans {
                    let mut panned = view.clone();
                    panned.pan(dpx, dpy);
                    let mut prev = vec![0u32; (w * h) as usize];
                    let mut full = vec![0u32; (w * h) as usize];
                    let mut blitted = vec![0u32; (w * h) as usize];
                    let prev_meta = render(&view, w, h, &mut prev);
                    render(&panned, w, h, &mut full);
                    let mut orbit = ReferenceOrbitN::new();
                    render_blit_in(
                        &pool,
                        &mut orbit,
                        &panned,
                        view.scale,
                        w,
                        h,
                        &prev,
                        prev_meta,
                        dpx as i64,
                        (-dpy) as i64,
                        &mut blitted,
                    );
                    let frac = near_fraction(&blitted, &full);
                    assert!(
                        frac > 0.999,
                        "{}x{} pan ({dpx}, {dpy}): odd-size blit matched {:.4}%",
                        w,
                        h,
                        frac * 100.0
                    );
                }
            }
        }
        set_sa_skip(true);
    }

    /// Active metadata gate coverage: every field `RenderMeta` carries must
    /// reject an identity blit when it differs from the frame's metadata,
    /// falling back to a full render that equals a fresh render exactly.
    #[test]
    fn blit_meta_mismatch_fields_fall_back_to_full_render() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _globals = TestGlobals;
        set_adaptive_norm(true);
        set_sa_skip(false);
        use rayon::ThreadPoolBuilder;
        let pool = ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        let (w, h) = (32u32, 24u32);
        let view = View::new(0.3221, 0.0493, crate::view::BASE_SCALE);
        let mut prev = vec![0u32; (w * h) as usize];
        let mut full = vec![0u32; (w * h) as usize];
        let meta = render(&view, w, h, &mut prev);
        render(&view, w, h, &mut full);
        let variants = [
            RenderMeta { norm_lo_bits: meta.norm_lo_bits ^ 1, ..meta },
            RenderMeta { norm_inv_bits: meta.norm_inv_bits ^ 1, ..meta },
            RenderMeta { palette_gen: meta.palette_gen.wrapping_add(1), ..meta },
            RenderMeta { cycle_phase_bits: meta.cycle_phase_bits ^ 1, ..meta },
            RenderMeta { seed_skip: meta.seed_skip.wrapping_add(1), ..meta },
        ];
        for (i, bad) in variants.into_iter().enumerate() {
            assert_ne!(bad, meta, "variant {i} must differ from the frame metadata");
            let mut out = vec![0u32; (w * h) as usize];
            let mut orbit = ReferenceOrbitN::new();
            let got = render_blit_in(
                &pool, &mut orbit, &view, view.scale, w, h, &prev, bad, 0, 0, &mut out,
            );
            assert_eq!(got, meta, "variant {i}: mismatched meta leaked into the frame meta");
            assert_eq!(out, full, "variant {i}: mismatched meta blitted instead of re-rendering");
        }
        // Matching metadata still takes the identity blit (same pixels as a
        // fresh render because the view did not move).
        let mut out = vec![0u32; (w * h) as usize];
        let mut orbit = ReferenceOrbitN::new();
        render_blit_in(
            &pool, &mut orbit, &view, view.scale, w, h, &prev, meta, 0, 0, &mut out,
        );
        assert_eq!(out, full);
        set_sa_skip(true);
    }

    /// The fast direct path (`shade` -> dynamic-limb `shade_fixed`) matches
    /// the generic fixed-point loop at the deepest 19-limb grid.
    #[test]
    fn shade_fast_matches_generic_at_deepest_grid() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        set_distance_estimate(false);
        let frac = frac_for_scale(crate::view::MIN_SCALE);
        assert_eq!(rederive_limbs(frac), 19);
        let palette = Palette::build(0.0);
        for &(x, y) in &[(0.25f64, 0.0f64), (0.1, 0.5), (-0.75, 0.1), (0.4, 0.2)] {
            let cx = FxN::from_f64(x, frac);
            let cy = FxN::from_f64(y, frac);
            let fast = shade(&cx, &cy, 64, &palette);
            let generic = shade_direct_from(
                FxN::zero(frac),
                FxN::zero(frac),
                cx,
                cy,
                0,
                64,
                &palette,
            );
            assert_eq!(fast, generic, "deepest-grid Mismatch at ({x}, {y})");
        }
    }

    /// The old `mul_limbs` exactly as it stood before the fixed-point fast
    /// paths (local zero-filled `[u64; 40]` scratch), for limb-level
    /// equivalence tests.
    #[allow(clippy::needless_range_loop)]
    fn old_mul_limbs_ref<const N: usize>(
        a: [u64; N],
        aneg: bool,
        b: [u64; N],
        bneg: bool,
        frac: u32,
    ) -> ([u64; N], bool) {
        let mut prod = [0u64; 40];
        for k in 0..N {
            let mut carry = 0u128;
            for j in 0..N {
                let t = prod[k + j] as u128 + a[k] as u128 * b[j] as u128 + carry;
                prod[k + j] = t as u64;
                carry = t >> 64;
            }
            prod[k + N] = prod[k + N].wrapping_add(carry as u64);
        }
        let word = (frac / 64) as usize;
        let bit = frac % 64;
        let mut out = [0u64; N];
        let mut carry: u128 = if frac == 0 {
            0
        } else if bit == 0 {
            if word > 0 {
                ((prod[word - 1] >> 63) & 1) as u128
            } else {
                0
            }
        } else {
            ((prod[word] >> (bit - 1)) & 1) as u128
        };
        let mut overflow = false;
        for k in 0..N {
            let lo_idx = word + k;
            let hi_idx = word + k + 1;
            let mut v = 0u128;
            if lo_idx < 2 * N {
                v = (prod[lo_idx] as u128) >> bit;
            }
            if bit != 0 && hi_idx < 2 * N {
                let hi = (prod[hi_idx] as u128) << (64 - bit);
                v |= hi & u64::MAX as u128;
                if k == N - 1 {
                    overflow |= hi >> 64 != 0;
                }
            }
            let t = v + carry;
            out[k] = t as u64;
            carry = t >> 64;
        }
        overflow |= prod[(word + N + 1).min(2 * N)..2 * N].iter().any(|&x| x != 0);
        debug_assert!(
            carry == 0 && !overflow,
            "old mul_limbs overflow (N={N}, frac={frac}): the integer part is undersized"
        );
        let neg = (aneg ^ bneg) && out.iter().any(|&x| x != 0);
        (out, neg)
    }

    fn check_sq_limbs_for_n<const N: usize>(seed: u64) {
        let mut s = seed;
        let mut next = move || {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            s.wrapping_mul(0x2545_F491_4F6C_DD1D)
        };
        // Raw product equality on arbitrary full-width limbs: every limb of
        // the 2N-limb product must match, even when rounding/comparison of
        // the N-limb window would reject it.
        for trial in 0..32 {
            let mut a = [0u64; N];
            for x in a.iter_mut() {
                *x = next();
            }
            if trial == 0 {
                a.fill(u64::MAX);
            }
            if trial == 1 {
                a.fill(0);
                a[0] = 1;
            }
            let mut pm = [0xA5A5_5A5A_DEAD_BEEFu64; PROD_SCRATCH_LIMBS];
            let mut ps = [0x5A5A_A5A5_BEEF_DEADu64; PROD_SCRATCH_LIMBS];
            mul_prod_limbs::<N>(&mut pm, &a, &a);
            sq_prod_limbs::<N>(&mut ps, &a);
            assert_eq!(pm[..2 * N], ps[..2 * N], "N={N} trial={trial}: product limbs");
        }

        // Rounded output vs the old implementation across production and
        // out-of-range fracs (the latter exercise the zero guard for carry
        // reads at indices >= 2N). Operands are bounded so the product fits
        // the N-limb window; debug_assert overflow checks stay live.
        let mut fracs: Vec<u32> = (0..=64 * N as u32).collect();
        fracs.extend([
            64 * N as u32 + 1,
            2 * 64 * N as u32 - 1,
            2 * 64 * N as u32,
            2 * 64 * N as u32 + 63,
        ]);
        for &frac in &fracs {
            for trial in 0..2 {
                let mut a = [0u64; N];
                for x in a.iter_mut() {
                    *x = next();
                }
                let max_bits = ((64 * N + frac as usize) / 2).saturating_sub(2).max(1);
                for (k, x) in a.iter_mut().enumerate() {
                    let start = k * 64;
                    if start >= max_bits {
                        *x = 0;
                    } else if start + 64 > max_bits {
                        let keep = max_bits - start;
                        *x &= (1u64 << keep) - 1;
                    }
                }
                let aneg = (next() & 1) != 0;
                let mut pm = [0xDEAD_BEEF_CAFE_BABEu64; PROD_SCRATCH_LIMBS];
                let mut ps = [0xCAFE_BABE_DEAD_BEEFu64; PROD_SCRATCH_LIMBS];
                let got_mul = mul_limbs::<N>(&mut pm, &a, aneg, &a, aneg, frac);
                let got_sq = sq_limbs::<N>(&mut ps, &a, frac);
                let old = old_mul_limbs_ref::<N>(a, aneg, a, aneg, frac);
                assert_eq!(got_mul, old, "N={N} frac={frac} trial={trial}: mul_limbs vs old");
                assert_eq!(got_sq, got_mul, "N={N} frac={frac} trial={trial}: sq_limbs vs mul_limbs");
                // Zero operand/square stays zero on the same grid.
                let z = [0u64; N];
                let mut pz = [0u64; PROD_SCRATCH_LIMBS];
                assert_eq!(sq_limbs::<N>(&mut pz, &z, frac), ([0u64; N], false));
            }
        }
    }

    #[test]
    fn sq_limbs_matches_old_limbs_across_n_and_frac_grids() {
        macro_rules! check {
            ($($n:literal),* $(,)?) => { $( check_sq_limbs_for_n::<$n>(0x9E37_79B9_7F4A_7C15 ^ $n as u64); )* };
        }
        check!(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19);
    }

    fn check_shade_fixed_for_n<const N: usize>(seed: u64) {
        let mut s = seed;
        let mut next = move || {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            s.wrapping_mul(0x2545_F491_4F6C_DD1D)
        };
        let palette = Palette::build(18.57);
        // Grids whose rederive_limbs is N, including both edges of the band.
        let lo = (64 * N as u32).saturating_sub(87);
        let hi = 64 * N as u32 - 24;
        let fracs = [lo, (lo + hi) / 2, hi];
        for &frac in &fracs {
            assert_eq!(rederive_limbs(frac), N, "frac {frac} should need {N} limbs");
            let mut points = vec![
                (0.25f64, 0.0f64),
                (-0.75, 0.1),
                (-1.0, 0.0),
                (0.1, 0.5),
            ];
            for _ in 0..2 {
                let u = (next() >> 11) as f64 * (1.0 / (1u64 << 53) as f64);
                let v = (next() >> 11) as f64 * (1.0 / (1u64 << 53) as f64);
                points.push((-1.5 + 2.0 * u, -1.0 + 2.0 * v));
            }
            for &(x, y) in &points {
                let cx = FxN::from_f64(x, frac);
                let cy = FxN::from_f64(y, frac);
                let fast = shade_fixed::<N>(&cx, &cy, frac, 96, &palette);
                let generic = shade_direct_from(
                    FxN::zero(frac),
                    FxN::zero(frac),
                    cx,
                    cy,
                    0,
                    96,
                    &palette,
                );
                assert_eq!(fast, generic, "N={N} frac={frac}: pixel ({x}, {y})");
            }
        }
    }

    #[test]
    fn shade_fixed_matches_generic_across_all_limb_counts() {
        let _lock = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        set_distance_estimate(false);
        macro_rules! check {
            ($($n:literal),* $(,)?) => { $( check_shade_fixed_for_n::<$n>(0x1234_5678_9ABC_DEF1 ^ $n as u64); )* };
        }
        check!(2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19);
    }
}
