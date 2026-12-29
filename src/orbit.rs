//! Reference orbit for perturbation-theory rendering, on [`FxN`] — step 2
//! of REWRITE.md (v1's allocating `reference.rs`, retired at step 9).
//!
//! Same design as v1: one fixed-point orbit of the view centre per frame,
//! stored at f64 precision for the per-pixel delta loop, with the `wild_from`
//! trust-limit crossover into exact fixed-point. Two differences:
//!
//! - **Buffer reuse.** The math runs on [`FxN`] (stack, `Copy`), and the
//!   two orbit storage `Vec`s are grown in place by
//!   [`ReferenceOrbitN::build_into`] so consecutive frames reuse their
//!   capacity — the app's worker owns one per thread. Only the used prefix
//!   is overwritten per frame. The series-approximation seed table is a
//!   lazy, capped cache filled on first SA use, not during the build.
//! - **Cycle truncation.** When the centre's orbit settles onto a short cycle
//!   (view centre in the interior of the set), the cycle is detected *during*
//!   the build — the new point is compared against the stored points `p` and
//!   `2p` steps back for every `p ≤ MAX_PERIOD` — and the build stops,
//!   storing prefix + one period only. A fired candidate gets a short
//!   confirmation window so the *smallest* true period wins, matching v1's
//!   period-major post-hoc scan. A candidate only commits when its cycle is
//!   *attracting* (multiplier |λ| < 1): an orbit that merely passes within
//!   the tolerance of a repelling cycle — any centre near a Misiurewicz
//!   point — fires the gap test too, and truncating there would fake the
//!   rest of the reference orbit. The [`z_re`](Self::z_re) /
//!   [`z_im`](Self::z_im) accessors wrap past `cycle_start`, so pixels can
//!   iterate the whole budget against the truncated orbit.
//!
//! Detection is the during-build form of v1's post-hoc `find_period`: the
//! orbit is periodic with period `p` once `|z_n − z_{n−p}|²` *and*
//! `|z_{n−p} − z_{n−2p}|²` are both within [`PERIOD_TOL2`] — two consecutive
//! gaps, so a single close pass can't fake periodicity. The post-hoc scan is
//! kept in the tests as the fallback authority.

use crate::fxn::{FxN, MUL_LIMBS};

/// Largest squared magnitude of the reference orbit we trust in f64. At
/// `|R| = 1e6` the f64 representation error is ~1e-10, invisible next to the
/// smooth-colouring tolerance; beyond that, cancellation in `R + dz` starts
/// eating the pixel's position.
pub const MAX_R2: f64 = 1e12;

/// Longest cycle we look for when probing the centre orbit for periodicity.
/// Bulbs of higher period stay undetected and simply run out the budget.
pub(crate) const MAX_PERIOD: usize = 32;

/// Squared-distance threshold for "these two orbit points are the same
/// point". The fixed-point orbit settles onto a cycle geometrically, and its
/// f64 storage noise floor is ~1e-15, so 1e-10 is far above the noise yet
/// far below any parabolic tail (which decays like ~1/n and never gets
/// close).
pub(crate) const PERIOD_TOL2: f64 = 1e-20;

/// Steps a fired cycle candidate keeps competing before it commits (see the
/// commit rules in `build_impl`): long enough to catch a smaller true period
/// firing a little later — the benign cases all fire within ~15 steps of
/// each other — while costing ≤ this many extra fixed-point steps per frame.
const CONFIRM_WINDOW: usize = 64;

// --- BLA: the binary linear-approximation table ---------------------------

/// One entry of a [`BlaTable`]: an affine block of the delta recurrence,
/// covering `2^k` consecutive steps as the map Δ' = A·Δ + B·δc — while
/// |Δ| stays under the safety radius `r`, the discarded δ² terms don't move
/// the result measurably (mandalart's bivariate linear approximation; the
/// probe's `Blk` shape). `A = (ar, ai)` composes the reference's per-step
/// multipliers 2R; `B = (br, bi)` accumulates the pixel's constant δc;
/// `r` is the block's admission radius and `r2 = r²` is what the loops'
/// per-lane admission tests compare against (squared, like everything).
#[derive(Clone, Copy, Default)]
pub struct Blk {
    pub ar: f64,
    pub ai: f64,
    pub br: f64,
    pub bi: f64,
    pub r: f64,
    pub r2: f64,
    /// Magnitudes of the affine coefficients and their absolute error radii
    /// relative to the exact reference recurrence (including the reference's
    /// f64 storage rounding), used by the verification net's jump bound.
    pub amag: f64,
    pub bmag: f64,
    pub aerr: f64,
    pub berr: f64,
    /// Largest intermediate reference magnitude in the block (escape guard).
    pub rmax: f64,
    /// Bounds on the largest prefix coefficient magnitudes and suffix
    /// amplification inside the block (nonlinear-residual bound).
    pub amax: f64,
    pub bmax: f64,
    pub sufmax: f64,
    /// Quadratic coefficients bounding the nonlinear residual over the
    /// block as `cdd·|d|² + cbd·|d||dc| + cbb·|dc|²`, and a Lipschitz
    /// factor for error propagation through the nonlinear map.
    pub cdd: f64,
    pub cbd: f64,
    pub cbb: f64,
    pub lip: f64,
    /// Minimum intermediate reference magnitude in the block (for the
    /// glitch guard: no internal state may satisfy |z| < |d|).
    pub rmin: f64,
}

/// The binary BLA table for one reference orbit: `levels[k]` holds the
/// blocks of length `2^k`, block `i >> k` covering steps `[i, i + 2^k)` —
/// a power-of-two segment tree over the orbit's plain range. Built once per
/// frame beside the orbit ([`ReferenceOrbitN::build_bla`]) from the
/// reference alone:
///
/// - level 0, block `i`: the single step's pair — `A = 2R_i`, `B = 1`,
///   radius `ε·|A|` (the δ² term's scale against ε|A|, ε = 2⁻²⁴ by default);
/// - merge: block `m` of level `k+1` composes its two length-`2^k` children
///   `x` (first) and `y` (second): `A = A_y·A_x`, `B = A_y·B_x + B_y`, and
///   the composed radius keeps the composition's input bound honest —
///   `r = min(r_x, (r_y − |B_x|·δmax)/|A_x|)`, clamped at 0, where δmax is
///   the frame's largest |δc|. A zero radius kills the block: when the
///   frame's δmax is large relative to ε|A| (the 1e-12 class), the merge
///   rule strangles the whole tree and the table self-gates out.
///
/// The table stops at `plain_end`: blocks are built from complete pairs, so
/// every block lies wholly inside `[0, plain_end)`. Levels stop where the
/// reference's stored orbit does — the build walks the wrapped-index
/// accessors, exactly where the group loops' plain body runs (a cycle-
/// truncated reference never carries a table: BLA gates out on periodic
/// references like the seed does, and the accessors' wrap keeps the
/// semantics sound either way).
#[derive(Default)]
pub struct BlaTable {
    levels: Vec<Vec<Blk>>,
}

impl BlaTable {
    /// Drop the table (an empty table is the invalid state — the loops
    /// read `levels` and never jump on an empty one).
    pub fn clear(&mut self) {
        self.levels.clear();
    }

    /// Whether a table is present.
    pub fn is_valid(&self) -> bool {
        !self.levels.is_empty()
    }

    /// The levels: `levels[k]` = the length-`2^k` blocks, indexed
    /// `i >> k`. Empty when cleared.
    #[inline]
    pub fn levels(&self) -> &[Vec<Blk>] {
        &self.levels
    }

    /// Build the table for `reference`'s plain range `[0, plain_end)` —
    /// see the type's doc for the rules. `eps` is the level-0 radius
    /// constant, `dmax` the frame's largest |δc| (the merge rule's bound).
    pub fn build(&mut self, reference: &ReferenceOrbitN, plain_end: u32, eps: f64, dmax: f64) {
        // The build reads the orbit's raw storage — the wrap is the
        // accessors' semantics, and the fields are reachable in-module.
        self.build_slices(&reference.zre, &reference.zim, plain_end, eps, dmax)
    }

    /// The build proper, over the raw orbit storage: step `i`'s multiplier
    /// is `2·(zre[i] + i·zim[i])`, computed on demand with the same f64
    /// multiply the loop uses. (`ReferenceOrbitN::build_bla` reaches its own
    /// fields this way to satisfy the borrow checker; the wrapped accessors
    /// read the same storage for the plain-range indices BLA uses — the
    /// build stops at `plain_end`, under `wild_from` or the budget, where
    /// stored and wrapped agree.)
    fn build_slices(
        &mut self,
        zre: &[f64],
        zim: &[f64],
        plain_end: u32,
        eps: f64,
        dmax: f64,
    ) {
        self.levels.clear();
        const EPS: f64 = f64::EPSILON;
        let n = (plain_end as usize).min(zre.len().saturating_sub(1));
        if n == 0 {
            return;
        }
        let mut level: Vec<Blk> = Vec::with_capacity(n);
        for i in 0..n {
            let ar = 2.0 * zre[i];
            let ai = 2.0 * zim[i];
            let amag = (ar * ar + ai * ai).sqrt();
            let r = eps * amag;
            let rr = zre[i + 1];
            let ri = zim[i + 1];
            let rmax = (rr * rr + ri * ri).sqrt();
            level.push(Blk {
                ar,
                ai,
                br: 1.0,
                bi: 0.0,
                r,
                r2: r * r,
                amag,
                bmag: 1.0,
                aerr: EPS * amag,
                berr: 0.0,
                rmax,
                amax: amag,
                bmax: 1.0,
                sufmax: 1.0,
                cdd: 1.0,
                cbd: 0.0,
                cbb: 0.0,
                lip: 1.0 + 2.0 * eps,
                rmin: rmax,
            });
        }
        self.levels.push(level);
        loop {
            let k = self.levels.len() - 1;
            if self.levels[k].len() < 2 {
                break;
            }
            let prev = self.levels[k].len();
            let mut cur: Vec<Blk> = Vec::with_capacity(prev / 2);
            let mut m = 0usize;
            while 2 * m + 1 < prev {
                let x = self.levels[k][2 * m];
                let y = self.levels[k][2 * m + 1];
                let (ar, ai) = (y.ar * x.ar - y.ai * x.ai, y.ar * x.ai + y.ai * x.ar);
                let (br, bi) = (y.ar * x.br - y.ai * x.bi + y.br, y.ar * x.bi + y.ai * x.br + y.bi);
                let ax = x.amag;
                let ay = y.amag;
                let bx = x.bmag;
                let amag = (ar * ar + ai * ai).sqrt();
                let bmag = (br * br + bi * bi).sqrt();
                let r = x.r.min(((y.r - bx * dmax) / ax).max(0.0));
                let aerr = ay * x.aerr
                    + ax * y.aerr
                    + x.aerr * y.aerr
                    + 8.0 * EPS * amag;
                let berr = ay * x.berr
                    + bx * y.aerr
                    + y.aerr * x.berr
                    + y.berr
                    + 8.0 * EPS * (ay * bx + y.bmag + bmag);
                let rmax = x.rmax.max(y.rmax);
                let amax = x.amax.max(y.amax * ax);
                let bmax = x.bmax.max(y.bmax + y.amax * bx);
                let sufmax = (x.sufmax * ay).max(y.sufmax);
                // Quadratic residual bound: dropped x_i² terms amplified by
                // the remaining suffix. Merge x (amplified by A_y) and y
                // (its prefixes shifted by x's full affine map).
                let cdd = ay * x.cdd + ax * ax * y.cdd;
                let cbd = ay * x.cbd + ax * (y.cbd + 2.0 * bx * y.cdd);
                let cbb = ay * x.cbb + y.cbb + bx * y.cbd + bx * bx * y.cdd;
                let lip = x.lip * y.lip;
                let rmin = x.rmin.min(y.rmin);
                cur.push(Blk {
                    ar,
                    ai,
                    br,
                    bi,
                    r,
                    r2: r * r,
                    amag,
                    bmag,
                    aerr,
                    berr,
                    rmax,
                    amax,
                    bmax,
                    sufmax,
                    cdd,
                    cbd,
                    cbb,
                    lip,
                    rmin,
                });
                m += 1;
            }
            self.levels.push(cur);
        }
    }

    /// Whether any block above level 0 carries a positive radius — the
    /// table's own verdict that the frame admits jumps at all. The 1e-12
    /// class's δmax (7.3·10⁻¹⁰ against ε = 2⁻²⁴) strangles the merge rule
    /// to zero everywhere; a table of nothing-but-exact steps is the
    /// strangling's fingerprint and gates the frame out before the loops
    /// pay for a scan that can never jump.
    pub fn admits_jumps(&self) -> bool {
        self.levels
            .iter()
            .skip(1)
            .any(|l| l.iter().any(|b| b.r > 0.0))
    }
}

/// Largest index cached by [`ReferenceOrbitN::ensure_seed`] / the largest
/// skip production `sa_skip` / `setup_seed` can request (entries
/// `0..=SEED_TABLE_CAP`, at most 513 values).
pub(crate) const SEED_TABLE_CAP: usize = 512;

/// One reference orbit, precomputed per rendered frame.
///
/// Storage holds `stored_len()` points; indices at or past `cycle_start`
/// wrap through the detected cycle (see [`z_re`](Self::z_re)). The fields
/// past the stored prefix — and the unwritten tail of a reused buffer — are
/// never read by anyone who respects the accessors and the `wild_from`
/// crossover.
#[derive(Default)]
pub struct ReferenceOrbitN {
    /// `R_n` for the stored prefix, f64 approximations of the fixed-point
    /// orbit. On a truncated build this holds prefix + one period only.
    pub zre: Vec<f64>,
    pub zim: Vec<f64>,
    /// Lazy series-approximation seed table cache: `B̂_n`, the linear-
    /// composition coefficient with `B̂_0 = 0` and
    /// `B̂_{n+1} = 2R_n·B̂_n + 1`, so that a pixel whose delta starts at 0 has
    /// `δ_n ≈ B̂_n·dc` for as long as the orbit stays in the linear regime
    /// (the δ² terms negligible). Seeding a pixel at step `n` with `B̂_n·dc`
    /// skips the leading `n` iterations — exact while the regime holds;
    /// [`crate::shade::sa_skip`] picks `n` from a probe grid.
    ///
    /// The cache is cleared by every [`build_into`](Self::build_into) and
    /// filled on demand by [`ensure_seed`](Self::ensure_seed) up to at most
    /// [`SEED_TABLE_CAP`] (513 entries); empty when the frame never uses
    /// SA (direct/periodic/SA-off). [`seed`](Self::seed) also computes a
    /// requested entry on demand without caching when it lies past the
    /// cached prefix.
    pub seed_re: Vec<f64>,
    pub seed_im: Vec<f64>,
    /// First step with `|R_n|² > MAX_R2`, or `steps` if the orbit stays tame.
    /// Pixels that survive to this step fall back to direct iteration.
    pub wild_from: u32,
    /// `steps = max_iter + 1`, so a pixel that survives every step can still
    /// check `|R + dz|²` at the final boundary. Logical length: accessors are
    /// valid for any `i < steps`, wrapping through the cycle when truncated.
    pub steps: usize,
    /// Smallest period `p` of the tail of the centre orbit, if it settled
    /// onto an *attracting* cycle of that period within [`MAX_PERIOD`]
    /// steps (so the centre is in the interior). Interior pixels converging
    /// to the same cycle then satisfy `z_n ≈ z_{n−p}`, which the perturbed
    /// shading tests to shade them as interior long before the iteration
    /// budget runs out.
    pub period: Option<u32>,
    /// First index of the repeating tail: for `i ≥ cycle_start` the
    /// accessors return the point `cycle_start + (i − cycle_start) % cycle_len`.
    pub cycle_start: usize,
    /// Length of the repeating tail in steps; `0` while the orbit is not
    /// known to be periodic (no cycle detected, or it escaped first).
    pub cycle_len: usize,
    /// The frame's BLA table (see [`BlaTable`]) — built by
    /// [`build_bla`](Self::build_bla) beside the orbit, the worker's reused
    /// buffers and all. Empty (invalid) unless the frame gated BLA on: the
    /// group loops read it through [`bla`](Self::bla) and never jump on an
    /// empty table, so a stale table from a previous frame is unreachable
    /// as long as every [`build_into`] caller settles the table the same
    /// way it settles the skip.
    pub bla: BlaTable,
    /// First stored orbit index whose f64 point has `|R_n|² > BAIL_SQUARED`
    /// (or `u32::MAX` when the orbit never leaves the bailout disk within
    /// the stored range). Pixels still alive at this index must rebase to
    /// the start of the reference orbit before stepping further.
    pub bail_from: u32,
    /// Upper bound on the error introduced by cycle truncation: distance
    /// between the stored repeated cycle point and the true orbit's next
    /// point when the cut was made (0 for non-truncated orbits).
    pub cycle_err: f64,
    /// Per-orbit render setup cache (orbit identity, adaptive window, seed):
    /// lets repeated renders of the same view skip rebuilding the reference
    /// orbit and re-running the pre-passes. Cleared by every `build_into`.
    pub(crate) render_cache: crate::shade::RenderCache,
}

impl ReferenceOrbitN {
    pub fn new() -> Self {
        Self::default()
    }

    /// Iterate the view centre for up to `max_iter` steps in fixed-point,
    /// storing each point as f64 for the delta loop. `frac` is the
    /// coordinate grid for this frame (see [`crate::fxn::frac_for_scale`]).
    ///
    /// The orbit storage buffers grow to fit `max_iter + 1` but are never
    /// shrunk or re-zeroed: only the used prefix is written, so back-to-back
    /// frames on one orbit reuse their allocation. The lazy seed table cache
    /// is cleared (its capacity is kept; it is refilled on demand by SA).
    /// Stops early on the trust limit ([`wild_from`](Self::wild_from)) or on
    /// a detected cycle ([`period`](Self::period) /
    /// [`cycle_start`](Self::cycle_start)).
    pub fn build_into(&mut self, center_re: &FxN, center_im: &FxN, max_iter: u32, frac: u32) {
        self.build_impl::<true>(center_re, center_im, max_iter, frac);
    }

    /// [`build_into`](Self::build_into) with cycle detection disabled — the
    /// full `max_iter + 1` point orbit. Test-only: the truncated builds are
    /// checked against these.
    #[cfg(test)]
    fn build_full_into(&mut self, center_re: &FxN, center_im: &FxN, max_iter: u32, frac: u32) {
        self.build_impl::<false>(center_re, center_im, max_iter, frac);
    }

    fn build_impl<const TRUNCATE: bool>(
        &mut self,
        center_re: &FxN,
        center_im: &FxN,
        max_iter: u32,
        frac: u32,
    ) {
        self.render_cache = Default::default();
        let steps = max_iter as usize + 1;
        if self.zre.len() < steps {
            self.zre.resize(steps, 0.0);
            self.zim.resize(steps, 0.0);
        }
        // The lazy seed cache starts empty on every build (its capacity is
        // reused; stale entries from a longer previous orbit are gone).
        self.seed_re.clear();
        self.seed_im.clear();
        self.steps = steps;

        // The centre may sit on a finer grid than this frame needs; shifting
        // it up is exact, so the orbit starts from the exact centre value.
        let mut cre = *center_re;
        cre.rescale_up(frac);
        let mut cim = *center_im;
        cim.rescale_up(frac);
        let mut zx = FxN::zero(frac);
        let mut zy = FxN::zero(frac);
        // One multiplication scratch for the whole build (step 1's measurement:
        // reusing it beats the per-op stack allocation by ~10%).
        let mut scratch = [0u64; MUL_LIMBS];

        self.wild_from = steps as u32;
        self.period = None;
        self.cycle_start = 0;
        self.cycle_len = 0;
        self.bail_from = u32::MAX;
        self.cycle_err = 0.0;

        // Cycle candidate: (period, step at which it fired) — the smallest
        // period seen so far. Committed when it is provably the smallest
        // (p == 1) or the confirmation window has passed (see below).
        let mut cand: Option<(usize, usize)> = None;

        for n in 0..steps {
            let zr = zx.to_f64();
            let zi = zy.to_f64();
            self.zre[n] = zr;
            self.zim[n] = zi;
            if self.bail_from == u32::MAX && zr * zr + zi * zi > crate::shade::BAIL_SQUARED {
                self.bail_from = n as u32;
            }
            if n == max_iter as usize {
                break; // R_max_iter is never read by the pixel loop
            }
            let x2 = zx.sqr_into(&mut scratch);
            let y2 = zy.sqr_into(&mut scratch);
            if x2.to_f64() + y2.to_f64() > MAX_R2 {
                // Past the trust limit: indices from here are never read
                // (pixels cross over at `wild_from`), and squaring an
                // ever-growing orbit would grow without bound — stop here.
                // A pending candidate still commits: v1's post-hoc scan runs
                // over the stored prefix even for wild orbits, so both flags
                // can be set, exactly as there.
                self.wild_from = n as u32;
                if let Some((bp, bn)) = cand {
                    // May be a repelling cycle just left behind: only an
                    // attracting one truncates.
                    let _ = self.commit_cycle(bp, bn);
                }
                break;
            }
            if TRUNCATE {
                // Cycle detection, the during-build form of v1's `find_period`:
                // periodic with period `p` once two consecutive gaps are both
                // within PERIOD_TOL2. Scan `p` ascending so the smallest
                // period at this step wins.
                let mut fired: Option<usize> = None;
                for p in 1..=MAX_PERIOD {
                    if n < 2 * p {
                        break;
                    }
                    let a = n - p;
                    let b = n - 2 * p;
                    let (dr1, di1) = (zr - self.zre[a], zi - self.zim[a]);
                    let (dr2, di2) = (self.zre[a] - self.zre[b], self.zim[a] - self.zim[b]);
                    if dr1 * dr1 + di1 * di1 <= PERIOD_TOL2
                        && dr2 * dr2 + di2 * di2 <= PERIOD_TOL2
                    {
                        fired = Some(p);
                        break;
                    }
                }
                if let Some(p) = fired {
                    if cand.is_none_or(|(bp, _)| p < bp) {
                        cand = Some((p, n));
                    }
                }
                // Commit rules. v1's post-hoc scan is *period-major*: the
                // smallest p that fires at ANY n wins. N-major first-fire can
                // beat it when a submultiple's gap shrinks faster than the
                // true period's — a fixed point with negative multiplier
                // (λ = 2z* < 0) alternates, so its every-other-step gap is
                // ~5× smaller than its one-step gap and p=2 fires ~12 steps
                // before p=1 does. Hence the confirmation window: after a
                // candidate fires, keep iterating up to CONFIRM_WINDOW steps
                // (a smaller p restarts the window); p=1 commits at once,
                // being the global minimum. The window costs ≤ 64 extra
                // fixed-point steps against ~1000 saved on truncated frames.
                if let Some((bp, bn)) = cand {
                    if bp == 1 || n >= bn + CONFIRM_WINDOW {
                        if self.commit_cycle(bp, bn) {
                            break;
                        }
                        // A repelling cycle passed in passing: not a cycle
                        // this orbit settles on. Drop the candidate and keep
                        // looking (a later, attracting one still commits).
                        cand = None;
                    }
                }
            }
            let zxy = zx.mul_into(&zy, &mut scratch);
            let next_x = x2.sub(&y2).add(&cre);
            zy = zxy.add(&zxy).add(&cim);
            zx = next_x;
        }
        // Budget exhausted with a candidate pending: commit it — v1's
        // post-hoc scan over the same prefix would have found it too.
        if self.period.is_none() && self.cycle_len == 0 {
            if let Some((bp, bn)) = cand {
                let _ = self.commit_cycle(bp, bn);
            }
        }
    }

    /// Record a detected cycle of period `p` firing at step `bn` — if the
    /// cycle is attracting. Returns `false` and truncates nothing when it
    /// is not.
    ///
    /// The two-gap test says the orbit *revisits* the same `p` points to
    /// within the tolerance; it cannot say the orbit settles there. An orbit
    /// passing within the tolerance of a repelling cycle on two consecutive
    /// steps fires it as well — a centre near a Misiurewicz point (one
    /// whose orbit is preperiodic onto a repelling cycle) does exactly that
    /// for a dozen steps before being flung out again — and truncating the
    /// reference there replaces the rest of the orbit with a cycle the true
    /// orbit leaves. Every pixel would then be computed against a fake
    /// reference, and the pixel loops' period lock (which trusts a periodic
    /// reference) retires the pixels tracking it: a black hole in a frame
    /// that has no interior at all. The cycle's multiplier settles it:
    /// λ = ∏ 2·z_i over its points; an attracting cycle has |λ| < 1 (the
    /// orbit's distance to it shrinks by |λ| per period, so the truncation
    /// error only decays), a repelling one |λ| > 1.
    ///
    /// The stored prefix keeps the prefix plus one period; `z_bn` itself is
    /// never read back — index `bn` wraps onto `z_{bn−p}` — so the stored
    /// prefix ends at `bn`.
    fn commit_cycle(&mut self, p: usize, bn: usize) -> bool {
        let mut lambda = 1.0f64;
        for i in bn - p..bn {
            lambda *= 2.0 * self.zre[i].hypot(self.zim[i]);
        }
        // Negated on purpose: only a multiplier that is provably below 1
        // commits, so a NaN (never expected) rejects rather than passes.
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        if !(lambda < 1.0) {
            return false;
        }
        self.period = Some(p as u32);
        self.cycle_start = bn - p;
        self.cycle_len = p;
        // Distance between the stored cycle point and the true continuation
        // at the cut: the period gap at `bn`.
        if bn < self.zre.len() {
            let dr = self.zre[bn] - self.zre[bn - p];
            let di = self.zim[bn] - self.zim[bn - p];
            self.cycle_err = (dr * dr + di * di).sqrt();
        }
        true
    }

    /// Number of points actually stored: the full logical length, or the
    /// prefix cut short by the trust limit or the cycle truncation.
    pub fn stored_len(&self) -> usize {
        if self.cycle_len > 0 {
            self.cycle_start + self.cycle_len
        } else {
            (self.wild_from as usize + 1).min(self.steps)
        }
    }

    /// True when the whole frame can be rendered with f64 deltas.
    pub fn perturbed(&self) -> bool {
        self.wild_from == self.steps as u32
    }

    /// Map a logical step index onto the stored prefix, wrapping through the
    /// detected cycle. Valid for any `i < steps`.
    fn wrap(&self, i: usize) -> usize {
        debug_assert!(i < self.steps);
        if self.cycle_len == 0 || i < self.cycle_start {
            i
        } else {
            self.cycle_start + (i - self.cycle_start) % self.cycle_len
        }
    }

    /// `R_i` for any logical step, wrapping past the cycle start.
    #[inline]
    pub fn z_re(&self, i: usize) -> f64 {
        self.zre[self.wrap(i)]
    }

    /// Imaginary part of [`z_re`](Self::z_re).
    #[inline]
    pub fn z_im(&self, i: usize) -> f64 {
        self.zim[self.wrap(i)]
    }

    /// Lazily fill the seed-table cache through `max_index` (clamped to
    /// [`SEED_TABLE_CAP`] and the stored orbit prefix, so at most 513
    /// entries are cached). Uses the exact recurrence
    /// `B̂_{n+1} = 2R_n·B̂_n + 1` with `2.0 * z_re/z_im` on demand, in the
    /// same order and with the same f64 operations the build used. No-op for
    /// an empty orbit; rebuilds clear the cache first.
    pub fn ensure_seed(&mut self, max_index: usize) {
        let stored = self.stored_len();
        if stored == 0 {
            return;
        }
        let end = max_index.min(SEED_TABLE_CAP).min(stored - 1);
        if self.seed_re.is_empty() {
            self.seed_re.push(0.0);
            self.seed_im.push(0.0);
        }
        while self.seed_re.len() <= end {
            let n = self.seed_re.len() - 1;
            let (br, bi) = (self.seed_re[n], self.seed_im[n]);
            let zr = self.zre[n];
            let zi = self.zim[n];
            let rr2 = 2.0 * zr;
            let ri2 = 2.0 * zi;
            let nr = rr2 * br - ri2 * bi + 1.0;
            let ni = rr2 * bi + ri2 * br;
            self.seed_re.push(nr);
            self.seed_im.push(ni);
        }
    }

    /// Number of cached seed-table entries (0 before the first
    /// [`ensure_seed`](Self::ensure_seed); at most `SEED_TABLE_CAP + 1`).
    pub fn seed_len(&self) -> usize {
        self.seed_re.len()
    }

    /// The seed-table coefficient `B̂_i` — a pixel seeded with `B̂_i·dc`
    /// starts its delta iteration at step `i` (see the `seed_re` field).
    /// No cycle wrap: seeds are only taken below the trust limit, on
    /// non-periodic references. Uses the lazily cached prefix; a request
    /// past it is computed on demand from the stored orbit (still bitwise
    /// identical) without growing the cache.
    #[inline]
    pub fn seed(&self, i: usize) -> (f64, f64) {
        if let (Some(&r), Some(&im)) = (self.seed_re.get(i), self.seed_im.get(i)) {
            return (r, im);
        }
        let stored = self.stored_len();
        assert!(
            i < stored,
            "seed index {i} past stored orbit prefix (stored {stored})",
        );
        let mut br = 0.0f64;
        let mut bi = 0.0f64;
        for n in 0..i {
            let rr2 = 2.0 * self.zre[n];
            let ri2 = 2.0 * self.zim[n];
            let nr = rr2 * br - ri2 * bi + 1.0;
            let ni = rr2 * bi + ri2 * br;
            br = nr;
            bi = ni;
        }
        (br, bi)
    }

    /// The frame's BLA table (see [`BlaTable`]); levels empty when the
    /// frame didn't build one.
    #[inline]
    pub fn bla(&self) -> &BlaTable {
        &self.bla
    }

    /// Build this orbit's BLA table — the `build_into` sibling, run once
    /// per frame beside the orbit (see [`BlaTable`]'s doc for the build
    /// rules and what `plain_end` / `eps` / `dmax` are). Builds through
    /// the wrapped accessors, so it stops where the stored orbit does.
    pub fn build_bla(&mut self, plain_end: u32, eps: f64, dmax: f64) {
        // Split borrow: the table is a field of the orbit it's built from.
        let Self { bla, zre, zim, .. } = self;
        bla.build_slices(zre, zim, plain_end, eps, dmax);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::view::View;
    use crate::fxn::frac_for_scale;
    use crate::fxn::FxN;
    use std::time::Instant;

    const TEST_FRAC: u32 = 200;

    fn build_fx(re: f64, im: f64, steps: u32) -> ReferenceOrbitN {
        let c_re = FxN::from_f64(re, TEST_FRAC);
        let c_im = FxN::from_f64(im, TEST_FRAC);
        let mut r = ReferenceOrbitN::new();
        r.build_into(&c_re, &c_im, steps, TEST_FRAC);
        r
    }

    fn build_full(re: f64, im: f64, steps: u32) -> ReferenceOrbitN {
        let c_re = FxN::from_f64(re, TEST_FRAC);
        let c_im = FxN::from_f64(im, TEST_FRAC);
        let mut r = ReferenceOrbitN::new();
        r.build_full_into(&c_re, &c_im, steps, TEST_FRAC);
        r
    }

    /// v1's post-hoc period scan, kept as the fallback authority (v1's
    /// `reference.rs` is retired; the scan lives on here in the tests).
    /// Smallest `p ≤ MAX_PERIOD` such that some
    /// `n` in `2p..steps` has both gaps within [`PERIOD_TOL2`].
    fn find_period(zre: &[f64], zim: &[f64], steps: usize) -> Option<u32> {
        for p in 1..=MAX_PERIOD {
            for n in (2 * p)..steps {
                let gap = |a: usize, b: usize| {
                    let dr = zre[a] - zre[b];
                    let di = zim[a] - zim[b];
                    dr * dr + di * di
                };
                if gap(n, n - p) <= PERIOD_TOL2 && gap(n - p, n - 2 * p) <= PERIOD_TOL2 {
                    return Some(p as u32);
                }
            }
        }
        None
    }

    #[test]
    fn orbit_starts_at_origin_and_matches_one_direct_step() {
        let r = build_fx(-0.6, 0.0, 10);
        assert_eq!((r.zre[0], r.zim[0]), (0.0, 0.0));
        // R_1 = c, R_2 = c² + c (f64 storage, so compare with a hair of slack).
        assert!((r.z_re(1) + 0.6).abs() < 1e-15);
        assert!((r.z_re(2) - (0.36 - 0.6)).abs() < 1e-15);
        assert!(r.z_im(2).abs() < 1e-15);
    }

    #[test]
    fn interior_center_stays_tame() {
        // -0.95 is inside the period-2 bulb: the orbit never wanders far.
        let r = build_fx(-0.95, 0.0, 500);
        assert!(r.perturbed());
    }

    #[test]
    fn escaping_center_goes_wild() {
        // 0.5 is exterior: the orbit escapes quickly, well past MAX_R2.
        let r = build_fx(0.5, 0.0, 500);
        assert!(!r.perturbed());
        assert!(r.wild_from < 20);
    }

    #[test]
    fn period_two_bulb_center_has_period_two() {
        // -0.95 sits inside the period-2 bulb around -1.
        let r = build_fx(-0.95, 0.0, 500);
        assert_eq!(r.period, Some(2));
    }

    #[test]
    fn cardioid_center_has_period_one() {
        // -0.6 is inside the main cardioid: the orbit settles on a fixed point.
        let r = build_fx(-0.6, 0.0, 500);
        assert_eq!(r.period, Some(1));
    }

    /// Only an attracting cycle truncates the orbit. The two-gap test is a
    /// revisit test: an orbit passing within the tolerance of a *repelling*
    /// cycle fires it too. The antenna tip is the exact case — c = −2 has
    /// the orbit 0, −2, 2, 2, … , a fixed point with multiplier 4, and the
    /// build once committed it as a period-1 reference. A centre near a
    /// Misiurewicz point is the practical case: the user's reported "hole"
    /// view (its orbit lands within 2e-11 of a repelling 2-cycle on steps
    /// 10–14, |λ| = 1.70, and escapes at step 137). Both must build as the
    /// untruncated escaping orbits they are.
    #[test]
    fn repelling_cycles_do_not_truncate_the_orbit() {
        // The tip is in the set (its orbit stays at 2 forever): a tame,
        // full-length reference — no truncation, no period.
        let tip = build_fx(-2.0, 0.0, 500);
        assert_eq!(tip.period, None, "the repelling fixed point at c = -2 was committed as a cycle");
        assert_eq!(tip.cycle_len, 0);
        assert!(tip.perturbed());
        assert_eq!(tip.stored_len(), tip.steps);
        let full = build_full(-2.0, 0.0, 500);
        assert_eq!(tip.zre, full.zre);

        let c_re = FxN::from_f64(-0.7084906202417728, TEST_FRAC);
        let c_im = FxN::from_f64(0.30853658693241465, TEST_FRAC);
        let mut m = ReferenceOrbitN::new();
        m.build_into(&c_re, &c_im, 834, TEST_FRAC);
        assert_eq!(m.period, None, "a repelling 2-cycle near a Misiurewicz point truncated the orbit");
        assert!(m.wild_from < 834, "this orbit escapes inside the budget");
        assert_eq!(m.stored_len(), m.wild_from as usize + 1);

        // Attracting cycles still truncate: the fixed point of the main
        // cardioid (|λ| < 1) and the period-2 bulb.
        assert_eq!(build_fx(-0.6, 0.0, 500).period, Some(1));
        assert_eq!(build_fx(-0.95, 0.0, 500).period, Some(2));
    }

    #[test]
    fn escaping_center_has_no_period() {
        let r = build_fx(0.5, 0.0, 500);
        assert_eq!(r.period, None);
    }

    // --- Step-2 additions: truncation, wrapped accessors, buffer reuse. ---

    /// Squared-distance slack for "the wrapped accessor still matches the
    /// full orbit": the detection tolerance is PERIOD_TOL2 (distance 1e-10);
    /// allow a hundred times that for the tail drift after the cut.
    const WRAP_SLACK2: f64 = 1e-18;

    /// The truncated orbit's wrapped accessors must match a full untruncated
    /// build of the same centre: exactly on the prefix, within slack on the
    /// wrapped tail. Also cross-checks the during-build detection against
    /// v1's post-hoc `find_period`.
    fn check_truncation(re: f64, im: f64, max_iter: u32, want_period: u32) {
        let c_re = FxN::from_f64(re, TEST_FRAC);
        let c_im = FxN::from_f64(im, TEST_FRAC);
        let mut trunc = ReferenceOrbitN::new();
        trunc.build_into(&c_re, &c_im, max_iter, TEST_FRAC);
        let mut full = ReferenceOrbitN::new();
        full.build_full_into(&c_re, &c_im, max_iter, TEST_FRAC);

        // Detection agrees with the post-hoc authority, and the build really
        // did truncate.
        let end = (full.wild_from as usize).min(full.steps);
        assert_eq!(find_period(&full.zre, &full.zim, end), Some(want_period));
        assert_eq!(trunc.period, Some(want_period));
        assert_eq!(trunc.cycle_len, want_period as usize);
        assert!(trunc.stored_len() < full.steps, "expected truncation");
        assert!(trunc.perturbed());

        for i in 0..trunc.steps {
            let dr = trunc.z_re(i) - full.z_re(i);
            let di = trunc.z_im(i) - full.z_im(i);
            let slack = if i < trunc.cycle_start { 0.0 } else { WRAP_SLACK2 };
            assert!(
                dr * dr + di * di <= slack + f64::MIN_POSITIVE,
                "index {i}: wrapped ({}, {}) vs full ({}, {})",
                trunc.z_re(i),
                trunc.z_im(i),
                full.z_re(i),
                full.z_im(i),
            );
            // Prefix points are bitwise identical (same iterations, same storage).
            if i < trunc.cycle_start {
                assert_eq!(trunc.z_re(i), full.z_re(i));
                assert_eq!(trunc.z_im(i), full.z_im(i));
            }
        }
        // The accessors keep working past the stored prefix.
        for i in trunc.stored_len()..trunc.steps {
            let dr = trunc.z_re(i) - full.z_re(i);
            let di = trunc.z_im(i) - full.z_im(i);
            assert!(dr * dr + di * di <= WRAP_SLACK2, "past-prefix index {i}");
        }
    }

    #[test]
    fn period_two_center_truncates_and_wraps() {
        // Deep-interior-ish budget: the orbit must settle well inside it.
        check_truncation(-0.95, 0.0, 1050, 2);
    }

    #[test]
    fn cardioid_center_truncates_to_fixed_point() {
        check_truncation(-0.6, 0.0, 1050, 1);
        // Period 1: the whole tail is one point.
        let r = build_fx(-0.6, 0.0, 500);
        let anchor = r.z_re(r.cycle_start);
        for i in r.cycle_start..r.steps {
            assert_eq!(r.z_re(i), anchor);
            assert_eq!(r.z_im(i), r.zim[r.cycle_start]);
        }
    }

    #[test]
    fn escaping_center_still_stops_at_wild_from() {
        let r = build_fx(0.5, 0.0, 500);
        assert!(!r.perturbed());
        assert!(r.wild_from < 20);
        assert_eq!(r.period, None);
        assert_eq!(r.cycle_len, 0);
        // Stored prefix ends exactly at the wild point (as in v1).
        assert_eq!(r.stored_len(), r.wild_from as usize + 1);
        let full = build_full(0.5, 0.0, 500);
        assert_eq!(r.zre, full.zre);
        assert_eq!(r.zim, full.zim);
    }

    #[test]
    fn build_into_reuses_capacity_and_overwrites_the_prefix() {
        let c1 = FxN::from_f64(-0.95, TEST_FRAC);
        let c1i = FxN::from_f64(0.0, TEST_FRAC);
        let c2 = FxN::from_f64(0.5, TEST_FRAC);
        let c2i = FxN::from_f64(0.0, TEST_FRAC);

        let mut r = ReferenceOrbitN::new();
        r.build_into(&c1, &c1i, 400, TEST_FRAC); // truncated, period 2
        assert!(r.period.is_some());
        let cap = r.zre.capacity();
        assert!(cap >= 401);

        // Smaller budget on the same orbit: no reallocation, correct results.
        r.build_into(&c2, &c2i, 100, TEST_FRAC); // escapes early
        assert_eq!(r.zre.capacity(), cap, "shrinking the budget reallocated");
        assert_eq!(r.steps, 101);
        assert!(!r.perturbed());
        assert!(r.wild_from < 20);
        assert_eq!(r.period, None);
        assert_eq!(r.cycle_len, 0);
        assert_eq!((r.z_re(0), r.z_im(0)), (0.0, 0.0));
        assert!((r.z_re(1) - 0.5).abs() < 1e-15);
        // Stale tail from the first frame is unreachable: every accessor read
        // stays inside the new logical length, and the fresh prefix above is
        // the escaping orbit's.
        assert_eq!(r.stored_len(), r.wild_from as usize + 1);

        // Bigger budget again: grows, still no stale reads.
        r.build_into(&c1, &c1i, 600, TEST_FRAC);
        assert_eq!(r.period, Some(2));
        assert!(r.stored_len() < r.steps);
    }

    fn reference_seed(r: &ReferenceOrbitN, i: usize) -> (f64, f64) {
        let mut br = 0.0f64;
        let mut bi = 0.0f64;
        for n in 0..i {
            let rr2 = 2.0 * r.zre[n];
            let ri2 = 2.0 * r.zim[n];
            let nr = rr2 * br - ri2 * bi + 1.0;
            let ni = rr2 * bi + ri2 * br;
            br = nr;
            bi = ni;
        }
        (br, bi)
    }

    #[test]
    fn seed_table_is_lazy_capped_and_bit_identical() {
        let mut r = build_fx(-2.0, 0.0, 600);
        assert_eq!(r.stored_len(), 601);
        assert_eq!(r.seed_len(), 0, "build must not precompute the seed table");

        r.ensure_seed(700);
        assert_eq!(r.seed_len(), SEED_TABLE_CAP + 1, "cache must cap at 513 entries");
        for i in 0..=SEED_TABLE_CAP {
            let got = r.seed(i);
            let want = reference_seed(&r, i);
            assert_eq!(got.0.to_bits(), want.0.to_bits(), "seed_re[{i}] bits");
            assert_eq!(got.1.to_bits(), want.1.to_bits(), "seed_im[{i}] bits");
        }
        // Past the cap, seed(i) still returns exact on-demand values without
        // growing the cache.
        let (r600, i600) = r.seed(600);
        let want = reference_seed(&r, 600);
        assert_eq!(r600.to_bits(), want.0.to_bits());
        assert_eq!(i600.to_bits(), want.1.to_bits());
        assert_eq!(r.seed_len(), SEED_TABLE_CAP + 1);

        // Rebuild clears the cache; an escaping orbit only fills its stored
        // prefix.
        r.build_into(&FxN::from_f64(0.5, TEST_FRAC), &FxN::from_f64(0.0, TEST_FRAC), 100, TEST_FRAC);
        assert_eq!(r.seed_len(), 0, "rebuild must invalidate the seed cache");
        r.ensure_seed(usize::MAX);
        assert_eq!(r.seed_len(), r.stored_len().min(SEED_TABLE_CAP + 1));
        assert!(r.seed_len() <= SEED_TABLE_CAP + 1);
        for i in 0..r.seed_len() {
            let got = r.seed(i);
            let want = reference_seed(&r, i);
            assert_eq!(got.0.to_bits(), want.0.to_bits());
            assert_eq!(got.1.to_bits(), want.1.to_bits());
        }

        // Empty/short orbits are safe; a fresh orbit's ensure is a no-op.
        let mut empty = ReferenceOrbitN::new();
        empty.ensure_seed(512);
        assert_eq!(empty.seed_len(), 0);
        let mut one = ReferenceOrbitN::new();
        one.ensure_seed(0);
        assert_eq!(one.seed_len(), 0);
        one.build_into(
            &FxN::from_f64(-0.6, TEST_FRAC),
            &FxN::from_f64(0.0, TEST_FRAC),
            0,
            TEST_FRAC,
        );
        one.ensure_seed(10);
        assert_eq!(one.seed_len(), 1);
        assert_eq!(one.seed(0), (0.0, 0.0));
    }

    #[test]
    fn bla_level0_multipliers_are_exact_doubled_orbit() {
        let c_re = FxN::from_f64(-0.75, TEST_FRAC);
        let c_im = FxN::from_f64(0.1, TEST_FRAC);
        let mut r = ReferenceOrbitN::new();
        r.build_into(&c_re, &c_im, 400, TEST_FRAC);
        let pe = 300u32;
        let mut t = BlaTable::default();
        t.build(&r, pe, 2f64.powi(-24), 1e-9);
        assert!(!t.levels().is_empty());
        for (i, b) in t.levels()[0].iter().enumerate() {
            assert_eq!(b.ar.to_bits(), (2.0 * r.z_re(i)).to_bits(), "ar[{i}] bits");
            assert_eq!(b.ai.to_bits(), (2.0 * r.z_im(i)).to_bits(), "ai[{i}] bits");
        }
    }

    /// Measurement for the step-2 run log, re-cut at the step-9 v1 removal:
    /// deep interior frame (`View::new(-0.95, 0.0, 1e-15)`), the full
    /// untruncated build vs the truncated build the renderer actually uses,
    /// both on warm buffers. Run with
    /// `cargo test --release -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn deep_interior_build_measurement() {
        let view = View::new(-0.95, 0.0, 1e-15);
        let max_iter = view.max_iter();
        let frac = frac_for_scale(1e-15);
        let reps = 20;

        // Full build, warm: every point of the budget, no truncation.
        let mut full = ReferenceOrbitN::new();
        full.build_into(&view.center_re, &view.center_im, max_iter, frac);
        // Truncated build, warm: the worker's steady state.
        let mut trunc = ReferenceOrbitN::new();
        trunc.build_into(&view.center_re, &view.center_im, max_iter, frac);

        let mut sink = 0.0f64;
        let t0 = Instant::now();
        for _ in 0..reps {
            full.build_full_into(&view.center_re, &view.center_im, max_iter, frac);
            sink += full.z_re(max_iter as usize);
        }
        let full_ms = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;

        let t0 = Instant::now();
        for _ in 0..reps {
            trunc.build_into(&view.center_re, &view.center_im, max_iter, frac);
            sink += trunc.z_re(max_iter as usize);
        }
        let trunc_ms = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;

        println!(
            "deep interior frame: max_iter {max_iter}, frac {frac}, period {:?}, stored {} of {} points — full build {:.3} ms/frame vs truncated {:.3} ms/frame (sink {sink})",
            trunc.period,
            trunc.stored_len(),
            trunc.steps,
            full_ms,
            trunc_ms,
        );
        // Sanity, not a perf assertion: the truncated build is shorter.
        assert!(trunc.stored_len() < trunc.steps);
    }

    // --- BLA table ----------------------------------------------------------

    /// The table's level geometry against `plain_end`: level `k` holds
    /// exactly `plain_end >> k` blocks (complete pairs only, so every block
    /// lies wholly inside the plain range), and the levels stop at the
    /// length that no longer pairs. The build-vs-plain_end consistency the
    /// loops' admission arithmetic assumes: `(i >> k) < levels[k].len()`
    /// plus alignment is the whole bounds story.
    #[test]
    fn bla_table_levels_stop_at_plain_end() {
        let mut r = ReferenceOrbitN::new();
        r.build_into(&FxN::from_f64(-0.6, TEST_FRAC), &FxN::from_f64(0.0, TEST_FRAC), 300, TEST_FRAC);
        // The cardioid center truncates to a fixed point; the table is
        // built over a fixed plain range either way.
        for &pe in &[300u32, 156, 129, 65, 2, 1] {
            let mut t = BlaTable::default();
            t.build(&r, pe, 2f64.powi(-24), 1e-9);
            let want_levels = if pe == 0 { 0usize } else { (u32::BITS - pe.leading_zeros()) as usize };
            // floor(log2(pe)) + 1 levels: the pairing stops when a level
            // holds a single block (pe == 1 → level 0 only).
            assert_eq!(t.levels().len(), want_levels, "plain_end {pe}");
            for k in 0..t.levels().len() {
                assert_eq!(t.levels()[k].len(), (pe as usize) >> k, "level {k}, plain_end {pe}");
                if k > 0 {
                    assert!(t.levels()[k].len() * (1 << k) <= pe as usize);
                }
            }
        }
    }

    /// Every table block's (A, B) is the composition of its level-0 blocks:
    /// walking the `2^k` single steps in order and composing the pairs
    /// (A = A_y·A_x, B = A_y·B_x + B_y) must land on the table entry.
    /// This is the merge rule's whole content — the radius rule is checked
    /// separately by `bla_table_radii_are_bounded`'s construction, and the
    /// loops trust (A, B) alone.
    #[test]
    fn bla_table_blocks_compose_their_level0_blocks() {
        let c_re = FxN::from_f64(-0.75, TEST_FRAC);
        let c_im = FxN::from_f64(0.1, TEST_FRAC);
        let mut r = ReferenceOrbitN::new();
        r.build_into(&c_re, &c_im, 400, TEST_FRAC);
        let pe = 300u32;
        let dmax = 7.3e-10f64;
        let mut t = BlaTable::default();
        t.build(&r, pe, 2f64.powi(-24), dmax);
        for k in 0..t.levels().len() {
            let len = 1usize << k;
            for idx in (0..t.levels()[k].len()).step_by(7) {
                // The true composition of steps idx·len .. (idx+1)·len.
                let mut ar = 1.0f64;
                let mut ai = 0.0f64;
                let mut br = 0.0f64;
                let mut bi = 0.0f64;
                for s in (idx * len)..(idx + 1) * len {
                    let xr = 2.0 * r.z_re(s);
                    let xi = 2.0 * r.z_im(s);
                    let (nr, ni) = (xr * ar - xi * ai, xr * ai + xi * ar);
                    let (pr, pi) = (xr * br - xi * bi + 1.0, xr * bi + xi * br);
                    ar = nr;
                    ai = ni;
                    br = pr;
                    bi = pi;
                }
                let b = t.levels()[k][idx];
                let scale = (ar * ar + ai * ai).max(1.0);
                let err = ((b.ar - ar) * (b.ar - ar) + (b.ai - ai) * (b.ai - ai)) / scale
                    + ((b.br - br) * (b.br - br) + (b.bi - bi) * (b.bi - bi)) / scale;
                assert!(err < 1e-18, "level {k} block {idx}: rel. err {err:e}");
            }
        }
    }

    /// The merge rule's clamp: radii never grow up the levels beyond their
    /// children's construction (r ≤ r_x by the min, and clamped at 0 — no
    /// negative radii), and a table built with an honest δmax admits jumps
    /// while the strangling δmax (the 1e-12 class's 7.3·10⁻¹⁰ against a
    /// small-|R| center) leaves the tree at zero and says so.
    #[test]
    fn bla_table_admits_jumps_or_strangles() {
        let c_re = FxN::from_f64(-0.75, TEST_FRAC);
        let c_im = FxN::from_f64(0.1, TEST_FRAC);
        let mut r = ReferenceOrbitN::new();
        r.build_into(&c_re, &c_im, 400, TEST_FRAC);
        let mut t = BlaTable::default();
        t.build(&r, 300, 2f64.powi(-24), 1e-9);
        for k in 1..t.levels().len() {
            for (m, b) in t.levels()[k].iter().enumerate() {
                let x = t.levels()[k - 1][2 * m];
                assert!(b.r <= x.r + 1e-300 && b.r >= 0.0, "level {k} block {m}: r = {}", b.r);
            }
        }
        assert!(t.admits_jumps(), "the honest-δmax table admits nothing");
        // The strangling: δmax so large that every merge's (r_y − |B_x|·δmax)
        // goes negative — level ≥ 1 is all zeros.
        let mut s = BlaTable::default();
        s.build(&r, 300, 2f64.powi(-24), 1e9);
        assert!(!s.admits_jumps(), "the strangled table still admits jumps");
    }

    /// The table's build cost — the probe built tables but never timed them,
    /// and a 720p frame at 1.6–4 ms cannot absorb a multi-ms table. The
    /// seven profile frames' plain ranges at the probe's own δmaxes. Run
    /// with `cargo test --release -- --ignored bla_table --nocapture`.
    #[test]
    #[ignore]
    fn bla_table_build_measurement() {
        let (w, h) = (1280u32, 720u32);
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
        let reps = 200;
        for (label, v) in &frames {
            let max_iter = v.max_iter();
            let mut r = ReferenceOrbitN::new();
            r.build_into(&v.center_re, &v.center_im, max_iter, frac_for_scale(v.scale));
            let plain_end =
                if r.wild_from <= max_iter { r.wild_from.saturating_sub(1) } else { max_iter };
            let dmax = v.scale * ((w as f64 / 2.0).powi(2) + (h as f64 / 2.0).powi(2)).sqrt();
            let mut t = BlaTable::default();
            t.build(&r, plain_end, 2f64.powi(-24), dmax); // warm
            let mut sink = 0.0f64;
            let t0 = Instant::now();
            for _ in 0..reps {
                t.build(&r, plain_end, 2f64.powi(-24), dmax);
                sink += t.levels().last().map_or(0.0, |l| l[0].r);
            }
            let ms = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;
            println!(
                "BLA build {label:<22} max_iter {max_iter:>5}  plain_end {plain_end:>5}  δmax {dmax:.2e}  \
                 levels {}  admits {:<5}  build {ms:.4} ms  blocks {}",
                t.levels().len(),
                t.admits_jumps(),
                t.levels().iter().map(|l| l.len()).sum::<usize>(),
            );
            assert!(sink.is_finite());
        }
    }

    /// The orbit build's squaring fast path must reproduce the schoolbook
    /// `mul_into(&z, &z)` recurrence bit for bit at every stored step.
    #[test]
    fn build_squaring_matches_schoolbook_reference() {
        let cases: [(f64, f64, u32, u32); 6] = [
            (-0.6, 0.0, 160, 60),
            (-0.75, 0.1, 200, 40),
            (-1.0, 0.0, 160, 30),
            (0.5, 0.0, 118, 24),
            (0.25, 0.5, 1184, 20),
            (-1.749_438_805_518_34, 6e-16, 1000, 30),
        ];
        for &(re, im, frac, max_iter) in &cases {
            let cre0 = FxN::from_f64(re, frac);
            let cim0 = FxN::from_f64(im, frac);
            let mut r = ReferenceOrbitN::new();
            r.build_full_into(&cre0, &cim0, max_iter, frac);

            let mut cre = cre0;
            cre.rescale_up(frac);
            let mut cim = cim0;
            cim.rescale_up(frac);
            let mut zx = FxN::zero(frac);
            let mut zy = FxN::zero(frac);
            let mut scratch = [0u64; MUL_LIMBS];
            let mut wild_at = None;
            for n in 0..=max_iter as usize {
                assert_eq!(
                    r.zre[n].to_bits(),
                    zx.to_f64().to_bits(),
                    "({re}, {im}) frac {frac} step {n}: zre"
                );
                assert_eq!(
                    r.zim[n].to_bits(),
                    zy.to_f64().to_bits(),
                    "({re}, {im}) frac {frac} step {n}: zim"
                );
                if n == max_iter as usize {
                    break;
                }
                // Schoolbook squares: the old `mul_into(&z, &z)` path.
                let x2 = zx.mul_into(&zx, &mut scratch);
                let y2 = zy.mul_into(&zy, &mut scratch);
                if x2.to_f64() + y2.to_f64() > MAX_R2 {
                    wild_at = Some(n as u32);
                    break;
                }
                let zxy = zx.mul_into(&zy, &mut scratch);
                let next_x = x2.sub(&y2).add(&cre);
                zy = zxy.add(&zxy).add(&cim);
                zx = next_x;
            }
            assert_eq!(
                r.wild_from,
                wild_at.unwrap_or(max_iter + 1),
                "({re}, {im}) frac {frac}: wild_from"
            );
        }
    }
}
