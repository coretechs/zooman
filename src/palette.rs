//! The cosine-gradient colour palettes: the depth-dependent per-frame LUT
//! the render paths colour escaped pixels with.
//!
//! A cosine-gradient palette (à la Inigo Quilez): each RGB channel is
//! `a + b · cos(2π · (c·u + d))` for band phase `u`. The ramp sweeps
//! smoothly through many hues with bright and dark bands instead of a plain
//! hue slide. Three palettes the gradient cycles through as you zoom deeper,
//! blended by [`Palette::build`]; the whole ramp is baked once per frame and
//! pixels look it up instead of every escaped pixel recomputing the maths.
//!
//! [`randomize`] swaps in a random gradient: fresh per-channel phase offsets
//! `d` — the one free axis the shared-`a`/`b`/`c` bake leaves open —
//! published as a process-global override the bake, the interior tint, the
//! LUT cache key, and the app's drag-blit gate all consult. [`set_cycle_phase`]
//! is the app's other global: the A-key color cycle's ramp phase, which
//! [`Palette::build`] folds into every frame's lookup offset.

/// A cosine-gradient palette (à la Inigo Quilez): each RGB channel is
/// `a + b · cos(2π · (c·u + d))` for band phase `u`. The ramp sweeps
/// smoothly through many hues with bright and dark bands instead of a plain
/// hue slide. Every entry keeps `c` integral so the palette is exactly
/// periodic in `u` — the LUT wrap is seamless — and blending two entries
/// component-wise (as `palette_blend` does) preserves that periodicity.
#[derive(Clone, Copy)]
struct CosinePalette {
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
    d: [f64; 3],
}

/// Three palettes the gradient cycles through as you zoom deeper. All are
/// full-spectrum sweeps, but the phase offsets give each a distinct
/// character: the first dips to near-black bands, the second runs warm,
/// the third stays brighter and cooler.
const PALETTES: [CosinePalette; 3] = [
    CosinePalette {
        a: [0.5, 0.5, 0.5],
        b: [0.5, 0.5, 0.5],
        c: [1.0, 1.0, 1.0],
        d: [0.30, 0.20, 0.20],
    },
    CosinePalette {
        a: [0.5, 0.5, 0.5],
        b: [0.5, 0.5, 0.5],
        c: [1.0, 1.0, 1.0],
        d: [0.00, 0.10, 0.20],
    },
    CosinePalette {
        a: [0.5, 0.5, 0.5],
        b: [0.5, 0.5, 0.5],
        c: [1.0, 1.0, 1.0],
        d: [0.55, 0.65, 0.80],
    },
];

impl CosinePalette {
    /// RGB in [0, 1]³ for band phase `u` (any real — the cosines wrap).
    fn eval(&self, u: f64) -> [f64; 3] {
        let t = std::f64::consts::TAU;
        let mut out = [0.0; 3];
        for i in 0..3 {
            out[i] = (self.a[i] + self.b[i] * ((self.c[i] * u + self.d[i]) * t).cos()).clamp(0.0, 1.0);
        }
        out
    }

    /// Component-wise lerp toward `other` by `f` ∈ [0, 1].
    fn lerp(&self, other: &Self, f: f64) -> Self {
        let l3 = |x: [f64; 3], y: [f64; 3]| [
            x[0] + (y[0] - x[0]) * f,
            x[1] + (y[1] - x[1]) * f,
            x[2] + (y[2] - x[2]) * f,
        ];
        CosinePalette {
            a: l3(self.a, other.a),
            b: l3(self.b, other.b),
            c: l3(self.c, other.c),
            d: l3(self.d, other.d),
        }
    }
}

/// Entries in the per-frame band-phase lookup table. Quantizing the band
/// phase this finely shifts colors by well under a hundredth of an 8-bit
/// level — invisible, and comfortably inside the perturbed-vs-direct test
/// tolerance. `pub(crate)`: the app's cycle step advances the phase in
/// these units, one full trip per ramp.
pub(crate) const PALETTE_LUT: usize = 4096;

/// Band-phase step per unit of smooth escape count, scaled into the LUT.
/// Halved from the original 0.028 to stretch the gradient out: one full
/// ramp trip now spans ~71 escape iterations instead of ~36, so the bands
/// change more gradually per ring away from the set. `pub(crate)`: the
/// adaptive stretch's blend endpoint ([`blend`](crate::shade)'s engage/release
/// band lerps from here to the stretched density).
pub(crate) const PALETTE_STEP: f64 = 0.014 * PALETTE_LUT as f64;

/// The process-global random palette override (installed by [`randomize`]):
/// fresh per-channel phase offsets `d` replacing the depth blend, tagged
/// with the generation that installed them. One mutex rather than an atomic
/// so the pair is read as a unit — a frame's LUT bake and interior tint can
/// never straddle two different overrides.
static PALETTE_OVERRIDE: std::sync::Mutex<Option<(u64, [f64; 3])>> = std::sync::Mutex::new(None);

/// The override as a unit: the current generation and, if one is installed,
/// its phase offsets. Generation 0 with `None` is the default depth blend.
fn override_state() -> (u64, Option<[f64; 3]>) {
    let lock = PALETTE_OVERRIDE.lock().unwrap_or_else(|e| e.into_inner());
    match lock.as_ref() {
        Some((g, d)) => (*g, Some(*d)),
        None => (0, None),
    }
}

/// One frame's captured palette globals: the override generation and phase
/// offsets, plus the color-cycle phase. [`Palette::build`] captures this
/// once and derives the LUT, phase offset, interior tint, and metadata stamp
/// from the same values, so a concurrent swap or phase tick can never tear a
/// frame between two generations/phases.
#[derive(Clone, Copy)]
struct PaletteSnapshot {
    gen: u64,
    override_d: Option<[f64; 3]>,
    cycle_phase: f64,
}

impl PaletteSnapshot {
    /// Read the override and cycle phase once each. Lock order is
    /// `PALETTE_OVERRIDE` then the `CYCLE_PHASE` atomic (never the reverse;
    /// the atomic takes no lock). The override lock is held only for these
    /// two reads.
    fn capture() -> Self {
        let lock = PALETTE_OVERRIDE.lock().unwrap_or_else(|e| e.into_inner());
        let (gen, override_d) = match lock.as_ref() {
            Some((g, d)) => (*g, Some(*d)),
            None => (0, None),
        };
        let cycle_phase =
            f64::from_bits(CYCLE_PHASE.load(std::sync::atomic::Ordering::Relaxed));
        Self { gen, override_d, cycle_phase }
    }
}

/// The current palette generation: 0 for the default depth blend, bumped by
/// each [`randomize`]. Two consumers care: the LUT cache keys on it (a swap
/// at the same depth must not return the previous ramp from cache), and the
/// app tags presented frames with it (a frame whose generation lags the
/// current one carries the old colors — the drag blit must not copy them).
pub fn palette_gen() -> u64 {
    override_state().0
}

/// One xorshift64\* step drawn as a phase in [0, 1).
fn next_phase(state: &mut u64) -> f64 {
    let mut x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    x.wrapping_mul(0x2545_F491_4F6C_DD1D) as f64 / (1u64 << 53) as f64
}

/// Swap in a random gradient: fresh per-channel phase offsets `d`, installed
/// as the override the bake and interior tint use in place of the depth
/// blend. Returns the new generation (see [`palette_gen`] for why it exists).
pub fn randomize() -> u64 {
    // One critical section for the whole swap: read the generation, draw the
    // phases, and install the new override while holding the lock, so two
    // concurrent swaps cannot interleave and misorder their generations.
    let mut lock = PALETTE_OVERRIDE.lock().unwrap_or_else(|e| e.into_inner());
    let gen = lock.as_ref().map_or(1, |(g, _)| g + 1);
    // The seed: wall-clock nanos, the process id, and the generation this
    // draw installs (mixed through a odd golden-ratio constant, so even two
    // swaps within one clock tick differ). No rand dependency for three
    // hue offsets — quality is irrelevant, independence is the ask.
    let mut state = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0x5DEE_6B75_2308_C125, |d| d.as_nanos() as u64)
        ^ ((std::process::id() as u64) << 32)
        ^ gen.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let d = [next_phase(&mut state), next_phase(&mut state), next_phase(&mut state)];
    *lock = Some((gen, d));
    gen
}

/// Clear the override, back to the default depth blend. (Tests only — the
/// app randomizes but never un-randomizes; a test that installs one must
/// clear it before returning, or leak the override into its neighbours.)
#[cfg(test)]
pub fn reset_palette() {
    *PALETTE_OVERRIDE.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

/// The app-driven color-cycle phase, in LUT slots: advanced every animation
/// step while the A-key cycle runs, and baked into each frame's
/// [`Palette::phase_lut`] at build time — the ramp is exactly periodic in
/// `u`, so the colors flow with no seam, and the phase simply *stays* where
/// the toggle froze it. Zero when nothing has cycled. The atomic (f64
/// in `to_bits`) is read by whichever thread builds the frame's palette.
///
/// A frame's colors depend on the phase; each [`Palette`] snapshots it once
/// and exposes its bits so `RenderMeta` stamps the phase the pixels actually
/// carry, letting the app reject stale-phase blits.
static CYCLE_PHASE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0f64.to_bits());

/// Set the color-cycle phase (LUT slots).
pub fn set_cycle_phase(phase: f64) {
    CYCLE_PHASE.store(phase.to_bits(), std::sync::atomic::Ordering::Relaxed);
}

/// The current color-cycle phase (LUT slots).
pub fn cycle_phase() -> f64 {
    f64::from_bits(CYCLE_PHASE.load(std::sync::atomic::Ordering::Relaxed))
}

/// Per-frame color tables. The gradient depends on the zoom `depth` only
/// through a palette blend and a phase offset, so the whole ramp is baked
/// once per frame and pixels look it up instead of every escaped pixel
/// recomputing HSV→RGB.
pub struct Palette {
    /// RGB for band phase `u = k / PALETTE_LUT`.
    lut: [u32; PALETTE_LUT],
    /// `depth * 0.13 * PALETTE_LUT` — the per-depth phase drift, pre-scaled
    /// into the LUT so `color` needs no fract or multiply.
    phase_lut: f64,
    /// Near-black interior tint for this depth.
    pub(crate) interior: u32,
    /// Escape-count origin and slots-per-count for [`Palette::color`]: the
    /// band phase is `(sn - lo) * inv + phase_lut`. The default `lo = 0,
    /// inv = PALETTE_STEP` reproduces the absolute mapping exactly; a narrow
    /// (deep-collapse) frame raises `lo`/`inv` via [`Palette::set_norm`] to
    /// stretch its escaped range across the ramp instead of a few slots.
    lo: f64,
    inv: f64,
    /// Palette override generation this frame's LUT and interior tint were
    /// built from (the snapshot [`Palette::build`] captured), stamped into
    /// [`crate::shade::RenderMeta::palette_gen`].
    gen: u64,
    /// Color-cycle phase bits this frame was built at (the same snapshot),
    /// stamped into [`crate::shade::RenderMeta::cycle_phase_bits`].
    cycle_phase_bits: u64,
}

impl Palette {
    /// Build this depth's table by blending the two neighbouring palettes.
    /// Every palette shares `a`, `b`, `c` and differs only in its phase
    /// offsets `d`, so each channel's ramp is `a + b·cos(2π·u + φ)` — and
    /// the angle-addition identity expands that into the two shared `cos` /
    /// `sin` tables with per-channel coefficients. The per-depth blend is
    /// therefore a few multiplies per entry instead of three trig calls,
    /// exact to within an f64 ulp — which matters because this runs on every
    /// rendered frame.
    ///
    /// The process-global override (generation and phase offsets) and
    /// color-cycle phase are captured in one [`PaletteSnapshot`]; the LUT,
    /// phase offset, interior tint, and metadata accessors all derive from
    /// that same snapshot so a concurrent swap/phase change cannot tear the
    /// frame.
    pub fn build(depth: f64) -> Self {
        let snap = PaletteSnapshot::capture();
        Self {
            lut: lut_for(depth, snap.gen, snap.override_d),
            phase_lut: depth * 0.13 * PALETTE_LUT as f64 + snap.cycle_phase,
            interior: interior_color_with(depth, snap.override_d, snap.cycle_phase),
            lo: 0.0,
            inv: PALETTE_STEP,
            gen: snap.gen,
            cycle_phase_bits: snap.cycle_phase.to_bits(),
        }
    }

    /// The palette generation this palette was built from (the snapshot's
    /// generation). Used by the renderer to stamp frame metadata without
    /// re-reading the process global.
    #[inline]
    pub(crate) fn palette_gen(&self) -> u64 {
        self.gen
    }

    /// The color-cycle phase bits this palette was built at (the snapshot's
    /// phase). Stamped into frame metadata so stale-phase blits are rejected.
    #[inline]
    pub(crate) fn cycle_phase_bits(&self) -> u64 {
        self.cycle_phase_bits
    }

    /// Stretch the escape-count mapping: band phase `(sn - lo) * inv`. Used by
    /// the deep-collapse fix — a frame whose escaped smooth counts cluster in
    /// a narrow window raises `inv` so the window fills the ramp. Callers keep
    /// the default (`lo = 0`, `inv = PALETTE_STEP`) for wide-range frames.
    pub fn set_norm(&mut self, lo: f64, inv: f64) {
        self.lo = lo;
        self.inv = inv;
    }

    /// The palette's band-phase slots per unit of smooth escape count
    /// (`PALETTE_STEP` for the absolute mapping; larger under the adaptive
    /// stretch). The verification net uses this to bound color error from
    /// a bounded escape-count error.
    #[inline]
    pub(crate) fn inv(&self) -> f64 {
        self.inv
    }

    /// Color for a smooth escape count `sn`.
    ///
    /// The band position wraps the ramp exactly (the palette is periodic in
    /// `u`), so under an adaptive stretch the counts outside the stretched
    /// window — the trimmed tails, and anything beyond it on a narrower frame
    /// — continue around the far end of the ramp instead of collecting on
    /// one slot (the old saturating cast drew a flat-coloured region below
    /// the window).
    #[inline]
    pub fn color(&self, sn: f64) -> u32 {
        self.wrap_slot((sn - self.lo) * self.inv + self.phase_lut)
    }

    /// Color for a distance estimate `d` (complex-plane units from `c` to
    /// the set boundary) — the distance-estimation shading mode.
    ///
    /// Log-distance drives the ramp: `u = log2(d)`, so each fixed *ratio* of
    /// distances spans the same ramp trip and the banding stays self-similar
    /// across zoom depths (a linear count, by contrast, compresses to a few
    /// slots once the escape range narrows at depth). The position is
    /// negative as often as not (d < 1), so it wraps like [`Self::color`]'s
    /// out-of-window positions do.
    #[inline]
    pub fn color_dist(&self, d: f64) -> u32 {
        let u = if d > 1e-300 { d.log2() } else { -996.0 };
        self.wrap_slot(u * DE_PALETTE_STEP + self.phase_lut)
    }

    /// The ramp slot at LUT position `x` (in slots, any real — the ramp is
    /// exactly periodic). In-range positions take the cheap path: for
    /// `0 ≤ x < 2^52` the cast is exact and the mask is the wrap; anything
    /// else — the negative positions an adaptive stretch gives counts below
    /// its window, absurdly large ones, or NaN (which reads as slot 0) —
    /// wraps through the remainder.
    #[inline]
    fn wrap_slot(&self, x: f64) -> u32 {
        if x >= 0.0 && x < (1u64 << 52) as f64 {
            self.lut[(x as usize) & (PALETTE_LUT - 1)]
        } else {
            self.lut[x.rem_euclid(PALETTE_LUT as f64) as usize & (PALETTE_LUT - 1)]
        }
    }
}

/// Distance-estimation ramp step in LUT slots per unit of `log2(d)`: the ramp
/// position is `log2(d) · DE_PALETTE_STEP` slots, so one full trip spans a
/// factor `2^(PALETTE_LUT / DE_PALETTE_STEP)` in distance — 16 octaves
/// (about five decades) at the shipped 256, i.e. one to two trips across a
/// typical frame's distance range. A smaller value stretches the bands out,
/// a larger one packs more of them near the boundary.
///
/// The lookup once took the fractional part of the *slot* position and
/// rescaled it, sweeping a trip per 1/64 octave of distance — 4096 times
/// faster than this constant describes. That extreme cycling was the
/// "aliasing" that kept the mode experimental; it is a unit slip, not the
/// estimator. The mode has no key binding yet, so the value is untuned by
/// eye: it is the documented rate, made true.
const DE_PALETTE_STEP: f64 = 256.0;

/// The frame's LUT, cached across frames at the same quantized depth: the
/// 4096-entry bake costs ~10 µs, and consecutive frames share a depth
/// (drags hold it exactly; zoom eases cross a bucket every few frames).
/// The bucket is 1/256 of a decade, which shifts the blended ramp by
/// ~0.1% of one palette crossfade — far under an 8-bit level. `phase_lut`
/// and `interior` are exact-depth quantities and stay out of the cache.
/// The cache key carries the palette generation too, so a [`randomize`]
/// swap can't return the previous ramp from cache.
const LUT_BUCKET: f64 = 256.0;

/// One cached ramp: keyed by (quantized depth, palette generation).
type LutCache = std::sync::Mutex<Option<((i64, u64), [u32; PALETTE_LUT])>>;

static LUT_CACHE: LutCache = std::sync::Mutex::new(None);

fn lut_for(depth: f64, gen: u64, override_d: Option<[f64; 3]>) -> [u32; PALETTE_LUT] {
    let key = ((depth * LUT_BUCKET).floor() as i64, gen);
    {
        let cache = LUT_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((k, lut)) = cache.as_ref() {
            if *k == key {
                return *lut;
            }
        }
    }
    // The per-channel phase coefficients (into the cos/sin of the
    // full-circle angle) and the amplitude terms, from either source:
    let t = std::f64::consts::TAU;
    let mut cf = [0.0; 3];
    let mut sf = [0.0; 3];
    let (a, b): ([f64; 3], [f64; 3]);
    if let Some(d) = override_d {
        // A random swap: the override's `d` replaces the blend outright;
        // everything else (the shared a, b, c) is the same.
        a = [0.5; 3];
        b = [0.5; 3];
        for ch in 0..3 {
            cf[ch] = (d[ch] * t).cos();
            sf[ch] = (d[ch] * t).sin();
        }
    } else {
        // The depth blend: two neighbouring palettes crossfaded, one full
        // palette per 3 orders of magnitude of zoom.
        let cyc = depth / 3.0;
        let i = cyc.floor() as usize;
        let mut f = cyc - cyc.floor();
        f = f * f * (3.0 - 2.0 * f); // smoothstep
        let pa = &PALETTES[i % PALETTES.len()];
        let pb = &PALETTES[(i + 1) % PALETTES.len()];
        debug_assert!(
            PALETTES.iter().all(|p| p.a == pa.a && p.b == pa.b && p.c == pa.c && p.c == [1.0; 3]),
            "the shared-table blend needs every palette to differ in `d` alone"
        );
        a = pa.a;
        b = pb.b;
        for ch in 0..3 {
            let d = pa.d[ch] + (pb.d[ch] - pa.d[ch]) * f;
            cf[ch] = (d * t).cos();
            sf[ch] = (d * t).sin();
        }
    }
    let (cos_tab, sin_tab) = (cos_table(), sin_table());
    let mut lut = [0u32; PALETTE_LUT];
    for (k, slot) in lut.iter_mut().enumerate() {
        let (cv, sv) = (cos_tab[k], sin_tab[k]);
        let chan = |ch: usize| a[ch] + b[ch] * (cv * cf[ch] - sv * sf[ch]);
        *slot = pack_rgb(chan(0), chan(1), chan(2));
    }
    *LUT_CACHE.lock().unwrap_or_else(|e| e.into_inner()) = Some((key, lut));
    lut
}

/// `cos(2π·k / PALETTE_LUT)` and `sin(2π·k / PALETTE_LUT)`, each baked once.
static COS_TAB: std::sync::OnceLock<[f64; PALETTE_LUT]> = std::sync::OnceLock::new();
static SIN_TAB: std::sync::OnceLock<[f64; PALETTE_LUT]> = std::sync::OnceLock::new();

fn cos_table() -> &'static [f64; PALETTE_LUT] {
    COS_TAB.get_or_init(|| {
        let t = std::f64::consts::TAU;
        std::array::from_fn(|k| ((k as f64 / PALETTE_LUT as f64) * t).cos())
    })
}

fn sin_table() -> &'static [f64; PALETTE_LUT] {
    SIN_TAB.get_or_init(|| {
        let t = std::f64::consts::TAU;
        std::array::from_fn(|k| ((k as f64 / PALETTE_LUT as f64) * t).sin())
    })
}

/// The two palettes blended at `depth`, with the smoothstep crossfade.
fn palette_blend(depth: f64) -> CosinePalette {
    // One full palette per 3 orders of magnitude of zoom.
    let cyc = depth / 3.0;
    let i = cyc.floor() as usize;
    let f = (cyc - cyc.floor()) as f32;
    let f = f * f * (3.0 - 2.0 * f); // smoothstep
    let a = &PALETTES[i % PALETTES.len()];
    let b = &PALETTES[(i + 1) % PALETTES.len()];
    a.lerp(b, f as f64)
}

/// Near-black interior tint with a faint cast of the current palette family:
/// the palette at the ramp's position-0 band — the one the cycle phase
/// shifts, so the tint flows along with the exterior colors — the depth
/// blend or a [`randomize`] override's phases, scaled down until its
/// brightest channel is ~5% white.
///
/// [`Palette::build`] calls the snapshot-taking inner form; this wrapper
/// captures one snapshot too so external/test callers cannot see a torn
/// override/phase pair.
#[allow(dead_code)] // test/reference wrapper; `Palette::build` uses the snapshot form
pub(crate) fn interior_color(depth: f64) -> u32 {
    let snap = PaletteSnapshot::capture();
    interior_color_with(depth, snap.override_d, snap.cycle_phase)
}

fn interior_color_with(
    depth: f64,
    override_d: Option<[f64; 3]>,
    cycle_phase: f64,
) -> u32 {
    let pal = match override_d {
        Some(d) => CosinePalette { a: [0.5; 3], b: [0.5; 3], c: [1.0; 3], d },
        None => palette_blend(depth),
    };
    let rgb = pal.eval(cycle_phase / PALETTE_LUT as f64);
    let m = rgb.iter().cloned().fold(0.0f64, f64::max).max(1e-6);
    let k = 0.05 / m;
    pack_rgb(rgb[0] * k, rgb[1] * k, rgb[2] * k)
}

/// Three channels in [0, 1] → 0x00RRGGBB.
fn pack_rgb(r: f64, g: f64, b: f64) -> u32 {
    let to_u8 = |x: f64| (x.clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
    (to_u8(r) << 16) | (to_u8(g) << 8) | to_u8(b)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chan_diff(a: u32, b: u32) -> u32 {
        (a >> 16 & 0xFF)
            .abs_diff(b >> 16 & 0xFF)
            .max((a >> 8 & 0xFF).abs_diff(b >> 8 & 0xFF))
            .max((a & 0xFF).abs_diff(b & 0xFF))
    }

    /// [`randomize`] swaps in a random gradient: the generation bumps, the
    /// LUT bake becomes the override's phases evaluated directly (the cache
    /// keys on the generation, so the same depth can't hand back the
    /// previous ramp), the tint follows the override, and a second swap
    /// lands on yet another ramp. The override is process-global — the flag
    /// lock serialises it against the render tests that build palettes, and
    /// the reset happens *before* the assertions so a panic mid-test doesn't
    /// leak the override into its neighbours.
    #[test]
    fn randomize_swaps_the_gradient() {
        let _lock = crate::shade::FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let depth = 0.7;
        let plain = Palette::build(depth);
        let plain_interior = interior_color(depth);
        let g0 = palette_gen();

        let gen = randomize();
        let (_, Some(d)) = override_state() else { panic!("no override") };
        let got = Palette::build(depth);
        let got_interior = interior_color(depth);
        let gen2 = randomize();
        let (_, Some(d2)) = override_state() else { panic!("no override") };
        let got2 = Palette::build(depth);
        reset_palette();
        assert_eq!(palette_gen(), 0, "reset back to the default");
        let after = Palette::build(depth);

        // The generation bumps by one per swap.
        assert_eq!(gen, g0 + 1);
        assert_eq!(gen2, gen + 1);
        // The bake is the cosine gradient evaluated at the override's own
        // phases: slot k is u = k / PALETTE_LUT.
        let pal = CosinePalette { a: [0.5; 3], b: [0.5; 3], c: [1.0; 3], d };
        for &k in &[0usize, 1, 777, 2048, 4095] {
            let rgb = pal.eval(k as f64 / PALETTE_LUT as f64);
            assert_eq!(got.lut[k], pack_rgb(rgb[0], rgb[1], rgb[2]), "slot {k}");
        }
        // A swap changes the ramp — the swap and the default, and two
        // successive swaps (the odds of two draws agreeing everywhere are
        // nil in practice; one differing slot is the gate).
        assert!(
            got.lut.iter().zip(&plain.lut).any(|(&x, &y)| chan_diff(x, y) > 1),
            "the random ramp matches the depth blend"
        );
        assert!(
            got2.lut.iter().zip(&got.lut).any(|(&x, &y)| chan_diff(x, y) > 1),
            "two swaps landed on the same ramp"
        );
        assert_ne!(d, d2);
        // The tint tracks the override: the palette at u = 0, scaled to
        // ~5% white in its brightest channel.
        let tint = CosinePalette { a: [0.5; 3], b: [0.5; 3], c: [1.0; 3], d };
        let rgb = tint.eval(0.0);
        let m = rgb.iter().cloned().fold(0.0f64, f64::max).max(1e-6);
        let k = 0.05 / m;
        assert_eq!(got_interior, pack_rgb(rgb[0] * k, rgb[1] * k, rgb[2] * k));
        // The reset restores the depth blend exactly — including from the
        // cache, whose generation-tagged key can't collide with a swap's.
        assert_eq!(after.lut, plain.lut);
        assert_eq!(interior_color(depth), plain_interior);
    }

    /// Under a stretch the band position wraps the ramp exactly: a count
    /// below the window's `lo` has a negative position and lands on the
    /// ramp slot it wraps around to — the trimmed low tail continues from
    /// the far end of the ramp — instead of every such count collecting on
    /// the first slot (the old saturating cast), which drew a flat-coloured
    /// region under the window.
    #[test]
    fn color_wraps_positions_below_the_window() {
        let mut p = Palette::build(0.7);
        p.set_norm(100.0, PALETTE_LUT as f64 / 2.0); // one ramp trip per 2 counts
        let phase = p.phase_lut;
        for sn in [50.0, 97.0, 98.0, 99.0, 99.9, 100.0, 101.0, 103.0, 150.0] {
            let pos = (sn - 100.0) * PALETTE_LUT as f64 / 2.0 + phase;
            assert_eq!(p.color(sn), p.lut[pos.rem_euclid(PALETTE_LUT as f64) as usize & (PALETTE_LUT - 1)], "sn {sn}");
        }
        // Two counts a whole trip apart share a colour; half a trip apart, they don't.
        assert_eq!(p.color(98.0), p.color(100.0));
        assert_ne!(p.color(99.0), p.color(100.0));
        // NaN never indexes out of bounds (reads as slot 0 of the ramp).
        let _ = p.color(f64::NAN);
    }

    /// The distance-estimation ramp takes one trip per
    /// `2^(PALETTE_LUT / DE_PALETTE_STEP)` in distance — the rate its
    /// constant documents (16 octaves at the shipped value): distances a
    /// whole trip apart share a colour, half a trip apart they differ, and
    /// sub-unit distances (negative logs) wrap like the rest.
    #[test]
    fn color_dist_takes_a_ramp_trip_per_documented_octaves() {
        let p = Palette::build(0.7);
        let octaves = PALETTE_LUT as f64 / DE_PALETTE_STEP;
        assert_eq!(octaves, 16.0, "DE_PALETTE_STEP changed: revisit this test");
        let d0 = 1e-9f64;
        let trip = 2f64.powf(octaves);
        assert!(chan_diff(p.color_dist(d0), p.color_dist(d0 * trip)) <= 1);
        assert!(chan_diff(p.color_dist(d0), p.color_dist(d0 * trip.sqrt())) > 16, "half a trip apart");
        // d and d·trip^k agree for whole k: the position depends on log2(d) mod 16.
        for k in [1.0f64, 3.0, 7.0, 40.0] {
            assert!(chan_diff(p.color_dist(d0), p.color_dist(d0 * trip.powf(k))) <= 1, "{k} trips apart");
        }
        // Non-finite and tiny inputs never index out of bounds.
        let _ = p.color_dist(f64::INFINITY);
        let _ = p.color_dist(f64::NAN);
        let _ = p.color_dist(0.0);
    }

    /// A cycle phase shifts every color lookup by the same number of LUT
    /// slots: `build` at phase `P` colors `sn` where the phase-less build
    /// colors `sn + P/PALETTE_STEP` (±1 slot of f64 rounding on the cast
    /// boundary), and the interior tint tracks the shifted ramp's
    /// position-0 band. The phase is process-global — the flag lock
    /// serialises it against the render tests that build palettes — and
    /// the reset happens before the assertions so a panic doesn't leak.
    #[test]
    fn cycle_phase_shifts_the_ramp() {
        const P: f64 = 137.0;
        let _lock = crate::shade::FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        set_cycle_phase(P);
        let cyc = Palette::build(0.7);
        set_cycle_phase(0.0); // reset before asserting: a panic here must
                              // not leak the phase into concurrent tests
        let plain = Palette::build(0.7);
        for &sn in &[0.0, 1.0, 7.5, 40.0, 120.0, 480.0] {
            let want = plain.color(sn + P / PALETTE_STEP);
            let got = cyc.color(sn);
            assert!(
                chan_diff(got, want) <= 1,
                "sn {sn}: {got:08x} vs {want:08x}"
            );
        }
        assert_eq!(cycle_phase(), 0.0);
    }
}