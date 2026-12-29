//! Zero-allocation fixed-point arithmetic — step 1 of REWRITE.md, the `FxN`
//! rewrite of v1's `Fx` (v1 retired at step 9; the semantics carried over).
//!
//! Semantics are identical to v1's: a value is `±mag · 2^-frac` with `mag`
//! a little-endian magnitude, `frac` only ever grows, mixed-`frac` operands
//! align upward, and `mul` forms the full `2·frac`-bit product and rounds
//! half-up back to `frac`. The difference is the representation: the
//! magnitude lives in a stack array `[u64; MAG_LIMBS]` with an explicit
//! `len`, so the type is `Copy` and no operation allocates.
//!
//! Sizing: the deepest frame needs `frac_for_scale(MIN_SCALE) = 1184` bits
//! (MIN_SCALE = 5e-324 = 2^-1074; the plan rounds this to 1185) → 19 limbs
//! of value, and products form a `2·frac`-bit intermediate → the
//! `[u64; MUL_LIMBS]` (= 48) multiplication scratch.
//! `MAG_LIMBS` = 22 leaves headroom; every construction path carries a
//! `debug_assert!` that the result fits, so overflow is loud in tests.

use std::cmp::Ordering;

/// Guard bits added on top of the `log2(1/scale)` requirement. Covers the
/// 53-bit mantissa of every f64 input, per-step rounding accumulation over
/// the iteration budget, and the perturbation path's f64 reference storage.
/// Generous on purpose: limbs are cheap at these sizes.
pub const GUARD_BITS: u32 = 110;

/// Fractional bits needed to resolve structure at `scale` (complex-plane
/// units per pixel). Accepts any positive finite f64, subnormals included.
pub fn frac_for_scale(scale: f64) -> u32 {
    debug_assert!(scale.is_finite() && scale > 0.0);
    // log2(1/scale) = -log2(scale); round up so 2^-frac <= scale.
    let need = (-scale.log2()).ceil();
    let need = if need.is_finite() && need > 0.0 { need as u32 } else { 0 };
    need.saturating_add(GUARD_BITS)
}

/// Decompose a finite f64 into `v = ±m · 2^e` with `m < 2^53` an integer.
fn decompose_f64(v: f64) -> (u64, i32, bool) {
    let bits = v.to_bits();
    let neg = bits >> 63 != 0;
    let exp = ((bits >> 52) & 0x7FF) as i32;
    let mant = bits & 0x000F_FFFF_FFFF_FFFF;
    if exp == 0 {
        (mant, -1074, neg) // zero or subnormal
    } else {
        (mant | (1 << 52), exp - 1075, neg)
    }
}

/// Magnitude limbs carried by an `FxN`. Sized to the deepest frame's
/// worst case with one limb of headroom: frac 1184 puts an O(1) value at
/// 19 limbs, but the crossover path can hold states up to the trust limit
/// (`|R|² ≤ MAX_R2 = 1e12` ⇒ `|z| < 2^20`), whose squares reach 2^42 →
/// 20 limbs, and `add_mag` needs one limb past the longer operand for its
/// carry slot → 21. The struct shrinks 208 → 192 bytes, which trims the
/// zero-and-copy traffic every operation pays (the direct loop constructs
/// ~6 `FxN`s per step).
pub const MAG_LIMBS: usize = 22;
/// Limbs in the schoolbook-multiplication scratch (products of two
/// `MAG_LIMBS`-wide magnitudes; in practice ≤ 2·1185/64 + 2 ≈ 38).
pub const MUL_LIMBS: usize = 48;

/// A fixed-point number: value = (-1)^neg · mag · 2^-frac.
///
/// `Copy` stack representation of v1's `Fx`: `mag` is little-endian, the top
/// `len` limbs hold the magnitude with limb `len-1` nonzero; `len == 0` is
/// zero. Untouched limbs above `len` are always zero.
#[derive(Clone, Copy, Debug)]
pub struct FxN {
    mag: [u64; MAG_LIMBS],
    len: usize,
    neg: bool,
    /// Fractional bits: value = (-1)^neg · mag · 2^-frac.
    pub frac: u32,
}

impl Default for FxN {
    fn default() -> FxN {
        FxN { mag: [0; MAG_LIMBS], len: 0, neg: false, frac: 0 }
    }
}

impl PartialEq for FxN {
    /// Exact equality; only meaningful between values of equal `frac`.
    /// Zero equals zero at equal `frac` — the sign is not part of a zero's
    /// identity (v1's `Fx` carried a latent bug here: its conjunctive form
    /// compared zero against zero as unequal; the step-9 fuzz's `mul`
    /// commutativity check — whose product can be zero — caught it).
    fn eq(&self, other: &Self) -> bool {
        if self.frac != other.frac || self.is_zero() != other.is_zero() {
            return false;
        }
        self.is_zero()
            || (self.neg == other.neg
                && cmp_mag(&self.mag[..self.len], &other.mag[..other.len]) == Ordering::Equal)
    }
}

impl FxN {
    pub fn zero(frac: u32) -> FxN {
        FxN { mag: [0; MAG_LIMBS], len: 0, neg: false, frac }
    }

    pub fn is_zero(&self) -> bool {
        self.len == 0
    }

    /// Test/debug accessor: the sign.
    pub(crate) fn is_neg(&self) -> bool {
        self.neg
    }

    /// Crate-private accessor: the magnitude limbs and sign, for the
    /// narrow fixed-point re-derivation loop in [`crate::shade`].
    pub(crate) fn limbs(&self) -> (&[u64], bool) {
        (&self.mag[..self.len], self.neg)
    }

    /// Exact serialisation for a view hand-off: `-` for a negative value,
    /// then the magnitude limbs in hex, least significant first, comma
    /// separated. [`FxN::from_hex`] restores it (with the `frac` it was
    /// written on).
    pub(crate) fn to_hex(self) -> String {
        let (mag, neg) = self.limbs();
        let mut out = String::with_capacity(8 + 17 * mag.len());
        if neg {
            out.push('-');
        }
        for (i, &limb) in mag.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&format!("{limb:x}"));
        }
        out
    }

    /// The value [`FxN::to_hex`] wrote, on the `frac` grid it is read with.
    pub(crate) fn from_hex(text: &str, frac: u32) -> Option<FxN> {
        let (neg, digits) = match text.strip_prefix('-') {
            Some(rest) => (true, rest),
            None => (false, text),
        };
        let mut mag = [0u64; MAG_LIMBS];
        let mut len = 0usize;
        for limb in digits.split(',').filter(|d| !d.is_empty()) {
            if len >= MAG_LIMBS {
                return None;
            }
            mag[len] = u64::from_str_radix(limb, 16).ok()?;
            len += 1;
        }
        // Restore the "top limb nonzero" invariant a magnitude carries.
        while len > 0 && mag[len - 1] == 0 {
            len -= 1;
        }
        Some(FxN { mag, len, neg: neg && len > 0, frac })
    }

    /// Assemble from freshly computed limbs; every construction path in this
    /// module goes through here so the capacity check is in one place.
    fn from_limbs(mag: &[u64], neg: bool, frac: u32) -> FxN {
        debug_assert!(mag.len() <= MAG_LIMBS, "FxN magnitude overflows {MAG_LIMBS} limbs (frac {frac})");
        let mut out = FxN { mag: [0; MAG_LIMBS], len: mag.len(), neg, frac };
        out.mag[..mag.len()].copy_from_slice(mag);
        out
    }

    /// Convert an f64 onto the `frac` grid. f64 values are `m · 2^e` with a
    /// 53-bit `m`; when `e + frac ≥ 0` the result is exact, otherwise it
    /// rounds half-up (the value is then far below the grid's resolution).
    pub fn from_f64(v: f64, frac: u32) -> FxN {
        let (m, e, neg) = decompose_f64(v);
        if m == 0 {
            return FxN::zero(frac);
        }
        let shift = e + frac as i32;
        let mut buf = [0u64; MAG_LIMBS];
        let len = if shift >= 0 {
            shl_mag(&mut buf, &[m], shift as u32)
        } else {
            shr_mag_round(&mut buf, &[m], (-shift) as u32)
        };
        let neg = neg && len > 0;
        FxN::from_limbs(&buf[..len], neg, frac)
    }

    /// Best f64 approximation (for colouring, bail-out checks, anchoring).
    /// Takes the top limb as a 64-bit significand; the discarded low limbs
    /// contribute < 2^-63 relative — far below any tolerance these feeds
    /// operate at.
    pub fn to_f64(self) -> f64 {
        if self.is_zero() {
            return 0.0;
        }
        let len = self.len;
        let top = self.mag[len - 1];
        let s = top.leading_zeros();
        let mut hi = top << s;
        if s > 0 && len >= 2 {
            hi |= self.mag[len - 2] >> (64 - s);
        }
        // value ≈ hi · 2^(64·(len-1) - s - frac), hi ∈ [2^63, 2^64).
        let e = 64i32 * (len as i32 - 1) - s as i32 - self.frac as i32;
        let e = e.clamp(-1080, 950); // saturates to 0 / a finite huge value
        // Assemble the f64 from hi's top bits instead of
        // `(hi as f64) * 2^e`: a variable-exponent `powi` costs ~6 ns, and
        // this runs twice per direct-path iteration and four times per
        // reference-orbit build step. Round hi to 53 bits (half-up), then
        // build the encoding: value = m · 2^(11 + e) with m ∈ [2^52, 2^53),
        // so the biased exponent field is 1023 + 52 + 11 + e. The clamp
        // keeps the field in [6, 2037] — always normal, no subnormal path.
        let mut m = hi >> 11;
        if (hi >> 10) & 1 != 0 {
            m += 1; // round half-up; may carry into the next binade
        }
        let mut field = (e as i64 + 1086) as u64; // e ≥ −1080 ⇒ field ≥ 6
        if m >> 53 != 0 {
            m >>= 1; // m == 2^53: renormalise down, bump the exponent
            field += 1;
        }
        let f = f64::from_bits((field << 52) | (m & ((1u64 << 52) - 1)));
        if self.neg { -f } else { f }
    }

    /// Round this value to at most `frac` fractional bits (a no-op when
    /// already at or below it). Used by the crossover tail's
    /// re-derivation, which only needs ~86 bits of precision to survive
    /// the tail's amplification — the frame's full frac is overkill.
    pub fn trunc_frac(&self, frac: u32) -> FxN {
        if frac >= self.frac {
            return *self;
        }
        let mut buf = [0u64; MAG_LIMBS + 1];
        let len = shr_mag_round(&mut buf, &self.mag[..self.len], self.frac - frac);
        FxN::from_limbs(&buf[..len], self.neg, frac)
    }

    /// Left-shift the magnitude so the value carries at least `frac`
    /// fractional bits (exact; a no-op when already wide enough).
    pub fn rescale_up(&mut self, frac: u32) {
        if frac > self.frac {
            let mut buf = [0u64; MAG_LIMBS];
            let len = shl_mag(&mut buf, &self.mag[..self.len], frac - self.frac);
            self.mag = buf;
            self.len = len;
            self.frac = frac;
        }
    }

    fn aligned(&self, frac: u32) -> FxN {
        if self.frac >= frac {
            *self
        } else {
            let mut c = *self;
            c.rescale_up(frac);
            c
        }
    }

    pub fn add(&self, o: &FxN) -> FxN {
        if self.frac == o.frac {
            return add_impl(self, o);
        }
        let f = self.frac.max(o.frac);
        let a = self.aligned(f);
        let b = o.aligned(f);
        add_impl(&a, &b)
    }

    pub fn sub(&self, o: &FxN) -> FxN {
        let neg = o.flip();
        self.add(&neg)
    }

    /// `|self| < |o|`, exactly, on the finer of the two grids.
    pub fn abs_lt(&self, o: &FxN) -> bool {
        let frac = self.frac.max(o.frac);
        let (a, b) = (self.aligned(frac), o.aligned(frac));
        cmp_mag(&a.mag[..a.len], &b.mag[..b.len]) == Ordering::Less
    }

    pub fn flip(&self) -> FxN {
        FxN { mag: self.mag, len: self.len, neg: !self.neg, frac: self.frac }
    }

    /// Product, rounded back to the (aligned) operand `frac`. Requires the
    /// iteration code to keep operands on one grid; mixed `frac`s align up.
    /// Caller-supplied multiplication scratch (see [`FxN::mul`]).
    pub fn mul_into(&self, o: &FxN, scratch: &mut [u64; MUL_LIMBS]) -> FxN {
        if self.is_zero() || o.is_zero() {
            return FxN::zero(self.frac.max(o.frac));
        }
        if self.frac == o.frac {
            return mul_aligned(self, o, scratch);
        }
        let f = self.frac.max(o.frac);
        let (x, y) = (self.aligned(f), o.aligned(f));
        mul_aligned(&x, &y, scratch)
    }

    /// [`FxN::mul_into`] with stack-allocated scratch.
    pub fn mul(&self, o: &FxN) -> FxN {
        let mut scratch = [0u64; MUL_LIMBS];
        self.mul_into(o, &mut scratch)
    }

    /// Square with caller-supplied scratch: [`FxN::mul_into`]`(self, self)`
    /// through the dedicated symmetric squaring kernel (identical product
    /// limbs and rounding).
    pub fn sqr_into(&self, scratch: &mut [u64; MUL_LIMBS]) -> FxN {
        if self.is_zero() {
            return FxN::zero(self.frac);
        }
        sqr_aligned(self, scratch)
    }

    /// [`FxN::sqr_into`] with stack-allocated scratch.
    pub fn sqr(&self) -> FxN {
        let mut scratch = [0u64; MUL_LIMBS];
        self.sqr_into(&mut scratch)
    }

    /// `self * k` for an f64 scalar, result on `self`'s grid. The exact
    /// product `mag·m·2^e` is shifted back onto the grid, rounding half-up
    /// — one rounding of ~2^-frac, invisible at every consumer's tolerance.
    pub fn mul_f64(&self, k: f64) -> FxN {
        if self.is_zero() || k == 0.0 {
            return FxN::zero(self.frac);
        }
        let (m, e, neg_k) = decompose_f64(k);
        let mut prod = [0u64; MUL_LIMBS];
        let plen = mul_mag(&mut prod, &self.mag[..self.len], &[m]);
        // Wide scratch: the product is up to self.len + 1 limbs, and the
        // rounding shift needs one limb of headroom past that.
        let mut buf = [0u64; MUL_LIMBS];
        let len = if e >= 0 {
            shl_mag(&mut buf, &prod[..plen], e as u32)
        } else {
            shr_mag_round(&mut buf, &prod[..plen], (-e) as u32)
        };
        let neg = self.neg != neg_k && len > 0;
        FxN::from_limbs(&buf[..len], neg, self.frac)
    }

    /// `self + k` for an f64 scalar: `k` is placed on `self`'s grid (exact
    /// when its exponent allows, else half-up) and added as an integer.
    pub fn add_f64(&self, k: f64) -> FxN {
        if k == 0.0 {
            return *self;
        }
        let (m, e, neg_k) = decompose_f64(k);
        let shift = e + self.frac as i32;
        let mut addend = [0u64; MAG_LIMBS];
        let alen = if shift >= 0 {
            shl_mag(&mut addend, &[m], shift as u32)
        } else {
            shr_mag_round(&mut addend, &[m], (-shift) as u32)
        };
        if alen == 0 {
            return *self;
        }
        if self.is_zero() {
            return FxN::from_limbs(&addend[..alen], neg_k, self.frac);
        }
        let mut out = [0u64; MAG_LIMBS];
        if self.neg == neg_k {
            let len = add_mag(&mut out, &self.mag[..self.len], &addend[..alen]);
            FxN::from_limbs(&out[..len], self.neg, self.frac)
        } else {
            match cmp_mag(&self.mag[..self.len], &addend[..alen]) {
                Ordering::Equal => FxN::zero(self.frac),
                Ordering::Greater => {
                    let len = sub_mag(&mut out, &self.mag[..self.len], &addend[..alen]);
                    FxN::from_limbs(&out[..len], self.neg, self.frac)
                }
                Ordering::Less => {
                    let len = sub_mag(&mut out, &addend[..alen], &self.mag[..self.len]);
                    FxN::from_limbs(&out[..len], neg_k, self.frac)
                }
            }
        }
    }
}

/// Signed addition; operands must share a `frac`.
fn add_impl(a: &FxN, b: &FxN) -> FxN {
    if a.is_zero() {
        return *b;
    }
    if b.is_zero() {
        return *a;
    }
    let mut out = [0u64; MAG_LIMBS];
    if a.neg == b.neg {
        let len = add_mag(&mut out, &a.mag[..a.len], &b.mag[..b.len]);
        FxN::from_limbs(&out[..len], a.neg, a.frac)
    } else {
        match cmp_mag(&a.mag[..a.len], &b.mag[..b.len]) {
            Ordering::Equal => FxN::zero(a.frac),
            Ordering::Greater => {
                let len = sub_mag(&mut out, &a.mag[..a.len], &b.mag[..b.len]);
                FxN::from_limbs(&out[..len], a.neg, a.frac)
            }
            Ordering::Less => {
                let len = sub_mag(&mut out, &b.mag[..b.len], &a.mag[..a.len]);
                FxN::from_limbs(&out[..len], b.neg, a.frac)
            }
        }
    }
}

/// Product of two equally-fractied values, rounded half-up onto that grid.
/// `scratch` is the zero-able `[u64; MUL_LIMBS]` schoolbook buffer.
fn mul_aligned(a: &FxN, b: &FxN, scratch: &mut [u64; MUL_LIMBS]) -> FxN {
    let plen = mul_mag(scratch, &a.mag[..a.len], &b.mag[..b.len]);
    debug_assert!(plen < MUL_LIMBS);
    let frac = a.frac;
    let len = shr_round_ip(scratch, plen, frac);
    let neg = a.neg != b.neg && len > 0;
    FxN::from_limbs(&scratch[..len], neg, frac)
}

/// Square of a value, rounded half-up onto its own grid. Its product limbs
/// equal [`mul_mag`]`(a, a)` exactly; only the redundant cross-products are
/// skipped.
fn sqr_aligned(a: &FxN, scratch: &mut [u64; MUL_LIMBS]) -> FxN {
    let plen = sqr_mag(scratch, &a.mag[..a.len]);
    debug_assert!(plen < MUL_LIMBS);
    let frac = a.frac;
    let len = shr_round_ip(scratch, plen, frac);
    // A square is non-negative; the sign of zero is already false.
    FxN::from_limbs(&scratch[..len], false, frac)
}

// ---------------------------------------------------------------------------
// Unsigned magnitude helpers (little-endian u64 limbs, top limb normalized).
// All write into caller stack buffers; no allocation anywhere.
// ---------------------------------------------------------------------------

fn cmp_mag(a: &[u64], b: &[u64]) -> Ordering {
    let mut i = a.len();
    let mut j = b.len();
    while i > 0 && a[i - 1] == 0 {
        i -= 1;
    }
    while j > 0 && b[j - 1] == 0 {
        j -= 1;
    }
    if i != j {
        return i.cmp(&j);
    }
    for k in (0..i).rev() {
        match a[k].cmp(&b[k]) {
            Ordering::Equal => continue,
            o => return o,
        }
    }
    Ordering::Equal
}

/// `a + b`; `out` needs room for `max(a.len(), b.len()) + 1` limbs.
fn add_mag(out: &mut [u64], a: &[u64], b: &[u64]) -> usize {
    let (long, short) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    debug_assert!(long.len() < out.len());
    let mut carry = 0u64;
    for (i, &x) in long.iter().enumerate() {
        let y = if i < short.len() { short[i] } else { 0 };
        let (s, c1) = x.overflowing_add(y);
        let (s2, c2) = s.overflowing_add(carry);
        out[i] = s2;
        carry = (c1 as u64) + (c2 as u64);
    }
    if carry != 0 {
        out[long.len()] = carry;
        long.len() + 1
    } else {
        long.len()
    }
}

/// `a - b` assuming `a >= b`; trims trailing zeros.
fn sub_mag(out: &mut [u64], a: &[u64], b: &[u64]) -> usize {
    debug_assert!(a.len() <= out.len());
    let mut borrow = 0u64;
    for (i, &x) in a.iter().enumerate() {
        let y = if i < b.len() { b[i] } else { 0 };
        let (d1, b1) = x.overflowing_sub(y);
        let (d, b2) = d1.overflowing_sub(borrow);
        borrow = (b1 as u64) | (b2 as u64);
        out[i] = d;
    }
    let mut len = a.len();
    while len > 0 && out[len - 1] == 0 {
        len -= 1;
    }
    len
}

/// Schoolbook magnitude multiplication with `u128` carries; zeroes its
/// output region first, so `scratch` may be reused across calls.
fn mul_mag(out: &mut [u64], a: &[u64], b: &[u64]) -> usize {
    if a.is_empty() || b.is_empty() {
        return 0;
    }
    debug_assert!(a.len() + b.len() <= out.len());
    out[..a.len() + b.len()].fill(0);
    for (i, &x) in a.iter().enumerate() {
        let mut carry = 0u128;
        for (j, &y) in b.iter().enumerate() {
            let cur = out[i + j] as u128 + (x as u128) * (y as u128) + carry;
            out[i + j] = cur as u64;
            carry = cur >> 64;
        }
        let mut k = i + b.len();
        while carry != 0 {
            let cur = out[k] as u128 + carry;
            out[k] = cur as u64;
            carry = cur >> 64;
            k += 1;
        }
    }
    let mut len = a.len() + b.len();
    while len > 0 && out[len - 1] == 0 {
        len -= 1;
    }
    len
}

/// Symmetric squaring `a·a` with `n(n+1)/2` products, accumulated column by
/// column. Writes every limb of the `2n`-limb product (including the final
/// carry) without pre-zeroing, and trims trailing zero limbs like
/// [`mul_mag`]; the limbs are mathematically unique, so they match
/// `mul_mag(a, a)` bit for bit.
fn sqr_mag(out: &mut [u64], a: &[u64]) -> usize {
    let n = a.len();
    if n == 0 {
        return 0;
    }
    debug_assert!(2 * n <= out.len());
    let mut carry: u128 = 0;
    for k in 0..2 * n - 1 {
        // Column k sums a_i·a_j over i+j=k: diagonal terms once and
        // off-diagonal pairs doubled. The terms can exceed u128 (a single
        // doubled 128-bit product does), so `acc` holds the low 128 bits
        // and `hi` counts multiples of 2^128.
        let mut acc: u128 = carry;
        let mut hi: u64 = 0;
        let lo = k.saturating_sub(n - 1);
        let hi_i = k.min(n - 1);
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
        out[k] = acc as u64;
        carry = (acc >> 64) + ((hi as u128) << 64);
    }
    // Final carry limb: the square fits in 2n limbs.
    debug_assert!(carry >> 64 == 0);
    out[2 * n - 1] = carry as u64;
    let mut len = 2 * n;
    while len > 0 && out[len - 1] == 0 {
        len -= 1;
    }
    len
}

/// Left-shift by `n` bits; `out` needs `a.len() + n/64 + 1` limbs.
fn shl_mag(out: &mut [u64], a: &[u64], n: u32) -> usize {
    if a.is_empty() {
        return 0;
    }
    if n == 0 {
        out[..a.len()].copy_from_slice(a);
        return a.len();
    }
    let ls = (n / 64) as usize;
    let bs = n % 64;
    debug_assert!(a.len() + ls < out.len());
    if bs == 0 {
        out[ls..ls + a.len()].copy_from_slice(a);
        a.len() + ls
    } else {
        let inv = 64 - bs;
        let mut carry = 0u64;
        for (i, &x) in a.iter().enumerate() {
            let j = i + ls;
            out[j] = (x << bs) | carry;
            carry = x >> inv;
        }
        out[ls + a.len()] = carry;
        let mut len = ls + a.len() + 1;
        while len > 0 && out[len - 1] == 0 {
            len -= 1;
        }
        len
    }
}

/// In-place right shift by `n` bits (no rounding), trimming trailing zeros.
/// Reads happen at indices >= the write index, so the ascending loop is
/// aliasing-safe.
fn shr_shift_ip(buf: &mut [u64], len: usize, n: u32) -> usize {
    if len == 0 || n == 0 {
        return len;
    }
    let ls = (n / 64) as usize;
    let bs = n % 64;
    if ls >= len {
        return 0;
    }
    let new_len = len - ls;
    if bs == 0 {
        // Ascending element copy: reads at ls+k precede their writes.
        for k in 0..new_len {
            buf[k] = buf[ls + k];
        }
    } else {
        let inv = 64 - bs;
        for k in 0..new_len {
            let lo = buf[ls + k];
            let hi = if ls + k + 1 < len { buf[ls + k + 1] } else { 0 };
            buf[k] = (lo >> bs) | (hi << inv);
        }
    }
    let mut l = new_len;
    while l > 0 && buf[l - 1] == 0 {
        l -= 1;
    }
    l
}

/// Right-shift `buf[..len]` by `n` bits in place, rounding half-up:
/// computes `(a + 2^(n-1)) >> n` without materialising the half-ulp addend.
/// `buf` needs one limb of headroom past `len` (the addend can carry).
fn shr_round_ip(buf: &mut [u64], len: usize, n: u32) -> usize {
    if len == 0 || n == 0 {
        return len;
    }
    let bitlen = (len as u32) * 64 - buf[len - 1].leading_zeros();
    if n >= bitlen {
        // a / 2^n ∈ (0, 1]; rounds to 1 exactly at n == bitlen.
        if n == bitlen {
            buf[0] = 1;
            for v in buf[1..len].iter_mut() {
                *v = 0;
            }
            return 1;
        }
        return 0;
    }
    let h = n - 1;
    let li = (h / 64) as usize; // < len, since n < bitlen <= len*64
    let bi = h % 64;
    let mut carry = 0u64;
    for (k, slot) in buf.iter_mut().enumerate().take(len) {
        let extra = if k == li { 1u64 << bi } else { 0 };
        let (s1, c1) = slot.overflowing_add(extra);
        let (s2, c2) = s1.overflowing_add(carry);
        *slot = s2;
        carry = (c1 as u64) + (c2 as u64);
    }
    let mut sum_len = len;
    if carry != 0 {
        debug_assert!(sum_len < buf.len());
        buf[sum_len] = carry;
        sum_len += 1;
    }
    shr_shift_ip(buf, sum_len, n)
}

/// Right-shift `a` by `n` bits, rounding half-up, into `out` (which may be
/// a fresh buffer). Needs `a.len() + 1` limbs of room in `out`.
fn shr_mag_round(out: &mut [u64], a: &[u64], n: u32) -> usize {
    debug_assert!(out.len() > a.len());
    out[..a.len()].copy_from_slice(a);
    shr_round_ip(out, a.len(), n)
}

/// Right-shift by `n` bits, dropping the shifted-out low bits (no rounding).
fn shr_plain(out: &mut [u64], a: &[u64], n: u32) -> usize {
    out[..a.len()].copy_from_slice(a);
    shr_shift_ip(out, a.len(), n)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fxn(v: f64, frac: u32) -> FxN {
        FxN::from_f64(v, frac)
    }

    #[test]
    fn frac_for_scale_grows_with_depth() {
        let shallow = frac_for_scale(0.004);
        let deep = frac_for_scale(1e-27);
        assert!(deep > shallow);
        // ~90 bits needed at 1e-27, plus the guard.
        assert!((90 + GUARD_BITS - 1..=90 + GUARD_BITS + 1).contains(&deep));
        // Subnormal scales are accepted and provisioned.
        assert!(frac_for_scale(5e-324) > 1000);
        // MIN_SCALE = 5e-324 (== f64::from_bits(1) == 2^-1074) is the deepest
        // frame the app can request: 1074 + 110 = 1184 bits (REWRITE.md says
        // 1185; either way 19 limbs) -> fits MAG_LIMBS, and its products fit
        // the 48-limb scratch with headroom.
        let deepest = frac_for_scale(5e-324);
        assert_eq!(deepest, 1184);
        assert!((deepest as usize).div_ceil(64) <= MAG_LIMBS);
        assert!(2 * deepest as usize / 64 + 2 <= MUL_LIMBS);
    }

    #[test]
    fn from_f64_is_exact_and_round_trips() {
        for &v in &[0.0f64, 1.0, -0.6, 0.3, -1.749_438_805_518_34, 1e-300, 6e-16] {
            let f = fxn(v, 200);
            assert!((f.to_f64() - v).abs() <= 1e-15 * v.abs().max(1.0), "round trip {v}");
        }
        // Exact on the grid: 0.5 at frac 4 is representable, must not drift.
        let h = fxn(0.5, 4);
        assert_eq!(h.to_f64(), 0.5);
        assert_eq!(h.sub(&fxn(0.25, 4)).to_f64(), 0.25);
    }

    #[test]
    fn add_captures_low_order_bits() {
        // 1 + 1e-17 rounds to 1.0 in plain f64; the delta must survive.
        let a = fxn(1.0, 200);
        let b = fxn(1e-17, 200);
        let s = a.add(&b);
        assert!((s.to_f64() - (1.0 + 1e-17)).abs() < 1e-19);
        assert_ne!(s, a);
    }

    #[test]
    fn mul_keeps_cross_terms() {
        // (1 + 1e-17)^2 = 1 + 2e-17 + 1e-34.
        let a = fxn(1.0, 200).add(&fxn(1e-17, 200));
        let p = a.mul(&a);
        assert!((p.to_f64() - (1.0 + 2e-17)).abs() < 1e-19);
    }

    #[test]
    fn sub_borrows_across_limbs() {
        let frac = 200;
        let big = fxn(1.0, frac);
        let tiny = fxn(1e-30, frac);
        let d = big.sub(&tiny);
        assert!((d.to_f64() - (1.0 - 1e-30)).abs() < 1e-19);
        // Multi-limb borrow chain: 2^300 - 1 style.
        let a = FxN::from_f64(1.0, 400);
        let b = fxn(1e-100, 400);
        let c = a.sub(&b);
        assert!(c.add(&b) == a, "sub/add round trip failed");
    }

    #[test]
    fn mul_is_commutative_and_roughly_distributive() {
        let frac = 200;
        let a = fxn(0.3, frac);
        let b = fxn(-1.2, frac);
        let ab = a.mul(&b);
        let ba = b.mul(&a);
        assert!((ab.to_f64() - ba.to_f64()).abs() < 1e-15);
        assert!((ab.to_f64() - (-0.36)).abs() < 1e-15);
        assert!(ab.is_neg());
    }

    #[test]
    fn deep_zoom_coordinates_stay_distinct() {
        // The whole point: two points closer than one f64 ulp of their
        // magnitude must still be distinguishable.
        let frac = frac_for_scale(1e-30);
        let base = fxn(-0.743_643_887_037_151, frac);
        let near = base.add_f64(1e-31);
        assert_ne!(near, base);
        assert!((near.sub(&base).to_f64() - 1e-31).abs() < 1e-45);
    }

    #[test]
    fn rescale_up_is_exact() {
        let mut a = fxn(-0.743_643_887_037_151, 100);
        let before = a.to_f64();
        a.rescale_up(500);
        assert_eq!(a.frac, 500);
        assert!((a.to_f64() - before).abs() < 1e-15);
        // And the extra resolution is real.
        let d = a.sub(&fxn(-0.743_643_887_037_151, 500));
        assert!(d.is_zero());
    }

    #[test]
    fn abs_lt_compares_magnitudes_across_grids() {
        assert!(fxn(-0.25, 64).abs_lt(&fxn(0.5, 200)));
        assert!(!fxn(0.5, 200).abs_lt(&fxn(-0.25, 64)));
        assert!(!fxn(0.5, 64).abs_lt(&fxn(-0.5, 200)), "equal magnitudes");
        assert!(fxn(0.0, 64).abs_lt(&fxn(5e-324, 1184)), "the smallest f64 is above zero");
    }

    #[test]
    fn mul_f64_and_add_f64() {
        let frac = 200;
        let a = fxn(0.25, frac);
        // 0.25 * (1 - 0.3) = 0.175
        let m = a.mul_f64(0.7);
        assert!((m.to_f64() - 0.175).abs() < 1e-16);
        let s = a.add_f64(-0.125);
        assert!((s.to_f64() - 0.125).abs() < 1e-16);
        // Negative scalar flips the sign.
        assert!(a.mul_f64(-2.0).is_neg());
        assert!((a.mul_f64(-2.0).to_f64() + 0.5).abs() < 1e-16);
    }

    #[test]
    fn shr_rounds_half_up() {
        // 3 >> 1 = 1.5 -> rounds to 2; 2 >> 1 = 1 exactly.
        let mut buf = [0u64; MAG_LIMBS];
        buf[0] = 3;
        let r = shr_round_ip(&mut buf, 1, 1);
        assert_eq!(&buf[..r], &[2]);
        let mut buf = [0u64; MAG_LIMBS];
        buf[0] = 2;
        let r = shr_round_ip(&mut buf, 1, 1);
        assert_eq!(&buf[..r], &[1]);
        // Shift past the magnitude rounds to 1 exactly at n == bitlen, else 0.
        let mut buf = [0u64; MAG_LIMBS];
        buf[0] = 1;
        assert_eq!(shr_round_ip(&mut buf, 1, 1), 1); // bitlen 1, n == bitlen
        assert_eq!(shr_round_ip(&mut buf, 1, 2), 0);
    }

    #[test]
    fn shifts_across_limb_boundaries() {
        let frac = 300;
        let a = fxn(1.0, frac);
        for n in [1u32, 63, 64, 65, 127, 128, 299, 300] {
            let mut up = [0u64; MAG_LIMBS];
            let ulen = shl_mag(&mut up, &a.mag[..a.len], n);
            let mut back = [0u64; MAG_LIMBS];
            let blen = shr_plain(&mut back, &up[..ulen], n);
            assert_eq!(&back[..blen], &a.mag[..a.len], "shift round trip failed at n={n}");
        }
        // Left shift by exactly frac keeps the value.
        let mut doubled = [0u64; MAG_LIMBS];
        let dlen = shl_mag(&mut doubled, &a.mag[..a.len], frac);
        let v = FxN::from_limbs(&doubled[..dlen], false, 2 * frac);
        assert!((v.to_f64() - 1.0).abs() < 1e-15);
    }

    /// The pre-bit-assembly `to_f64`: `(hi as f64) * 2^e` with the same
    /// limb decomposition and clamp. The reference the bit-assembly form
    /// must match — the two differ only in tie rounding (half-up vs
    /// even), one ulp at most.
    fn to_f64_powi(v: &FxN) -> f64 {
        if v.is_zero() {
            return 0.0;
        }
        let len = v.len;
        let top = v.mag[len - 1];
        let s = top.leading_zeros();
        let mut hi = top << s;
        if s > 0 && len >= 2 {
            hi |= v.mag[len - 2] >> (64 - s);
        }
        let e = 64i32 * (len as i32 - 1) - s as i32 - v.frac as i32;
        let e = e.clamp(-1080, 950);
        let f = (hi as f64) * 2.0f64.powi(e);
        if v.neg { -f } else { f }
    }

    /// The bit-assembly `to_f64` must track the `powi` expression across
    /// magnitudes, grids, and both clamp ends — including values whose
    /// exponent saturates (2^-1074 on the deepest grid clamps to −1080).
    /// Where they disagree, the assembly form wins: `powi` computes
    /// `1 / 2^-e`, whose intermediate overflows for `e < -1023`, so the
    /// old expression returned 0 for every value below ~2^-960 while the
    /// assembly stays exact down to the clamp's 2^-1017 floor.
    #[test]
    fn to_f64_bit_assembly_tracks_powi() {
        let values = [
            0.5f64, 1.0, -0.6, -1.0, 1e-30, 1e-300, 6e-16, -1.749_438_805_518_34,
            1e12, 2.0f64.powi(-1074), 5e-324, -2.0f64.powi(-500),
        ];
        let clamp_floor = 2.0f64.powi(-1010); // ≥ the 2^-1017 saturation, with slack
        for &v in &values {
            for &frac in &[4u32, 50, 200, 400, 800, 1184] {
                let f = FxN::from_f64(v, frac);
                let got = f.to_f64();
                let want = to_f64_powi(&f);
                if want != 0.0 {
                    let tol = want.abs() * 2.0f64.powi(-51);
                    assert!(
                        (got - want).abs() <= tol,
                        "v {v:e} frac {frac}: bit assembly {got:e} vs powi {want:e}"
                    );
                } else {
                    // The powi expression underflowed to 0: the assembly
                    // result must be within |v| of the true value (which
                    // also covers the grid rounding v to zero) or the
                    // saturated clamp-floor value.
                    assert!(
                        (got - v).abs() <= v.abs() || got.abs() <= clamp_floor,
                        "v {v:e} frac {frac}: powi gave 0, assembly gave {got:e}"
                    );
                }
            }
        }
    }

    /// Direct A/B: the bit-assembly `to_f64` vs the old
    /// `(hi as f64) * 2^e` expression on the same values, same process.
    /// Run with `cargo test --release -- --ignored to_f64_ab --nocapture`.
    #[test]
    #[ignore]
    fn to_f64_ab() {
        use std::time::Instant;
        let fracs = [50u32, 200, 400, 800, 1184];
        let vals = [0.5f64, 1.0, -0.6, 6e-16, -1.749_438_805_518_34, 1e12, 1e-30];
        let mut fx: Vec<FxN> = Vec::new();
        for &v in &vals {
            for &frac in &fracs {
                fx.push(FxN::from_f64(v, frac));
            }
        }
        let reps = 2_000_000u32;
        let mut sink = 0.0f64;
        // Round-robin the values so neither loop enjoys one hot cache line
        // (index wraps by comparison — no per-iteration division).
        let mut i = 0usize;
        let t0 = Instant::now();
        for _ in 0..reps {
            sink += fx[i].to_f64();
            i += 1;
            if i == fx.len() {
                i = 0;
            }
        }
        let new_ns = t0.elapsed().as_secs_f64() * 1e9 / reps as f64;
        i = 0;
        let t0 = Instant::now();
        for _ in 0..reps {
            sink += to_f64_powi(&fx[i]);
            i += 1;
            if i == fx.len() {
                i = 0;
            }
        }
        let old_ns = t0.elapsed().as_secs_f64() * 1e9 / reps as f64;
        println!("to_f64: bit assembly {new_ns:.2} ns vs powi {old_ns:.2} ns (sink {sink})");
    }

    #[test]
    fn to_f64_handles_large_and_tiny() {
        let frac = 200;
        let big = fxn(1e12, frac);
        assert!((big.to_f64() - 1e12).abs() < 1e-3);
        let tiny = fxn(1e-30, frac);
        assert!((tiny.to_f64() - 1e-30).abs() < 1e-45);
        let z = FxN::zero(frac);
        assert_eq!(z.to_f64(), 0.0);
        assert!(z.is_zero());
    }

    #[test]
    fn mul_into_matches_mul_and_reuses_scratch() {
        // mul_into must equal mul, and a dirty scratch must not leak.
        let mut scratch = [0u64; MUL_LIMBS];
        scratch.fill(u64::MAX);
        let a = fxn(-1.749_438_805_518_34, 200);
        let b = fxn(6e-16, 200);
        assert_eq!(a.mul_into(&b, &mut scratch), a.mul(&b));
        scratch.fill(1);
        assert_eq!(a.mul_into(&b, &mut scratch), a.mul(&b));
        // Mixed fracs align up before multiplying, like Fx.
        let c = fxn(0.3, 100);
        assert_eq!(a.mul_into(&c, &mut scratch), a.mul(&c));
        assert_eq!(a.mul_into(&c, &mut scratch), a.mul(&c));
    }

    /// Limb-level squaring equivalence: every product limb (not just the
    /// rounded FxN result) matches schoolbook `mul_mag(a, a)` for lengths
    /// 1..=MAG_LIMBS, including zeros, all-ones and random limbs.
    #[test]
    fn sqr_mag_matches_mul_mag_limb_for_limb() {
        let mut seed = 0x51A7_3C2D_9E41_B6F0u64;
        let mut next = move || {
            seed ^= seed >> 12;
            seed ^= seed << 25;
            seed ^= seed >> 27;
            seed.wrapping_mul(0x2545_F491_4F6C_DD1D)
        };
        let mut out = [0u64; MUL_LIMBS];
        assert_eq!(sqr_mag(&mut out, &[]), 0);
        for n in 1..=MAG_LIMBS {
            for case in 0..120 {
                let mut a = [0u64; MAG_LIMBS];
                match case {
                    0 => {} // all zero
                    1 => a[..n].fill(u64::MAX),
                    2 => {
                        a[..n].fill(0);
                        a[0] = 1;
                    }
                    _ => {
                        for x in a[..n].iter_mut() {
                            *x = next();
                        }
                        if case % 4 == 0 {
                            // Sparse or short operands.
                            let keep = 1 + (next() as usize % n);
                            for x in a[keep..n].iter_mut() {
                                *x = 0;
                            }
                        }
                    }
                }
                let mut expect = [0u64; MUL_LIMBS];
                let mut got = [0u64; MUL_LIMBS];
                let elen = mul_mag(&mut expect, &a[..n], &a[..n]);
                let glen = sqr_mag(&mut got, &a[..n]);
                assert_eq!(elen, glen, "n={n} case={case}: trimmed length");
                assert_eq!(expect[..2 * n], got[..2 * n], "n={n} case={case}: product limbs");
            }
        }
    }

    #[test]
    fn sqr_matches_mul_and_sqr_into_reuses_scratch() {
        let mut scratch = [0u64; MUL_LIMBS];
        scratch.fill(u64::MAX);
        let zero = FxN::zero(200);
        assert_eq!(zero.sqr(), zero);
        assert_eq!(zero.sqr_into(&mut scratch), zero);
        for &frac in &[50u32, 118, 200, 400, 800, 1185] {
            for &(x, y) in &[
                (0.0, 0.0),
                (-0.0, 0.0),
                (1.0, 0.0),
                (-1.0, 0.0),
                (0.3, -0.0),
                (-1.75, 6e-16),
                (1.0 + 1e-12, 1.0 - 1e-12),
                (16.0, -16.0),
            ] {
                let a = fxn(x, frac);
                let b = fxn(y, frac);
                assert_eq!(a.sqr(), a.mul(&a), "frac {frac}: {x}");
                let got = a.sqr_into(&mut scratch);
                assert_eq!(got, a.mul(&a), "frac {frac}: sqr_into {x}");
                assert_eq!(b.sqr(), b.mul(&b), "frac {frac}: {y}");
                assert_eq!(b.sqr_into(&mut scratch), b.mul(&b), "frac {frac}: sqr_into {y}");
            }
        }
        // Mixed-frac operands still align for mul; self-square stays on its
        // own grid and matches mul(self, self) exactly.
        for &frac in &[50u32, 200, 1185] {
            let a = fxn(-1.749_438_805_518_34, frac);
            let p = a.mul(&a);
            assert_eq!(a.sqr(), p);
        }
    }

    /// Mixed-frac fuzz over random operands: the align-up paths, and the
    /// laws that survive the step-9 v1 removal — every f64 readback stays
    /// within a few grid ulps of the f64-exact result, and `mul` is exactly
    /// commutative. (The limb-for-limb equivalence fuzz against v1's `Fx`
    /// was retired with it; its numbers are in the run log.)
    #[test]
    fn fuzz_mixed_fracs_track_f64() {
        // Deterministic xorshift64* generator.
        let mut seed = 0x0E67_1B48_AEA7_1C31u64;
        let mut next = move || {
            seed ^= seed >> 12;
            seed ^= seed << 25;
            seed ^= seed >> 27;
            seed.wrapping_mul(0x2545_F491_4F6C_DD1D)
        };
        let mut unit = move || (next() >> 11) as f64 * (1.0 / (1u64 << 53) as f64);
        let mut rnd = move || {
            let u = unit();
            let s = next();
            let sign = if s & (1 << 63) != 0 { -1.0 } else { 1.0 };
            let mag = match (s >> 58) % 5 {
                0 => u * 2.0,          // O(1) magnitudes
                1 => u * 1e-14,        // tiny perturbations
                2 => 1.0 + u * 1e-14,  // near-1 with sub-ulp deltas
                3 => u * 1e12,         // large coordinates
                _ => u * 2.0 - 1.0,    // signed O(1)
            };
            sign * mag
        };

        for &frac in &[50u32, 200, 400, 800, 1185] {
            for i in 0..250 {
                let (a, b, k) = (rnd(), rnd(), rnd());
                // Occasional mixed fracs exercise the align-up paths.
                let fb = if i % 5 == 0 { frac + 13 } else { frac };
                let (na, nb) = (FxN::from_f64(a, frac), FxN::from_f64(b, fb));
                // Grid tolerance: one ulp at the frame's finest grid
                // (floored at the f64 subnormal range), scaled by the
                // operands' magnitude so a cancelling sum can't outrun it,
                // plus the f64 readback's own rounding (half-up versus
                // round-to-even ties included).
                let ulp = (2.0f64).powi(-(frac.min(fb) as i32)).max(f64::MIN_POSITIVE);
                let s = a.abs().max(b.abs()).max(1.0);
                let near = |got: f64, want: f64, ulps: f64| {
                    let tol = ulps * ulp * s + want.abs() * 2.0f64.powi(-51);
                    assert!((got - want).abs() <= tol, "frac {frac} i {i}: {got} vs {want}");
                };
                near(na.to_f64(), a, 2.0);
                near(nb.to_f64(), b, 2.0);
                // add/sub round to the grid once, like the f64 side does.
                near(na.add(&nb).to_f64(), a + b, 3.0);
                near(na.sub(&nb).to_f64(), a - b, 3.0);
                // mul: exactly commutative, and the product's readback
                // within the product's own scale.
                let prod = na.mul(&nb);
                assert_eq!(prod, nb.mul(&na), "mul commutativity frac {frac} i {i}");
                assert_eq!(na.sqr(), na.mul(&na), "sqr frac {frac} i {i}");
                near(prod.to_f64(), a * b, 3.0 * s.max(1.0));
                // mul_f64 / add_f64 against the f64-exact results.
                near(na.mul_f64(k).to_f64(), a * k, 3.0 * s * k.abs().max(1.0));
                near(na.add_f64(k).to_f64(), a + k, 3.0 * s.max(k.abs()));
            }
        }
    }

    /// Measurement for the step-1 run log: stack-allocated internal scratch
    /// (`mul`) vs caller-supplied reused scratch (`mul_into`). Run with
    /// `cargo test --release -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn mul_scratch_measurement() {
        use std::time::Instant;
        let frac = 1184;
        let a = fxn(-1.749_438_805_518_34, frac);
        let b = fxn(6e-16, frac);
        let n = 500_000u128;
        let mut scratch = [0u64; MUL_LIMBS];
        let mut sink = 0u64;

        let t0 = Instant::now();
        for i in 0..n {
            sink ^= a.mul(&b).to_f64().to_bits() ^ (i as u64);
        }
        let t_internal = t0.elapsed();

        let t0 = Instant::now();
        for i in 0..n {
            sink ^= a.mul_into(&b, &mut scratch).to_f64().to_bits() ^ (i as u64);
        }
        let t_param = t0.elapsed();

        println!(
            "mul: {} ns/op (internal scratch) vs {} ns/op (mul_into, reused scratch); sink {sink:#x}",
            t_internal.as_nanos() / n,
            t_param.as_nanos() / n,
        );
    }
}
