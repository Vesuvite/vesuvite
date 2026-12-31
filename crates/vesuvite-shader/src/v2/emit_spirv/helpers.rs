//! G: interned out-of-line helpers: one pure, non-recursive `OpFunction` per quirk and mode.
#[cfg(test)]
use super::super::ir::FpMode;
use super::super::ir::{CvtOp, FpOp, FxMap, FxSet, HostFpSite, IntOp, MixSel, Scale};
#[cfg(test)]
use super::modes::Site;
use super::types::{TypeKey, glsl, op};
use super::{Ctx, R, no};

mod bvh;
mod fp_bits;
mod half_mix;
#[cfg(test)]
pub(super) mod fixture;
#[cfg(test)]
mod tests;

/// Per-site float behavior a helper body depends on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct FpSite {
    /// Inputs are flushed explicitly inside bit-level bodies.
    pub flush_in: bool,
    /// Results are flushed explicitly after rounding.
    pub flush_out: bool,
    pub scale: Scale,
    pub clamp: bool,
    pub dx10: bool,
    /// `MODE.IEEE`: propagated signalling NaNs are quieted only when set.
    pub ieee: bool,
}

impl FpSite {
    pub fn from_host(s: HostFpSite) -> Self {
        Self {
            flush_in: s.flush_in,
            flush_out: s.flush_out,
            scale: s.scale,
            clamp: s.clamp,
            dx10: s.dx10,
            ieee: s.ieee,
        }
    }

    #[cfg(test)]
    pub fn of(mode: &FpMode, site: Site) -> Self {
        Self {
            flush_in: mode.flush_input,
            flush_out: site.explicit_out,
            scale: mode.scale,
            clamp: mode.clamp,
            dx10: mode.dx10_clamp,
            ieee: mode.ieee,
        }
    }

    #[cfg(test)]
    pub fn exact(mode: &FpMode) -> Self {
        Self {
            flush_in: mode.flush_input,
            flush_out: mode.flush_output,
            scale: mode.scale,
            clamp: mode.clamp,
            dx10: mode.dx10_clamp,
            ieee: mode.ieee,
        }
    }
}

/// The biased f32 exponent of f16's smallest normal, 2^-14.
pub(super) const F16_MIN_NORMAL_F32_EXP: u32 = 127 - 14;
/// GLSL.std.450 `UnpackHalf2x16`.
pub(super) const GLSL_UNPACK_HALF_2X16: u32 = 62;
/// GLSL.std.450 `SClamp`.
pub(super) const GLSL_S_CLAMP: u32 = 45;
/// GLSL.std.450 `NClamp`.
pub(super) const GLSL_N_CLAMP: u32 = 81;
/// SPIR-V `OpBitFieldUExtract`.
pub(super) const OP_BIT_FIELD_U_EXTRACT: u16 = 203;
/// Call-site threshold at which `HelperKey::Bvh` switches to `FunctionControl::DontInline` (`0x2`).
const BVH_DONT_INLINE_CALLS: u32 = 4;
const FUNCTION_CONTROL_DONT_INLINE: u32 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum HelperKey {
    /// `(u32 bits) -> u32 bits`: flush an f32 denormal to signed zero.
    #[cfg_attr(not(test), allow(dead_code, reason = "u32-bits FTZ helper exercised by unit tests"))]
    Ftz32,
    /// `(f32) -> f32`: [`HelperKey::Ftz32`] for an f32 id, its casts inside the body.
    Ftz32F,
    /// `(f64) -> u32 bits` rounded to nearest even; genuine f64 guest sources only.
    F64ToF32,
    /// `(f64) -> u32 bits` rounded to odd (exact pre-rounding for a narrower RNE); genuine f64 guest sources only.
    F64ToF32Odd,
    /// `(u32 f16 bits) -> f32`, exact; `UnpackHalf2x16` under `NvObservation`.
    H2F,
    /// `(u32 f16 bits) -> f32`, bitwise under every contract: memory format decodes keep NaN payloads.
    HalfBitsToF32,
    /// `(u32 integer a, |a| <= den) -> f32`: `a / den`, correctly rounded.
    NormToF32 { den: u16, signed: bool },
    /// `(f32) -> u32 f16 bits`, round to nearest even (or toward zero).
    F2H { rtz: bool },
    /// `(u32 bits) -> u32` one-hot `v_cmp_class` bit of an f32.
    Class32,
    /// `(u32 bits) -> u32` one-hot class bit of an f16.
    Class16,
    Rcp32,
    Rsq32,
    Sqrt32,
    /// `(f32) -> f32` `v_log_f32` by a host-independent polynomial (v1 `log2_f32_accurate`).
    Log2_32,
    /// `(f32 turns) -> f32` `v_sin_f32`/`v_cos_f32` by quadrant folding and polynomials (v1 `trig_turns`).
    Trig32 { cos: bool },
    /// `v_mul_legacy_f32` over f32 bits: zero override, NaN priority, flush, OMOD, clamp.
    LegacyMul(FpSite),
    /// `v_mad_legacy_f32` / `v_mac_legacy_f32` over f32 bits; fused for `v_fma_legacy_f32`.
    LegacyMad(FpSite, bool),
    /// An emulated f16 op over carried bits, with F82 NaN repair.
    Half(FpOp, FpSite),
    /// `v_fma_mix*` over raw register words (`Lo16`/`Hi16` sources) and f32 bits, rounded once to the destination.
    FmaMix(MixSel, FpSite),
    /// `v_dot2_f32_f16`: `(a.lo, a.hi, b.lo, b.hi f16 bits, acc f32 bits) -> f32 bits`; the bool flushes the f16 inputs.
    Dot2(FpSite, bool),
    /// `image_bvh*_intersect_ray` on one node: `(u64 base, u32 sort, u64 node pointer, f32 extent, vec3 origin, dir, inv dir) -> uvec4`.
    Bvh,
    Int(IntOp),
    Pack(CvtOp),
    /// `v_cube*_f32` over f32 bits; the bool flushes denormal operands before face selection.
    Cube(FpOp, bool),
}

impl HelperKey {
    /// Under `NvObservation` the body is a few ops, emitted at the use site instead of an `OpFunctionCall`.
    pub fn inlines_relaxed(self) -> bool {
        matches!(self, HelperKey::Ftz32 | HelperKey::Ftz32F)
    }
}

#[derive(Default)]
pub(super) struct Helpers {
    map: FxMap<HelperKey, (u32, u32)>,
    building: FxSet<HelperKey>,
    bodies: Vec<u32>,
    control_word: FxMap<HelperKey, usize>,
    calls: FxMap<HelperKey, u32>,
}

impl Helpers {
    pub fn note_call(&mut self, key: HelperKey) {
        *self.calls.entry(key).or_default() += 1;
    }
    pub fn finish(&mut self, _s: &mut super::types::Spv) -> R<Vec<u32>> {
        if !self.building.is_empty() {
            return Err(no("helper left open"));
        }
        if self.calls.get(&HelperKey::Bvh).copied().unwrap_or(0) >= BVH_DONT_INLINE_CALLS
            && let Some(&at) = self.control_word.get(&HelperKey::Bvh)
        {
            self.bodies[at] = FUNCTION_CONTROL_DONT_INLINE;
        }
        Ok(std::mem::take(&mut self.bodies))
    }
    #[cfg(test)]
    pub fn count(&self) -> usize {
        self.map.len()
    }
    #[cfg(test)]
    pub fn map_has(&self, key: HelperKey) -> bool {
        self.map.contains_key(&key)
    }
    #[cfg(test)]
    pub fn keys(&self) -> FxSet<HelperKey> {
        self.map.keys().copied().collect()
    }
    #[cfg(test)]
    pub fn bodies(&self) -> &[u32] {
        &self.bodies
    }
}

/// f32 field constants.
pub(super) const SIGN: u32 = 0x8000_0000;
pub(super) const EXP: u32 = 0x7f80_0000;
pub(super) const QUIET: u32 = 0x0040_0000;
/// GFX1036 silicon: the NaN a legacy multiply generates (`Inf - Inf`) is negative.
pub(super) const LEGACY_DEFAULT_NAN: u32 = SIGN | EXP | QUIET;

impl Ctx<'_> {
    /// The helper's function id and return type, building its body on first use.
    pub(super) fn helper(&mut self, key: HelperKey) -> R<(u32, u32)> {
        if self.helpers.building.contains(&key) {
            return Err(no("recursive helper"));
        }
        if let Some(&e) = self.helpers.map.get(&key) {
            return Ok(e);
        }
        let (ret, params) = self.signature(key)?;
        let fty = self.s.ty(TypeKey::Function(ret, params.clone()));
        let fid = self.s.id();
        self.helpers.map.insert(key, (fid, ret));
        self.helpers.building.insert(key);
        let saved = std::mem::take(&mut self.f);
        self.f.own_rounding = self.own_rounding.everywhere();
        self.f.raw(op::FUNCTION, &[ret, fid, 0, fty]);
        let ps: Vec<u32> = params
            .iter()
            .map(|&t| self.o(op::FUNCTION_PARAMETER, t, &[]))
            .collect();
        let label = self.s.id();
        self.f.label(label);
        let result = self.helper_body(key, &ps);
        let mut body = std::mem::replace(&mut self.f, saved);
        let r = result?;
        body.raw(op::RETURN_VALUE, &[r]);
        body.raw(op::FUNCTION_END, &[]);
        body.flush_contraction(&mut self.s);
        let control_at = self.helpers.bodies.len() + 3;
        self.helpers.bodies.extend(body.words);
        self.helpers.control_word.insert(key, control_at);
        self.helpers.building.remove(&key);
        Ok((fid, ret))
    }

    fn signature(&mut self, key: HelperKey) -> R<(u32, Vec<u32>)> {
        // f64 is declared per helper: the type alone requires `Float64` (VUID-08740).
        let (f, u) = (self.s.f32(), self.s.u32());
        Ok(match key {
            HelperKey::Ftz32 => (u, vec![u]),
            HelperKey::Ftz32F => (f, vec![f]),
            HelperKey::Rcp32 | HelperKey::Rsq32 | HelperKey::Sqrt32 | HelperKey::Log2_32 | HelperKey::Trig32 { .. } => {
                (f, vec![f])
            }
            HelperKey::F64ToF32 | HelperKey::F64ToF32Odd => (u, vec![self.s.f64()]),
            HelperKey::H2F | HelperKey::HalfBitsToF32 | HelperKey::NormToF32 { .. } => (f, vec![u]),
            HelperKey::F2H { .. } => (u, vec![f]),
            HelperKey::Class32 | HelperKey::Class16 => (u, vec![u]),
            HelperKey::LegacyMul(_) => (f, vec![f, f]),
            HelperKey::LegacyMad(..) => (f, vec![f, f, f]),
            HelperKey::Half(fop, _) => {
                let n = half_arity(fop).ok_or_else(|| no("16-bit float op not lowered"))?;
                (u, vec![u; n])
            }
            HelperKey::FmaMix(..) => (u, vec![u; 3]),
            HelperKey::Dot2(..) => (u, vec![u; 5]),
            HelperKey::Bvh => {
                let (u64t, v3, u4) = (self.s.ty(TypeKey::Int(64, false)), self.s.vec(f, 3), self.s.uvec(4));
                (u4, vec![u64t, u, u64t, f, v3, v3, v3])
            }
            HelperKey::Int(_) => (u, vec![u; 3]),
            HelperKey::Pack(c) => match c {
                CvtOp::PackRtz | CvtOp::PackNorm { .. } => (u, vec![f, f]),
                CvtOp::PackInt { .. } => (u, vec![u, u]),
                CvtOp::PackU8 => (u, vec![f, u, u]),
                _ => return Err(no("pack conversion")),
            },
            HelperKey::Cube(..) => (u, vec![u; 3]),
        })
    }

    /// An interned helper body is being built: per-site facts must not shape it.
    pub(super) fn in_helper_body(&self) -> bool {
        !self.helpers.building.is_empty()
    }

    pub(super) fn helper_body(&mut self, key: HelperKey, p: &[u32]) -> R<u32> {
        match key {
            HelperKey::Ftz32 => Ok(self.ftz_bits(p[0])),
            HelperKey::Ftz32F => {
                let (u, f) = (self.s.u32(), self.s.f32());
                let b = self.bitcast(u, p[0]);
                let r = self.ftz_bits(b);
                Ok(self.bitcast(f, r))
            }
            HelperKey::F64ToF32 => self.f64_to_f32(p[0], false),
            HelperKey::F64ToF32Odd => self.f64_to_f32(p[0], true),
            HelperKey::H2F => self.h2f(p[0]),
            HelperKey::HalfBitsToF32 => Ok(self.h2f_bits(p[0])),
            HelperKey::NormToF32 { den, signed } => Ok(self.norm_to_f32(p[0], den, signed)),
            HelperKey::F2H { rtz } => self.f2h(p[0], rtz),
            HelperKey::Class32 => self.class(p[0], 8, 23),
            HelperKey::Class16 => self.class(p[0], 5, 10),
            HelperKey::Rcp32 => {
                let f = self.s.f32();
                let one = self.s.fc(1.0);
                let q = self.bin(op::F_DIV, f, one, p[0]);
                let nx = self.o(op::F_NEGATE, f, &[p[0]]);
                let e = self.g(glsl::FMA, f, &[nx, q, one]);
                let q2 = self.g(glsl::FMA, f, &[q, e, q]);
                let special = self.special(q);
                Ok(self.sel(f, special, q, q2))
            }
            HelperKey::Sqrt32 => {
                let f = self.s.f32();
                let s = self.g(glsl::SQRT, f, &[p[0]]);
                let ns = self.o(op::F_NEGATE, f, &[s]);
                let r = self.g(glsl::FMA, f, &[ns, s, p[0]]);
                let half = self.s.fc(0.5);
                let h = self.bin(op::F_DIV, f, half, s);
                let s2 = self.g(glsl::FMA, f, &[r, h, s]);
                let special = self.special(s);
                Ok(self.sel(f, special, s, s2))
            }
            HelperKey::Rsq32 => {
                let f = self.s.f32();
                let y = self.g(glsl::INVERSE_SQRT, f, &[p[0]]);
                let t = self.bin(op::F_MUL, f, p[0], y);
                let nt = self.o(op::F_NEGATE, f, &[t]);
                let one = self.s.fc(1.0);
                let e = self.g(glsl::FMA, f, &[nt, y, one]);
                let half = self.s.fc(0.5);
                let hy = self.bin(op::F_MUL, f, y, half);
                let y2 = self.g(glsl::FMA, f, &[hy, e, y]);
                let special = self.special(y);
                Ok(self.sel(f, special, y, y2))
            }
            HelperKey::Log2_32 => Ok(self.log2_poly(p[0])),
            HelperKey::Trig32 { cos } => Ok(self.trig_turns(p[0], cos)),
            HelperKey::LegacyMul(site) => self.legacy(site, p, None),
            HelperKey::LegacyMad(site, fused) => self.legacy(site, p, Some(fused)),
            HelperKey::Half(fop, site) => self.half(fop, site, p),
            HelperKey::FmaMix(sel, site) => self.fma_mix(sel, site, p),
            HelperKey::Dot2(site, flush_half) => self.dot2_body(site, flush_half, p),
            HelperKey::Bvh => self.bvh_node(p),
            HelperKey::Int(iop) => self.int_helper(iop, p),
            HelperKey::Pack(c) => self.pack(c, p),
            HelperKey::Cube(fop, flush) => self.cube(fop, flush, p),
        }
    }

    fn fbits(&mut self, b: u32) -> u32 {
        self.s.fc(f32::from_bits(b))
    }

    /// Horner evaluation `c[n-1]*s^(n-1) + ... + c[0]` with fused steps.
    fn horner(&mut self, coeffs: &[u32], s: u32) -> u32 {
        let f = self.s.f32();
        let mut poly = self.fbits(coeffs[coeffs.len() - 1]);
        for &c in coeffs[..coeffs.len() - 1].iter().rev() {
            let k = self.fbits(c);
            poly = self.g(glsl::FMA, f, &[poly, s, k]);
        }
        poly
    }

    /// `log2(x)`: mantissa folded about sqrt(2), a degree-10 polynomial, and GFX1036's specials (`-0`/`+0` -> -inf, negative -> `0xffc00000`).
    fn log2_poly(&mut self, x: u32) -> u32 {
        const COEFFS: [u32; 9] = [
            0xbf38_aa3b, 0x3ef6_384d, 0xbeb8_abb5, 0x3e93_bdb8, 0xbe75_a0f3, 0x3e51_d9e4, 0xbe41_ef9c, 0x3e3b_f45e,
            0xbde2_ba7b,
        ];
        let (f, u) = (self.s.f32(), self.s.u32());
        let xb = self.bitcast(u, x);
        let (fm, k23, kff, k127) = (self.uc(0x007f_ffff), self.uc(23), self.uc(0xff), self.uc(127));
        // A denormal `m * 2^-149` is read as the exact normal `float(m)`, 149 octaves up.
        let (em, zero_u) = (self.uc(EXP), self.uc(0));
        let xe = self.uop(op::BITWISE_AND, xb, em);
        let den = self.icmp(op::I_EQUAL, xe, zero_u);
        let dm = self.uop(op::BITWISE_AND, xb, fm);
        let dmf = self.o(op::CONVERT_U_TO_F, f, &[dm]);
        let dmb = self.bitcast(u, dmf);
        let nb = self.sel(u, den, dmb, xb);
        let frac = self.uop(op::BITWISE_AND, nb, fm);
        let e = self.uop(op::SHIFT_RIGHT_LOGICAL, nb, k23);
        let e = self.uop(op::BITWISE_AND, e, kff);
        let k276 = self.uc(127 + 149);
        let bias = self.sel(u, den, k276, k127);
        let e = self.uop(op::I_SUB, e, bias);
        let s2 = self.uc(0x0035_04f3);
        let hi = self.icmp(op::U_GREATER_THAN_EQUAL, frac, s2);
        let (h, o) = (self.uc(0x3f00_0000), self.uc(0x3f80_0000));
        let (mh, ml) = (self.uop(op::BITWISE_OR, h, frac), self.uop(op::BITWISE_OR, o, frac));
        let m = self.sel(u, hi, mh, ml);
        let m = self.bitcast(f, m);
        let one_u = self.uc(1);
        let e1 = self.uop(op::I_ADD, e, one_u);
        let e = self.sel(u, hi, e1, e);
        let one = self.s.fc(1.0);
        let t = self.bin(op::F_SUB, f, m, one);
        let poly = self.horner(&COEFFS, t);
        let (ih, il) = (self.fbits(0x3fb8_aa3b), self.fbits(0x32a5_7060));
        let t2 = self.bin(op::F_MUL, f, t, t);
        let tl = self.bin(op::F_MUL, f, t, il);
        let lo = self.g(glsl::FMA, f, &[t2, poly, tl]);
        let lm = self.g(glsl::FMA, f, &[ih, t, lo]);
        let i = self.s.i32();
        let ei = self.bitcast(i, e);
        let ef = self.o(op::CONVERT_S_TO_F, f, &[ei]);
        let r = self.bin(op::F_ADD, f, ef, lm);
        let (am, zero, inf) = (self.uc(0x7fff_ffff), self.uc(0), self.uc(0x7f80_0000));
        let mag = self.uop(op::BITWISE_AND, xb, am);
        let pinf = self.icmp(op::I_EQUAL, xb, inf);
        let sm = self.uc(SIGN);
        let neg = self.icmp(op::U_GREATER_THAN_EQUAL, xb, sm);
        let is_zero = self.icmp(op::I_EQUAL, mag, zero);
        let nan = self.icmp(op::U_GREATER_THAN, mag, inf);
        let (pi, ni, nq) = (self.fbits(0x7f80_0000), self.fbits(0xff80_0000), self.fbits(0xffc0_0000));
        // The only exact zero, pinned: the polynomial's zero sign follows the host rounding mode.
        let (k1, pz) = (self.uc(0x3f80_0000), self.s.fc(0.0));
        let unit = self.icmp(op::I_EQUAL, xb, k1);
        let r = self.sel(f, unit, pz, r);
        let r = self.sel(f, pinf, pi, r);
        let r = self.sel(f, neg, nq, r);
        let r = self.sel(f, is_zero, ni, r);
        self.sel(f, nan, x, r)
    }

    /// `sin(2*pi*x)` (or cos) with exact zeros at half and quarter turns; infinities give `0xffc00000`, NaNs pass.
    fn trig_turns(&mut self, x: u32, cos: bool) -> u32 {
        let (f, u, bt) = (self.s.f32(), self.s.u32(), self.s.bool());
        let xb = self.bitcast(u, x);
        let (am, zero_u, inf, big_t) = (self.uc(0x7fff_ffff), self.uc(0), self.uc(0x7f80_0000), self.uc(0x4b00_0000));
        let mag = self.uop(op::BITWISE_AND, xb, am);
        let is_zero = self.icmp(op::I_EQUAL, mag, zero_u);
        let big = self.icmp(op::U_GREATER_THAN_EQUAL, mag, big_t);
        let is_inf = self.icmp(op::I_EQUAL, mag, inf);
        let nan = self.icmp(op::U_GREATER_THAN, mag, inf);
        let zero = self.s.fc(0.0);
        let whole = self.g(glsl::ROUND_EVEN, f, &[x]);
        let part = self.bin(op::F_SUB, f, x, whole);
        let part = self.sel(f, big, zero, part);
        let pb = self.bitcast(u, part);
        let ab = self.uop(op::BITWISE_AND, pb, am);
        let ap = self.bitcast(f, ab);
        let (qtr, half) = (self.s.fc(0.25), self.s.fc(0.5));
        let r = if !cos {
            let (nqtr, nhalf) = (self.s.fc(-0.25), self.s.fc(-0.5));
            let gt = self.bin(op::F_ORD_GREATER_THAN, bt, part, qtr);
            let lt = self.bin(op::F_ORD_LESS_THAN, bt, part, nqtr);
            let qh = self.bin(op::F_SUB, f, half, part);
            let ql = self.bin(op::F_SUB, f, nhalf, part);
            let q = self.sel(f, lt, ql, part);
            let q = self.sel(f, gt, qh, q);
            let r = self.sin_turns_poly(q);
            let at_half = self.bin(op::F_ORD_EQUAL, bt, ap, half);
            let r = self.sel(f, at_half, zero, r);
            self.sel(f, is_zero, x, r)
        } else {
            const COS: [u32; 5] = [0xc19d_e9e6, 0x4281_e0f7, 0xc2aa_e925, 0x4270_b756, 0xc1c9_becc];
            let neg = self.bin(op::F_ORD_GREATER_THAN, bt, ap, qtr);
            let folded = self.bin(op::F_SUB, f, half, ap);
            let q = self.sel(f, neg, folded, ap);
            let eighth = self.s.fc(0.125);
            let use_sin = self.bin(op::F_ORD_GREATER_THAN, bt, q, eighth);
            let t = self.bin(op::F_SUB, f, qtr, q);
            let sv = self.sin_turns_poly(t);
            let s = self.bin(op::F_MUL, f, q, q);
            let poly = self.horner(&COS, s);
            let one = self.s.fc(1.0);
            let cv = self.g(glsl::FMA, f, &[s, poly, one]);
            let m = self.sel(f, use_sin, sv, cv);
            let at_qtr = self.bin(op::F_ORD_EQUAL, bt, ap, qtr);
            let m = self.sel(f, at_qtr, zero, m);
            let mb = self.bitcast(u, m);
            let nz = self.icmp(op::I_NOT_EQUAL, mb, zero_u);
            let flip = self.band(neg, nz);
            let sm = self.uc(SIGN);
            let fl = self.uop(op::BITWISE_XOR, mb, sm);
            let rb = self.sel(u, flip, fl, mb);
            let r = self.bitcast(f, rb);
            self.sel(f, is_zero, one, r)
        };
        let nq = self.fbits(0xffc0_0000);
        let r = self.sel(f, is_inf, nq, r);
        self.sel(f, nan, x, r)
    }

    /// `sin(2*pi*q)` for `|q| <= 0.25`, with a split `2*pi` for the linear term.
    fn sin_turns_poly(&mut self, q: u32) -> u32 {
        const COEFFS: [u32; 5] = [0xc225_5de7, 0x42a3_35e3, 0xc299_690a, 0x4228_1b82, 0xc168_2500];
        let f = self.s.f32();
        let s = self.bin(op::F_MUL, f, q, q);
        let poly = self.horner(&COEFFS, s);
        let (th, tl) = (self.fbits(0x40c9_0fdb), self.fbits(0xb43b_bd2e));
        let qs = self.bin(op::F_MUL, f, q, s);
        let ql = self.bin(op::F_MUL, f, q, tl);
        let lo = self.g(glsl::FMA, f, &[qs, poly, ql]);
        self.g(glsl::FMA, f, &[q, th, lo])
    }

    /// NaN, infinity or zero: the cases a Newton step must not touch; `NvObservation` lets a NaN through the step (only its payload changes).
    fn special(&mut self, x: u32) -> u32 {
        let bt = self.s.bool();
        if self.relaxed() {
            let inf = self.o(op::IS_INF, bt, &[x]);
            let z = self.s.fc(0.0);
            let zero = self.bin(op::F_ORD_EQUAL, bt, x, z);
            return self.bor(inf, zero);
        }
        let nan = self.o(op::IS_NAN, bt, &[x]);
        let inf = self.o(op::IS_INF, bt, &[x]);
        let z = self.s.fc(0.0);
        let zero = self.bin(op::F_ORD_EQUAL, bt, x, z);
        let a = self.bor(nan, inf);
        self.bor(a, zero)
    }
}

fn half_arity(fop: FpOp) -> Option<usize> {
    Some(match fop {
        FpOp::Add
        | FpOp::Sub
        | FpOp::Mul
        | FpOp::Min
        | FpOp::Max
        | FpOp::Cmp(_)
        | FpOp::Class
        | FpOp::Ldexp => 2,
        FpOp::Mad | FpOp::Fma | FpOp::Min3 | FpOp::Max3 | FpOp::Med3 => 3,
        FpOp::Floor
        | FpOp::Ceil
        | FpOp::Trunc
        | FpOp::RoundEven
        | FpOp::Fract
        | FpOp::Rcp
        | FpOp::RcpIflag
        | FpOp::Rsq
        | FpOp::Sqrt
        | FpOp::Exp2
        | FpOp::Log2
        | FpOp::Sin
        | FpOp::Cos
        | FpOp::FrexpMant
        | FpOp::FrexpExp => 1,
        _ => return None,
    })
}
