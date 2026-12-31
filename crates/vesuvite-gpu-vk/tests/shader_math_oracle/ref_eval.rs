//! Independent GFX10 (RDNA2) reference evaluator: decodes the raw instruction words and runs them on 64-lane software waves.

pub const MNEMONICS: &[&str] = &[
    "s_mov_b32",
    "s_mov_b64",
    "s_not_b32",
    "s_bcnt1_i32_b32",
    "s_bcnt1_i32_b64",
    "s_ff1_i32_b64",
    "s_flbit_i32_b64",
    "s_and_saveexec_b64",
    "s_or_saveexec_b64",
    "s_add_u32",
    "s_sub_u32",
    "s_addc_u32",
    "s_max_u32",
    "s_cselect_b32",
    "s_and_b32",
    "s_or_b32",
    "s_xor_b32",
    "s_and_b64",
    "s_or_b64",
    "s_andn2_b64",
    "s_lshl_b32",
    "s_lshr_b32",
    "s_mul_i32",
    "s_cmp_eq_u32",
    "s_cmp_lg_u32",
    "s_cmp_gt_u32",
    "s_cmp_ge_u32",
    "s_cmp_lt_u32",
    "s_cmp_le_u32",
    "s_nop",
    "s_waitcnt",
    "s_endpgm",
    "s_branch",
    "s_cbranch_scc0",
    "s_cbranch_scc1",
    "s_cbranch_vccz",
    "s_cbranch_vccnz",
    "s_cbranch_execz",
    "s_cbranch_execnz",
    "s_barrier",
    "v_mov_b32",
    "v_readfirstlane_b32",
    "v_cndmask_b32",
    "v_max_u32",
    "v_lshrrev_b32",
    "v_lshlrev_b32",
    "v_and_b32",
    "v_or_b32",
    "v_xor_b32",
    "v_add_nc_u32",
    "v_sub_nc_u32",
    "v_cmp_lt_u32",
    "v_cmp_eq_u32",
    "v_cmp_le_u32",
    "v_cmp_gt_u32",
    "v_cmp_ne_u32",
    "v_cmp_ge_u32",
    "v_mad_u32_u24",
    "v_readlane_b32",
    "v_writelane_b32",
    "v_mbcnt_lo_u32_b32",
    "v_mbcnt_hi_u32_b32",
    "v_permlane16_b32",
    "v_permlanex16_b32",
    "ds_add_u32",
    "ds_write_b32",
    "ds_add_rtn_u32",
    "ds_swizzle_b32",
    "ds_read_b32",
    "ds_bpermute_b32",
    "global_load_dword",
    "global_store_dword",
    "buffer_load_dword",
    "s_load_dword",
    "s_load_dwordx2",
    "s_load_dwordx4",
    "s_buffer_load_dword",
    "s_buffer_load_dwordx2",
    "s_subb_u32",
    "s_xor_b64",
    "s_ashr_i32",
    "s_bfm_b32",
    "s_bfe_u32",
    "s_bfe_i32",
    "s_wqm_b64",
    "s_andn2_saveexec_b64",
    "v_not_b32",
    "v_bfrev_b32",
    "v_ffbh_u32",
    "v_ffbl_b32",
    "v_ffbh_i32",
    "v_cvt_f32_i32",
    "v_cvt_f32_u32",
    "v_cvt_u32_f32",
    "v_cvt_i32_f32",
    "v_cvt_f16_f32",
    "v_cvt_f32_f16",
    "v_fract_f32",
    "v_trunc_f32",
    "v_ceil_f32",
    "v_rndne_f32",
    "v_floor_f32",
    "v_min_i32",
    "v_max_i32",
    "v_min_u32",
    "v_ashrrev_i32",
    "v_subrev_nc_u32",
    "v_add_co_ci_u32",
    "v_sub_co_ci_u32",
    "v_subrev_co_ci_u32",
    "v_add_f32",
    "v_sub_f32",
    "v_subrev_f32",
    "v_mul_f32",
    "v_min_f32",
    "v_max_f32",
    "v_cvt_pkrtz_f16_f32",
    "v_add_f16",
    "v_sub_f16",
    "v_subrev_f16",
    "v_mul_f16",
    "v_max_f16",
    "v_min_f16",
    "v_cmpx_lt_u32",
    "v_cmpx_eq_u32",
    "v_cmpx_gt_u32",
    "v_cmpx_ge_u32",
    "v_cmp_lt_f32",
    "v_cmp_eq_f32",
    "v_cmp_le_f32",
    "v_cmp_gt_f32",
    "v_cmp_o_f32",
    "v_cmp_u_f32",
    "v_cmp_class_f32",
    "v_cmp_class_f16",
    "v_add_co_u32",
    "v_sub_co_u32",
    "v_subrev_co_u32",
    "v_bfe_u32",
    "v_bfe_i32",
    "v_bfi_b32",
    "v_bfm_b32",
    "v_bcnt_u32_b32",
    "v_alignbit_b32",
    "v_alignbyte_b32",
    "v_lshlrev_b64",
    "v_lshrrev_b64",
    "v_ashrrev_i64",
    "v_fma_f32",
    "v_min3_f32",
    "v_max3_f32",
    "v_med3_f32",
    "v_pack_b32_f16",
    "v_fma_f16",
    "ds_sub_rtn_u32",
    "ds_min_rtn_i32",
    "ds_max_rtn_i32",
    "ds_min_rtn_u32",
    "ds_max_rtn_u32",
    "ds_and_rtn_b32",
    "ds_or_rtn_b32",
    "ds_xor_rtn_b32",
    "ds_wrxchg_rtn_b32",
    "ds_cmpst_rtn_b32",
    "buffer_store_dword",
    "buffer_atomic_add",
    "buffer_atomic_umax",
    "buffer_atomic_swap",
    "buffer_atomic_cmpswap",
    "buffer_atomic_sub",
    "buffer_atomic_smin",
    "buffer_atomic_umin",
    "buffer_atomic_smax",
    "buffer_atomic_and",
    "buffer_atomic_or",
    "buffer_atomic_xor",
    "buffer_load_ubyte",
    "buffer_store_byte",
    "buffer_load_dwordx2",
    "buffer_load_dwordx4",
    "buffer_store_dwordx2",
    "buffer_store_dwordx4",
    "tbuffer_load_format_x",
    "tbuffer_load_format_xy",
    "tbuffer_load_format_xyzw",
    "tbuffer_store_format_x",
    "tbuffer_store_format_xy",
    "tbuffer_store_format_xyzw",
];

use super::asm::VIEW_DWORD3_OOB3;

const LEGACY_VIEW_DWORD3: u32 = 0x0002_7fac;
const INLINE_F32: [u32; 8] = [0x3f00_0000, 0xbf00_0000, 0x3f80_0000, 0xbf80_0000, 0x4000_0000, 0xc000_0000, 0x4080_0000, 0xc080_0000];
const INLINE_F16: [u16; 8] = [0x3800, 0xb800, 0x3c00, 0xbc00, 0x4000, 0xc000, 0x4400, 0xc400];

const LANES: usize = 64;
const SGPRS: usize = 128;
const VGPRS: usize = 256;
const STEP_LIMIT: usize = 4_000_000;
const VCC: usize = 106;
const M0: usize = 124;
const NULL: usize = 125;
const EXEC: usize = 126;

#[derive(Clone, Debug)]
pub struct Launch {
    pub threads: u32,
    pub user_sgprs: Vec<u32>,
    pub lds_bytes: u32,
    pub base: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Fault {
    Decode { pc: usize, word: u32, what: String },
    GrayZone { pc: usize, what: String },
    Memory { pc: usize, addr: u64 },
    Hang,
}

type R<T> = Result<T, Fault>;

struct Wave {
    s: [u32; SGPRS],
    scc: bool,
    v: Vec<[u32; LANES]>,
    pc: usize,
    done: bool,
    at_barrier: bool,
}

impl Wave {
    fn new(index: u32, user: &[u32]) -> Self {
        let mut w = Wave {
            s: std::array::from_fn(|i| 0x5bad_0000 | i as u32),
            scc: false,
            v: (0..VGPRS).map(|r| [0xbad0_0000 | r as u32; LANES]).collect(),
            pc: 0,
            done: false,
            at_barrier: false,
        };
        w.s[..user.len()].copy_from_slice(user);
        w.s[EXEC] = u32::MAX;
        w.s[EXEC + 1] = u32::MAX;
        w.s[VCC] = 0;
        w.s[VCC + 1] = 0;
        w.s[M0] = u32::MAX;
        for lane in 0..LANES {
            w.v[0][lane] = index * LANES as u32 + lane as u32;
        }
        w
    }

    fn exec(&self) -> u64 {
        u64::from(self.s[EXEC]) | (u64::from(self.s[EXEC + 1]) << 32)
    }

    fn vcc(&self) -> u64 {
        u64::from(self.s[VCC]) | (u64::from(self.s[VCC + 1]) << 32)
    }

    fn on(&self, lane: usize) -> bool {
        self.exec() >> lane & 1 == 1
    }

    fn set_s(&mut self, code: u32, x: u32) {
        let c = code as usize;
        if c != NULL {
            assert!(c < SGPRS, "scalar destination {code}");
            self.s[c] = x;
        }
    }

    fn set_s64(&mut self, code: u32, x: u64) {
        if code as usize == NULL {
            return;
        }
        self.set_s(code, x as u32);
        self.set_s(code + 1, (x >> 32) as u32);
    }
}

struct Group<'a> {
    code: &'a [u32],
    lds: Vec<u8>,
    mem: &'a mut [u8],
    base: u64,
}

struct Ops<'c> {
    code: &'c [u32],
    pc: usize,
    len: usize,
}

impl Ops<'_> {
    fn word(&self, i: usize) -> R<u32> {
        self.code.get(self.pc + i).copied().ok_or(Fault::Decode { pc: self.pc, word: 0, what: "truncated instruction".into() })
    }

    fn literal(&mut self) -> R<u32> {
        let w = self.word(self.len)?;
        self.len += 1;
        Ok(w)
    }
}

fn inline_const(code: u32) -> Option<u64> {
    match code {
        128..=192 => Some(u64::from(code - 128)),
        193..=208 => Some((-(i64::from(code) - 192)) as u64),
        240..=247 => Some(u64::from(INLINE_F32[code as usize - 240])),
        _ => None,
    }
}

fn inline_const_f16(code: u32) -> Option<u16> {
    match code {
        128 => Some(0),
        129..=192 => Some((code - 128) as u16),
        193..=208 => Some((-(code as i32 - 192)) as i16 as u16),
        240..=247 => Some(INLINE_F16[code as usize - 240]),
        _ => None,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Ty {
    Int,
    F32,
    F16,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Fl {
    Add,
    Sub,
    Subrev,
    Mul,
    Min,
    Max,
    Fma,
    Min3,
    Max3,
    Med3,
    Fract,
    Trunc,
    Ceil,
    Rndne,
    Floor,
    CvtF32I32,
    CvtF32U32,
    CvtU32F32,
    CvtI32F32,
    CvtF16F32,
    CvtF32F16,
    CvtPkrtz,
    Pack,
}

#[derive(Clone, Copy)]
struct Spec {
    op: Fl,
    n: usize,
    src: [Ty; 3],
    dst: Ty,
}

#[derive(Clone, Copy, Default)]
struct Mods {
    abs: u32,
    neg: u32,
    omod: u32,
    clamp: bool,
    opsel: u32,
}

fn fl_spec(opc: u32) -> Option<Spec> {
    use Fl::*;
    let uni = |op: Fl, n: usize, t: Ty| Spec { op, n, src: [t; 3], dst: t };
    let cvt = |op: Fl, from: Ty, to: Ty| Spec { op, n: 1, src: [from; 3], dst: to };
    Some(match opc {
        0x103 => uni(Add, 2, Ty::F32),
        0x104 => uni(Sub, 2, Ty::F32),
        0x105 => uni(Subrev, 2, Ty::F32),
        0x108 => uni(Mul, 2, Ty::F32),
        0x10f => uni(Min, 2, Ty::F32),
        0x110 => uni(Max, 2, Ty::F32),
        0x12f => Spec { op: CvtPkrtz, n: 2, src: [Ty::F32; 3], dst: Ty::Int },
        0x132 => uni(Add, 2, Ty::F16),
        0x133 => uni(Sub, 2, Ty::F16),
        0x134 => uni(Subrev, 2, Ty::F16),
        0x135 => uni(Mul, 2, Ty::F16),
        0x139 => uni(Max, 2, Ty::F16),
        0x13a => uni(Min, 2, Ty::F16),
        0x14b => uni(Fma, 3, Ty::F32),
        0x151 => uni(Min3, 3, Ty::F32),
        0x154 => uni(Max3, 3, Ty::F32),
        0x157 => uni(Med3, 3, Ty::F32),
        0x185 => cvt(CvtF32I32, Ty::Int, Ty::F32),
        0x186 => cvt(CvtF32U32, Ty::Int, Ty::F32),
        0x187 => cvt(CvtU32F32, Ty::F32, Ty::Int),
        0x188 => cvt(CvtI32F32, Ty::F32, Ty::Int),
        0x18a => cvt(CvtF16F32, Ty::F32, Ty::F16),
        0x18b => cvt(CvtF32F16, Ty::F16, Ty::F32),
        0x1a0 => cvt(Fract, Ty::F32, Ty::F32),
        0x1a1 => cvt(Trunc, Ty::F32, Ty::F32),
        0x1a2 => cvt(Ceil, Ty::F32, Ty::F32),
        0x1a3 => cvt(Rndne, Ty::F32, Ty::F32),
        0x1a4 => cvt(Floor, Ty::F32, Ty::F32),
        0x311 => Spec { op: Pack, n: 2, src: [Ty::F16; 3], dst: Ty::Int },
        0x34b => uni(Fma, 3, Ty::F16),
        _ => return None,
    })
}

fn in_mod(x: u32, abs: bool, neg: bool, sign: u32) -> u32 {
    let x = if abs { x & !sign } else { x };
    if neg { x ^ sign } else { x }
}

fn min_num(a: f64, b: f64) -> f64 {
    if a.is_nan() {
        return if b.is_nan() { f64::NAN } else { b };
    }
    if b.is_nan() {
        return a;
    }
    if a == b {
        return if a.is_sign_negative() { a } else { b };
    }
    if a < b { a } else { b }
}

fn max_num(a: f64, b: f64) -> f64 {
    if a.is_nan() {
        return if b.is_nan() { f64::NAN } else { b };
    }
    if b.is_nan() {
        return a;
    }
    if a == b {
        return if a.is_sign_negative() { b } else { a };
    }
    if a > b { a } else { b }
}

fn med3(a: f64, b: f64, c: f64) -> f64 {
    if a.is_nan() || b.is_nan() || c.is_nan() {
        return min_num(min_num(a, b), c);
    }
    max_num(min_num(a, b), min_num(max_num(a, b), c))
}

fn out_mod32(r: f32, m: &Mods) -> f32 {
    let r = match m.omod {
        1 => r * 2.0,
        2 => r * 4.0,
        3 => r * 0.5,
        _ => r,
    };
    if !m.clamp {
        r
    } else if r.is_nan() || r.is_sign_negative() {
        0.0
    } else if r > 1.0 {
        1.0
    } else {
        r
    }
}

/// f16 output modifiers: MODE keeps f16 output denormals on at entry, and RDNA2 then ignores OMOD.
fn out_mod16(r: f64, m: &Mods) -> f64 {
    if !m.clamp {
        r
    } else if r.is_nan() || r.is_sign_negative() {
        0.0
    } else if r > 1.0 {
        1.0
    } else {
        r
    }
}

pub fn f16_to_f64(h: u16) -> f64 {
    let sign = u64::from(h >> 15) << 63;
    let exp = u64::from((h >> 10) & 0x1f);
    let man = u64::from(h & 0x3ff);
    if exp == 0x1f {
        return f64::from_bits(sign | (0x7ff << 52) | (man << 42));
    }
    let mag = if exp == 0 { man as f64 * 2f64.powi(-24) } else { (1024 + man) as f64 * 2f64.powi(exp as i32 - 25) };
    f64::from_bits(sign | mag.to_bits())
}

fn f64_to_f16(x: f64, rtz: bool) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 48) & 0x8000) as u16;
    let exp = ((b >> 52) & 0x7ff) as i32;
    let man = b & ((1u64 << 52) - 1);
    let overflow = if rtz { 0x7bff } else { 0x7c00 };
    if exp == 0x7ff {
        return sign | 0x7c00 | if man == 0 { 0 } else { 0x200 | (man >> 42) as u16 };
    }
    if exp == 0 {
        return sign;
    }
    let e = exp - 1023;
    if e > 15 {
        return sign | overflow;
    }
    let sig = (1u64 << 52) | man;
    let shift = if e >= -14 { 42 } else { 28 - e };
    if shift > 62 {
        return sign;
    }
    let (kept, rem, half) = (sig >> shift, sig & ((1u64 << shift) - 1), 1u64 << (shift - 1));
    let up = !rtz && (rem > half || (rem == half && kept & 1 == 1));
    let m = kept + u64::from(up);
    let bits = if e >= -14 { (((e + 15) as u64) << 10) + (m - 0x400) } else { m };
    sign | if bits >= 0x7c00 { overflow } else { bits as u16 }
}

pub fn f64_to_f16_rne(x: f64) -> u16 {
    f64_to_f16(x, false)
}

fn class_bit(neg: bool, exp: u32, exp_max: u32, man: u32, quiet: u32) -> u32 {
    if exp == exp_max {
        return match (man == 0, neg) {
            (true, true) => 1 << 2,
            (true, false) => 1 << 9,
            (false, _) if man & quiet != 0 => 1 << 1,
            (false, _) => 1,
        };
    }
    if exp == 0 {
        return match (man == 0, neg) {
            (true, true) => 1 << 5,
            (true, false) => 1 << 6,
            (false, true) => 1 << 4,
            (false, false) => 1 << 7,
        };
    }
    if neg { 1 << 3 } else { 1 << 8 }
}

fn class_f32(x: u32) -> u32 {
    class_bit(x >> 31 != 0, (x >> 23) & 0xff, 0xff, x & 0x7f_ffff, 0x40_0000)
}

fn class_f16(x: u16) -> u32 {
    let x = u32::from(x);
    class_bit(x >> 15 != 0, (x >> 10) & 0x1f, 0x1f, x & 0x3ff, 0x200)
}

fn float_lane(sp: &Spec, m: &Mods, s: [u32; 3]) -> u32 {
    let a32 = |i: usize| f32::from_bits(in_mod(s[i], m.abs >> i & 1 != 0, m.neg >> i & 1 != 0, 0x8000_0000));
    let a16 = |i: usize| in_mod(s[i] & 0xffff, m.abs >> i & 1 != 0, m.neg >> i & 1 != 0, 0x8000);
    let h = |i: usize| f16_to_f64(a16(i) as u16);
    match sp.op {
        Fl::CvtU32F32 => return a32(0) as u32,
        Fl::CvtI32F32 => return a32(0) as i32 as u32,
        Fl::CvtPkrtz => return u32::from(f64_to_f16(f64::from(a32(0)), true)) | (u32::from(f64_to_f16(f64::from(a32(1)), true)) << 16),
        Fl::Pack => return a16(0) | (a16(1) << 16),
        _ => {}
    }
    if sp.dst == Ty::F32 {
        let f = |i: usize| f64::from(a32(i));
        let r: f32 = match sp.op {
            Fl::Add => a32(0) + a32(1),
            Fl::Sub => a32(0) - a32(1),
            Fl::Subrev => a32(1) - a32(0),
            Fl::Mul => a32(0) * a32(1),
            Fl::Min => min_num(f(0), f(1)) as f32,
            Fl::Max => max_num(f(0), f(1)) as f32,
            Fl::Fma => a32(0).mul_add(a32(1), a32(2)),
            Fl::Min3 => min_num(min_num(f(0), f(1)), f(2)) as f32,
            Fl::Max3 => max_num(max_num(f(0), f(1)), f(2)) as f32,
            Fl::Med3 => med3(f(0), f(1), f(2)) as f32,
            Fl::Fract => {
                let r = a32(0) - a32(0).floor();
                if r >= 1.0 { f32::from_bits(0x3f7f_ffff) } else { r }
            }
            Fl::Trunc => a32(0).trunc(),
            Fl::Ceil => a32(0).ceil(),
            Fl::Rndne => a32(0).round_ties_even(),
            Fl::Floor => a32(0).floor(),
            Fl::CvtF32I32 => s[0] as i32 as f32,
            Fl::CvtF32U32 => s[0] as f32,
            _ => h(0) as f32,
        };
        return out_mod32(r, m).to_bits();
    }
    let is_nan16 = |x: u16| x & 0x7c00 == 0x7c00 && x & 0x03ff != 0;
    let is_inf16 = |x: u16| x & 0x7fff == 0x7c00;
    let is_zero16 = |x: u16| x & 0x7fff == 0;
    if matches!(sp.op, Fl::Add | Fl::Sub | Fl::Subrev | Fl::Mul | Fl::Fma) {
        let (x, y, z) = (a16(0) as u16, a16(1) as u16, a16(2) as u16);
        let nan_or_inv = match sp.op {
            Fl::Add => {
                if is_nan16(x) {
                    Some(x)
                } else if is_nan16(y) {
                    Some(y)
                } else if is_inf16(x) && is_inf16(y) && ((x ^ y) & 0x8000) != 0 {
                    Some(0xfe00)
                } else {
                    None
                }
            }
            Fl::Sub => {
                let ny = y ^ 0x8000;
                if is_nan16(x) {
                    Some(x)
                } else if is_nan16(ny) {
                    Some(ny)
                } else if is_inf16(x) && is_inf16(ny) && ((x ^ ny) & 0x8000) != 0 {
                    Some(0xfe00)
                } else {
                    None
                }
            }
            Fl::Subrev => {
                let nx = x ^ 0x8000;
                if is_nan16(nx) {
                    Some(nx)
                } else if is_nan16(y) {
                    Some(y)
                } else if is_inf16(nx) && is_inf16(y) && ((nx ^ y) & 0x8000) != 0 {
                    Some(0xfe00)
                } else {
                    None
                }
            }
            Fl::Mul => {
                if is_nan16(x) {
                    Some(x)
                } else if is_nan16(y) {
                    Some(y)
                } else if (is_zero16(x) && is_inf16(y)) || (is_inf16(x) && is_zero16(y)) {
                    Some(0xfe00)
                } else {
                    None
                }
            }
            Fl::Fma => {
                let mul_inv = (is_zero16(x) && is_inf16(y)) || (is_inf16(x) && is_zero16(y));
                let prod_inf = (is_inf16(x) || is_inf16(y)) && !is_zero16(x) && !is_zero16(y);
                let prod_neg = ((x ^ y) & 0x8000) != 0;
                let add_inv = prod_inf && is_inf16(z) && (prod_neg != (z & 0x8000 != 0));
                if is_nan16(x) {
                    Some(x)
                } else if is_nan16(y) {
                    Some(y)
                } else if mul_inv {
                    Some(0xfe00)
                } else if is_nan16(z) {
                    Some(z)
                } else if add_inv {
                    Some(0xfe00)
                } else {
                    None
                }
            }
            _ => unreachable!(),
        };
        if let Some(bits) = nan_or_inv {
            return if m.clamp { 0 } else { u32::from(bits) };
        }
    } else if matches!(sp.op, Fl::Min | Fl::Max) {
        let (x, y) = (a16(0) as u16, a16(1) as u16);
        match (is_nan16(x), is_nan16(y)) {
            (true, true) => return if m.clamp { 0 } else { u32::from(x) },
            (true, false) => return u32::from(f64_to_f16(out_mod16(f16_to_f64(y), m), false)),
            (false, true) => return u32::from(f64_to_f16(out_mod16(f16_to_f64(x), m), false)),
            (false, false) => {}
        }
    } else {
        let x32 = in_mod(s[0], m.abs & 1 != 0, m.neg & 1 != 0, 0x8000_0000);
        if (x32 & 0x7fff_ffff) > 0x7f80_0000 {
            return if m.clamp { 0 } else { ((x32 >> 16) & 0x8000) | 0x7e00 | ((x32 >> 13) & 0x01ff) };
        }
    }
    let r: f64 = match sp.op {
        Fl::Add => h(0) + h(1),
        Fl::Sub => h(0) - h(1),
        Fl::Subrev => h(1) - h(0),
        Fl::Mul => h(0) * h(1),
        Fl::Min => min_num(h(0), h(1)),
        Fl::Max => max_num(h(0), h(1)),
        Fl::Fma => h(0).mul_add(h(1), h(2)),
        _ => f64::from(a32(0)),
    };
    u32::from(f64_to_f16(out_mod16(r, m), false))
}

fn put_float(w: &mut Wave, ty: Ty, dst: usize, lane: usize, out: u32, hi: bool) {
    let old = w.v[dst][lane];
    w.v[dst][lane] = match (ty, hi) {
        (Ty::F16, false) => (old & 0xffff_0000) | out,
        (Ty::F16, true) => (old & 0xffff) | (out << 16),
        _ => out,
    };
}

fn float_e32(w: &mut Wave, sp: &Spec, s: [[u32; LANES]; 3], dst: usize, enable: u64) {
    let m = Mods::default();
    for lane in 0..LANES {
        if w.on(lane) && enable >> lane & 1 == 1 {
            let out = float_lane(sp, &m, [s[0][lane], s[1][lane], s[2][lane]]);
            put_float(w, sp.dst, dst, lane, out, false);
        }
    }
}

fn carry_lanes(w: &mut Wave, kind: u32, vdst: usize, a: &[u32; LANES], b: &[u32; LANES], cin: u64, enable: u64) -> u64 {
    let mut out = 0u64;
    for lane in 0..LANES {
        if !(w.on(lane) && enable >> lane & 1 == 1) {
            continue;
        }
        let c = cin >> lane & 1;
        let (x, y) = if kind == 2 { (b[lane], a[lane]) } else { (a[lane], b[lane]) };
        let (d, carry) = if kind == 0 {
            let t = u64::from(x) + u64::from(y) + c;
            (t as u32, t >> 32 != 0)
        } else {
            (x.wrapping_sub(y).wrapping_sub(c as u32), u64::from(x) < u64::from(y) + c)
        };
        w.v[vdst][lane] = d;
        out |= u64::from(carry) << lane;
    }
    out
}

fn cmp_split(opc: u32) -> (u32, bool) {
    match opc {
        0xd1 | 0xd2 | 0xd4 | 0xd6 => (opc - 0x10, true),
        _ => (opc, false),
    }
}

fn bfe_u32(x: u32, off: u32, width: u32) -> u32 {
    if width == 0 {
        0
    } else if off + width >= 32 {
        x >> off
    } else {
        (x >> off) & ((1u32 << width) - 1)
    }
}

fn bfe_i32(x: u32, off: u32, width: u32) -> u32 {
    if width == 0 {
        0
    } else if off + width >= 32 {
        ((x as i32) >> off) as u32
    } else {
        (((x as i32) << (32 - off - width)) >> (32 - width)) as u32
    }
}

fn alu1(opc: u32, x: u32) -> u32 {
    match opc {
        0x37 => !x,
        0x38 => x.reverse_bits(),
        0x39 => if x == 0 { u32::MAX } else { x.leading_zeros() },
        0x3a => if x == 0 { u32::MAX } else { x.trailing_zeros() },
        _ => {
            if x == 0 || x == u32::MAX {
                u32::MAX
            } else if (x as i32) < 0 {
                (!x).leading_zeros()
            } else {
                x.leading_zeros()
            }
        }
    }
}

fn alu3(opc: u32, a: u32, b: u32, c: u32) -> u32 {
    match opc {
        0x148 => bfe_u32(a, b & 31, c & 31),
        0x149 => bfe_i32(a, b & 31, c & 31),
        0x14a => (a & b) | (!a & c),
        0x14e => (((u64::from(a) << 32) | u64::from(b)) >> (c & 31)) as u32,
        0x14f => (((u64::from(a) << 32) | u64::from(b)) >> ((c & 3) * 8)) as u32,
        0x363 => (1u32 << (a & 31)).wrapping_sub(1) << (b & 31),
        _ => a.count_ones().wrapping_add(b),
    }
}

fn gray(pc: usize, what: impl Into<String>) -> Fault {
    Fault::GrayZone { pc, what: what.into() }
}

fn bad(pc: usize, word: u32, what: &str) -> Fault {
    Fault::Decode { pc, word, what: what.into() }
}

fn sext(x: u32, bits: u32) -> i64 {
    let sh = 64 - bits;
    (i64::from(x) << sh) >> sh
}

impl Group<'_> {
    fn read_s(&self, w: &Wave, ops: &mut Ops<'_>, code: u32) -> R<u32> {
        let c = code as usize;
        Ok(match code {
            0..=105 | 106 | 107 | 124 | 126 | 127 => w.s[c],
            125 => 0,
            251 => u32::from(w.vcc() == 0),
            252 => u32::from(w.exec() == 0),
            253 => u32::from(w.scc),
            255 => ops.literal()?,
            _ => match inline_const(code) {
                Some(x) => x as u32,
                None => return Err(bad(ops.pc, ops.word(0)?, &format!("scalar operand code {code}"))),
            },
        })
    }

    fn read_s64(&self, w: &Wave, ops: &mut Ops<'_>, code: u32) -> R<u64> {
        if (240..=247).contains(&code) {
            return Err(gray(ops.pc, "64-bit scalar float inline constant"));
        }
        if let Some(x) = inline_const(code) {
            return Ok(x);
        }
        if code == 125 {
            return Ok(0);
        }
        if code == 255 {
            return Err(gray(ops.pc, "64-bit scalar literal"));
        }
        let lo = self.read_s(w, ops, code)?;
        let hi = self.read_s(w, ops, code + 1)?;
        Ok(u64::from(lo) | (u64::from(hi) << 32))
    }

    fn read_v(&self, w: &Wave, ops: &mut Ops<'_>, code: u32) -> R<[u32; LANES]> {
        if code >= 256 {
            return Ok(w.v[(code - 256) as usize]);
        }
        let x = self.read_s(w, ops, code)?;
        Ok([x; LANES])
    }

    fn read_v64(&self, w: &Wave, ops: &mut Ops<'_>, code: u32) -> R<[u64; LANES]> {
        if code >= 256 {
            let r = (code - 256) as usize;
            if r + 1 >= VGPRS {
                return Err(bad(ops.pc, ops.word(0)?, "64-bit VGPR pair past v255"));
            }
            return Ok(std::array::from_fn(|l| u64::from(w.v[r][l]) | (u64::from(w.v[r + 1][l]) << 32)));
        }
        Ok([self.read_s64(w, ops, code)?; LANES])
    }

    fn fetch(&self, w: &Wave, ops: &mut Ops<'_>, code: u32, ty: Ty, hi: bool) -> R<[u32; LANES]> {
        if ty != Ty::F16 {
            return self.read_v(w, ops, code);
        }
        if let Some(h) = inline_const_f16(code) {
            return Ok([u32::from(h); LANES]);
        }
        Ok(self.read_v(w, ops, code)?.map(|d| if hi { d >> 16 } else { d & 0xffff }))
    }

    fn addr(&mut self, pc: usize, addr: u64, n: usize) -> R<usize> {
        let off = addr.wrapping_sub(self.base);
        if off.checked_add(n as u64).is_none_or(|end| end > self.mem.len() as u64) {
            return Err(Fault::Memory { pc, addr });
        }
        Ok(off as usize)
    }

    fn load(&mut self, pc: usize, addr: u64) -> R<u32> {
        let at = self.addr(pc, addr, 4)?;
        Ok(u32::from_le_bytes(self.mem[at..at + 4].try_into().unwrap()))
    }

    fn store(&mut self, pc: usize, addr: u64, x: u32) -> R<()> {
        let at = self.addr(pc, addr, 4)?;
        self.mem[at..at + 4].copy_from_slice(&x.to_le_bytes());
        Ok(())
    }

    fn lds_load(&self, addr: u32) -> u32 {
        let a = addr as usize;
        if a + 4 > self.lds.len() {
            return 0;
        }
        u32::from_le_bytes(self.lds[a..a + 4].try_into().unwrap())
    }

    fn lds_store(&mut self, addr: u32, x: u32) {
        let a = addr as usize;
        if a + 4 <= self.lds.len() {
            self.lds[a..a + 4].copy_from_slice(&x.to_le_bytes());
        }
    }

    fn step(&mut self, w: &mut Wave) -> R<()> {
        let pc = w.pc;
        let code = self.code;
        let mut ops = Ops { code, pc, len: 1 };
        let w0 = ops.word(0)?;
        if w0 >> 23 == 0x17d {
            self.sop1(w, &mut ops, w0)?;
        } else if w0 >> 23 == 0x17e {
            self.sopc(w, &mut ops, w0)?;
        } else if w0 >> 23 == 0x17f {
            return self.sopp(w, w0);
        } else if w0 >> 28 == 0xb {
            return Err(bad(pc, w0, "SOPK"));
        } else if w0 >> 30 == 0b10 {
            self.sop2(w, &mut ops, w0)?;
        } else if w0 >> 25 == 0x3f {
            self.vop1(w, &mut ops, w0)?;
        } else if w0 >> 25 == 0x3e {
            self.vopc(w, &mut ops, w0)?;
        } else if w0 >> 31 == 0 {
            self.vop2(w, &mut ops, w0)?;
        } else {
            match w0 >> 26 {
                0x35 => self.vop3(w, &mut ops, w0)?,
                0x36 => self.ds(w, &mut ops, w0)?,
                0x37 => self.flat(w, &mut ops, w0)?,
                0x3d => self.smem(w, &mut ops, w0)?,
                0x38 | 0x3a => self.buffer(w, &mut ops, w0)?,
                _ => return Err(bad(pc, w0, "encoding")),
            }
        }
        w.pc = pc + ops.len;
        Ok(())
    }

    fn sop1(&mut self, w: &mut Wave, ops: &mut Ops<'_>, w0: u32) -> R<()> {
        let (opc, dst, src) = ((w0 >> 8) & 0xff, (w0 >> 16) & 0x7f, w0 & 0xff);
        match opc {
            0x03 => {
                let x = self.read_s(w, ops, src)?;
                w.set_s(dst, x);
            }
            0x04 => {
                let x = self.read_s64(w, ops, src)?;
                w.set_s64(dst, x);
            }
            0x07 => {
                let x = !self.read_s(w, ops, src)?;
                w.scc = x != 0;
                w.set_s(dst, x);
            }
            0x0f => {
                let x = self.read_s(w, ops, src)?.count_ones();
                w.scc = x != 0;
                w.set_s(dst, x);
            }
            0x10 => {
                let x = self.read_s64(w, ops, src)?.count_ones();
                w.scc = x != 0;
                w.set_s(dst, x);
            }
            0x14 => {
                let x = self.read_s64(w, ops, src)?;
                w.set_s(dst, if x == 0 { u32::MAX } else { x.trailing_zeros() });
            }
            0x16 => {
                let x = self.read_s64(w, ops, src)?;
                w.set_s(dst, if x == 0 { u32::MAX } else { x.leading_zeros() });
            }
            0x0a => {
                let x = self.read_s64(w, ops, src)?;
                let y = (0..16).fold(0u64, |acc, n| if x >> (4 * n) & 0xf != 0 { acc | 0xf << (4 * n) } else { acc });
                w.scc = y != 0;
                w.set_s64(dst, y);
            }
            0x24 | 0x25 | 0x27 => {
                let m = self.read_s64(w, ops, src)?;
                let old = w.exec();
                let exec = match opc {
                    0x24 => m & old,
                    0x25 => m | old,
                    _ => m & !old,
                };
                w.set_s64(dst, old);
                w.set_s64(EXEC as u32, exec);
                w.scc = exec != 0;
            }
            _ => return Err(bad(ops.pc, w0, &format!("SOP1 op {opc:#x}"))),
        }
        Ok(())
    }

    fn sop2(&mut self, w: &mut Wave, ops: &mut Ops<'_>, w0: u32) -> R<()> {
        let (opc, dst, s0c, s1c) = ((w0 >> 23) & 0x7f, (w0 >> 16) & 0x7f, w0 & 0xff, (w0 >> 8) & 0xff);
        if matches!(opc, 0x0f | 0x11 | 0x13 | 0x15) {
            let a = self.read_s64(w, ops, s0c)?;
            let b = self.read_s64(w, ops, s1c)?;
            let x = match opc {
                0x0f => a & b,
                0x11 => a | b,
                0x13 => a ^ b,
                _ => a & !b,
            };
            w.scc = x != 0;
            w.set_s64(dst, x);
            return Ok(());
        }
        let a = self.read_s(w, ops, s0c)?;
        let b = self.read_s(w, ops, s1c)?;
        let x = match opc {
            0x00 => {
                let (x, c) = a.overflowing_add(b);
                w.scc = c;
                x
            }
            0x01 => {
                w.scc = b > a;
                a.wrapping_sub(b)
            }
            0x04 => {
                let wide = u64::from(a) + u64::from(b) + u64::from(w.scc);
                w.scc = wide >> 32 != 0;
                wide as u32
            }
            0x05 => {
                let borrow = u64::from(a) < u64::from(b) + u64::from(w.scc);
                let x = a.wrapping_sub(b).wrapping_sub(u32::from(w.scc));
                w.scc = borrow;
                x
            }
            0x09 => {
                w.scc = a >= b;
                a.max(b)
            }
            0x0a => {
                if w.scc {
                    a
                } else {
                    b
                }
            }
            0x0e | 0x10 | 0x12 | 0x1e | 0x20 | 0x22 | 0x27 | 0x28 => {
                let x = match opc {
                    0x0e => a & b,
                    0x10 => a | b,
                    0x12 => a ^ b,
                    0x1e => a << (b & 31),
                    0x20 => a >> (b & 31),
                    0x22 => ((a as i32) >> (b & 31)) as u32,
                    0x27 => bfe_u32(a, b & 31, (b >> 16) & 0x7f),
                    _ => bfe_i32(a, b & 31, (b >> 16) & 0x7f),
                };
                w.scc = x != 0;
                x
            }
            0x24 => ((1u64 << (a & 31)) - 1).wrapping_shl(b & 31) as u32,
            0x26 => a.wrapping_mul(b),
            _ => return Err(bad(ops.pc, w0, &format!("SOP2 op {opc:#x}"))),
        };
        w.set_s(dst, x);
        Ok(())
    }

    fn sopc(&mut self, w: &mut Wave, ops: &mut Ops<'_>, w0: u32) -> R<()> {
        let (opc, s0c, s1c) = ((w0 >> 16) & 0x7f, w0 & 0xff, (w0 >> 8) & 0xff);
        let a = self.read_s(w, ops, s0c)?;
        let b = self.read_s(w, ops, s1c)?;
        w.scc = match opc {
            0x06 => a == b,
            0x07 => a != b,
            0x08 => a > b,
            0x09 => a >= b,
            0x0a => a < b,
            0x0b => a <= b,
            _ => return Err(bad(ops.pc, w0, &format!("SOPC op {opc:#x}"))),
        };
        Ok(())
    }

    fn sopp(&mut self, w: &mut Wave, w0: u32) -> R<()> {
        let opc = (w0 >> 16) & 0x7f;
        let rel = i64::from(w0 as u16 as i16);
        let next = w.pc + 1;
        let target = (next as i64 + rel) as usize;
        let taken = match opc {
            0x00 | 0x0c => false,
            0x01 => {
                w.done = true;
                return Ok(());
            }
            0x02 => true,
            0x04 => !w.scc,
            0x05 => w.scc,
            0x06 => w.vcc() == 0,
            0x07 => w.vcc() != 0,
            0x08 => w.exec() == 0,
            0x09 => w.exec() != 0,
            0x0a => {
                w.at_barrier = true;
                false
            }
            _ => return Err(bad(w.pc, w0, &format!("SOPP op {opc:#x}"))),
        };
        w.pc = if taken { target } else { next };
        Ok(())
    }

    fn dpp_src(&self, w: &Wave, ops: &mut Ops<'_>, src0: u32) -> R<Option<([u32; LANES], u64)>> {
        match src0 {
            0xfa => {
                let d = ops.literal()?;
                let reg = (d & 0xff) as usize;
                let ctrl = (d >> 8) & 0x1ff;
                let (fi, bc) = (d >> 18 & 1 == 1, d >> 19 & 1 == 1);
                if d >> 20 & 0xf != 0 {
                    return Err(gray(ops.pc, "DPP neg/abs"));
                }
                let (bank_mask, row_mask) = ((d >> 24) & 0xf, (d >> 28) & 0xf);
                let x = w.v[reg];
                let exec = w.exec();
                let mut out = [0u32; LANES];
                let mut enable = 0u64;
                for lane in 0..LANES {
                    let row = lane & !15;
                    let pos = lane & 15;
                    let src = match ctrl {
                        0x000..=0x0ff => Some((lane & !3) | ((ctrl as usize >> (2 * (lane & 3))) & 3)),
                        0x101..=0x10f => {
                            let n = ctrl as usize & 15;
                            (pos + n < 16).then_some(lane + n)
                        }
                        0x111..=0x11f => {
                            let n = ctrl as usize & 15;
                            (pos >= n).then(|| lane - n)
                        }
                        0x121..=0x12f => Some(row | ((pos + 16 - (ctrl as usize & 15)) & 15)),
                        0x140 => Some(row | (15 - pos)),
                        0x141 => Some((lane & !7) | (7 - (lane & 7))),
                        0x150..=0x15f => Some(row | (ctrl as usize & 15)),
                        0x160..=0x16f => Some(row | (pos ^ (ctrl as usize & 15))),
                        _ => return Err(gray(ops.pc, format!("DPP ctrl {ctrl:#x}"))),
                    };
                    let src = src.filter(|&s| fi || exec >> s & 1 == 1);
                    let written = row_mask >> (lane / 16) & 1 == 1 && bank_mask >> ((lane >> 2) & 3) & 1 == 1;
                    match src {
                        Some(s) => {
                            out[lane] = x[s];
                            enable |= u64::from(written) << lane;
                        }
                        None if bc => enable |= u64::from(written) << lane,
                        None => {}
                    }
                }
                Ok(Some((out, enable)))
            }
            0xe9 | 0xea => {
                let d = ops.literal()?;
                let x = w.v[(d & 0xff) as usize];
                let exec = w.exec();
                let mut out = [0u32; LANES];
                for lane in 0..LANES {
                    let sel = (d >> (8 + 3 * (lane & 7))) & 7;
                    let s = (lane & !7) | sel as usize;
                    if src0 == 0xe9 && exec >> s & 1 == 0 && exec >> lane & 1 == 1 {
                        return Err(gray(ops.pc, "DPP8 read of an inactive lane"));
                    }
                    out[lane] = x[s];
                }
                Ok(Some((out, u64::MAX)))
            }
            _ => Ok(None),
        }
    }

    fn vop1(&mut self, w: &mut Wave, ops: &mut Ops<'_>, w0: u32) -> R<()> {
        let (opc, dst, src0) = ((w0 >> 9) & 0xff, (w0 >> 17) & 0xff, w0 & 0x1ff);
        let sp = fl_spec(0x180 + opc);
        let (a, enable) = match self.dpp_src(w, ops, src0)? {
            Some(x) => x,
            None => (self.fetch(w, ops, src0, sp.map_or(Ty::Int, |s| s.src[0]), false)?, u64::MAX),
        };
        if let Some(sp) = sp {
            float_e32(w, &sp, [a, [0; LANES], [0; LANES]], dst as usize, enable);
            return Ok(());
        }
        match opc {
            0x37..=0x3b => {
                for lane in 0..LANES {
                    if w.on(lane) && enable >> lane & 1 == 1 {
                        w.v[dst as usize][lane] = alu1(opc, a[lane]);
                    }
                }
            }
            0x01 => {
                for lane in 0..LANES {
                    if w.on(lane) && enable >> lane & 1 == 1 {
                        w.v[dst as usize][lane] = a[lane];
                    }
                }
            }
            0x02 => {
                let exec = w.exec();
                let lane = if exec == 0 { 0 } else { exec.trailing_zeros() as usize };
                w.set_s(dst, a[lane]);
            }
            _ => return Err(bad(ops.pc, w0, &format!("VOP1 op {opc:#x}"))),
        }
        Ok(())
    }

    fn alu2(&self, pc: usize, opc: u32, a: u32, b: u32, mask_bit: bool) -> R<u32> {
        Ok(match opc {
            0x01 => {
                if mask_bit {
                    b
                } else {
                    a
                }
            }
            0x11 => (a as i32).min(b as i32) as u32,
            0x12 => (a as i32).max(b as i32) as u32,
            0x13 => a.min(b),
            0x14 => a.max(b),
            0x16 => b >> (a & 31),
            0x18 => ((b as i32) >> (a & 31)) as u32,
            0x1a => b << (a & 31),
            0x1b => a & b,
            0x1c => a | b,
            0x1d => a ^ b,
            0x25 => a.wrapping_add(b),
            0x26 => a.wrapping_sub(b),
            0x27 => b.wrapping_sub(a),
            _ => return Err(bad(pc, 0, &format!("VOP2 op {opc:#x}"))),
        })
    }

    fn vop2(&mut self, w: &mut Wave, ops: &mut Ops<'_>, w0: u32) -> R<()> {
        let (opc, dst, src0, vsrc1) = ((w0 >> 25) & 0x3f, (w0 >> 17) & 0xff, w0 & 0x1ff, (w0 >> 9) & 0xff);
        let sp = fl_spec(0x100 + opc);
        let (a, enable) = match self.dpp_src(w, ops, src0)? {
            Some(x) => x,
            None => (self.fetch(w, ops, src0, sp.map_or(Ty::Int, |s| s.src[0]), false)?, u64::MAX),
        };
        let b = w.v[vsrc1 as usize];
        if let Some(sp) = sp {
            float_e32(w, &sp, [a, b, [0; LANES]], dst as usize, enable);
            return Ok(());
        }
        if matches!(opc, 0x28..=0x2a) {
            let cin = w.vcc();
            let carry = carry_lanes(w, opc - 0x28, dst as usize, &a, &b, cin, enable);
            w.set_s64(VCC as u32, carry);
            return Ok(());
        }
        let vcc = w.vcc();
        for lane in 0..LANES {
            if w.on(lane) && enable >> lane & 1 == 1 {
                w.v[dst as usize][lane] = self.alu2(ops.pc, opc, a[lane], b[lane], vcc >> lane & 1 == 1)?;
            }
        }
        Ok(())
    }

    fn compare(&self, pc: usize, opc: u32, a: u32, b: u32) -> R<bool> {
        let (x, y) = (f32::from_bits(a), f32::from_bits(b));
        Ok(match opc {
            0x01 => x < y,
            0x02 => x == y,
            0x03 => x <= y,
            0x04 => x > y,
            0x07 => !x.is_nan() && !y.is_nan(),
            0x08 => x.is_nan() || y.is_nan(),
            0x88 => class_f32(a) & b != 0,
            0x8f => class_f16(a as u16) & b != 0,
            0xc1 => a < b,
            0xc2 => a == b,
            0xc3 => a <= b,
            0xc4 => a > b,
            0xc5 => a != b,
            0xc6 => a >= b,
            _ => return Err(bad(pc, 0, &format!("VOPC op {opc:#x}"))),
        })
    }

    fn compare_mask(&self, w: &Wave, pc: usize, opc: u32, a: &[u32; LANES], b: &[u32; LANES]) -> R<u64> {
        let mut m = 0u64;
        for lane in 0..LANES {
            if w.on(lane) && self.compare(pc, opc, a[lane], b[lane])? {
                m |= 1 << lane;
            }
        }
        Ok(m)
    }

    fn vopc(&mut self, w: &mut Wave, ops: &mut Ops<'_>, w0: u32) -> R<()> {
        let (opc, src0, vsrc1) = ((w0 >> 17) & 0xff, w0 & 0x1ff, (w0 >> 9) & 0xff);
        let (base, cmpx) = cmp_split(opc);
        let a = self.fetch(w, ops, src0, if base == 0x8f { Ty::F16 } else { Ty::Int }, false)?;
        let b = w.v[vsrc1 as usize];
        let m = self.compare_mask(w, ops.pc, base, &a, &b)?;
        w.set_s64(if cmpx { EXEC as u32 } else { VCC as u32 }, m);
        Ok(())
    }

    fn vop3_compare(&mut self, w: &mut Wave, ops: &mut Ops<'_>, opc: u32, m: &Mods, c: [u32; 3], dst: u32) -> R<()> {
        let pc = ops.pc;
        let (base, cmpx) = cmp_split(opc);
        let half = base == 0x8f;
        let class = matches!(base, 0x88 | 0x8f);
        let float = matches!(base, 0x01..=0x04 | 0x07 | 0x08) || class;
        let mod_srcs = if float && !class { 3 } else if float { 1 } else { 0 };
        if (m.abs | m.neg) & !mod_srcs != 0 || m.omod != 0 || m.clamp {
            return Err(gray(pc, "VOP3 compare abs/neg/omod/clamp outside its float inputs"));
        }
        if m.opsel & !u32::from(half) != 0 {
            return Err(gray(pc, "VOP3 compare opsel"));
        }
        let mut a = self.fetch(w, ops, c[0], if half { Ty::F16 } else { Ty::Int }, m.opsel & 1 == 1)?;
        let mut b = self.read_v(w, ops, c[1])?;
        let sign = if half { 0x8000 } else { 0x8000_0000 };
        for lane in 0..LANES {
            if float {
                a[lane] = in_mod(a[lane], m.abs & 1 != 0, m.neg & 1 != 0, sign);
            }
            if float && !class {
                b[lane] = in_mod(b[lane], m.abs >> 1 & 1 != 0, m.neg >> 1 & 1 != 0, sign);
            }
        }
        let mask = self.compare_mask(w, pc, base, &a, &b)?;
        w.set_s64(if cmpx { EXEC as u32 } else { dst }, mask);
        Ok(())
    }

    fn vop3_float(&mut self, w: &mut Wave, ops: &mut Ops<'_>, sp: &Spec, m: &Mods, c: [u32; 3], dst: usize) -> R<()> {
        let pc = ops.pc;
        for i in 0..3 {
            let live = i < sp.n;
            if (!live || sp.src[i] == Ty::Int) && (m.abs >> i & 1 != 0 || m.neg >> i & 1 != 0) {
                return Err(gray(pc, "VOP3 abs/neg on a source without a float input"));
            }
            if (!live || sp.src[i] != Ty::F16) && m.opsel >> i & 1 != 0 {
                return Err(gray(pc, "VOP3 opsel on a source that is not 16-bit"));
            }
        }
        if sp.dst == Ty::Int && (m.omod != 0 || m.clamp) {
            return Err(gray(pc, "VOP3 omod/clamp on a non-float result"));
        }
        if sp.dst != Ty::F16 && m.opsel >> 3 & 1 != 0 {
            return Err(gray(pc, "VOP3 opsel on a result that is not 16-bit"));
        }
        let mut s = [[0u32; LANES]; 3];
        for i in 0..sp.n {
            s[i] = self.fetch(w, ops, c[i], sp.src[i], m.opsel >> i & 1 == 1)?;
        }
        for lane in 0..LANES {
            if w.on(lane) {
                let out = float_lane(sp, m, [s[0][lane], s[1][lane], s[2][lane]]);
                put_float(w, sp.dst, dst, lane, out, m.opsel >> 3 & 1 == 1);
            }
        }
        Ok(())
    }

    fn vop3b(&mut self, w: &mut Wave, ops: &mut Ops<'_>, w0: u32, w1: u32, opc: u32) -> R<()> {
        let (vdst, sdst) = ((w0 & 0xff) as usize, (w0 >> 8) & 0x7f);
        if (w0 >> 15) & 1 != 0 || w1 >> 27 != 0 {
            return Err(gray(ops.pc, "VOP3B clamp/omod/neg"));
        }
        let (c0, c1, c2) = (w1 & 0x1ff, (w1 >> 9) & 0x1ff, (w1 >> 18) & 0x1ff);
        let a = self.read_v(w, ops, c0)?;
        let b = self.read_v(w, ops, c1)?;
        let (kind, cin) = match opc {
            0x30f => (0, 0),
            0x310 => (1, 0),
            0x319 => (2, 0),
            _ => (opc - 0x128, self.read_s64(w, ops, c2)?),
        };
        let carry = carry_lanes(w, kind, vdst, &a, &b, cin, u64::MAX);
        w.set_s64(sdst, carry);
        Ok(())
    }

    fn vop3(&mut self, w: &mut Wave, ops: &mut Ops<'_>, w0: u32) -> R<()> {
        let w1 = ops.literal()?;
        let opc = (w0 >> 16) & 0x3ff;
        let dst = w0 & 0xff;
        let pc = ops.pc;
        if matches!(opc, 0x128..=0x12a | 0x30f | 0x310 | 0x319) {
            return self.vop3b(w, ops, w0, w1, opc);
        }
        let m = Mods { abs: (w0 >> 8) & 7, neg: w1 >> 29, omod: (w1 >> 27) & 3, clamp: (w0 >> 15) & 1 != 0, opsel: (w0 >> 11) & 0xf };
        let (c0, c1, c2) = (w1 & 0x1ff, (w1 >> 9) & 0x1ff, (w1 >> 18) & 0x1ff);
        if let Some(sp) = fl_spec(opc) {
            return self.vop3_float(w, ops, &sp, &m, [c0, c1, c2], dst as usize);
        }
        if opc <= 0xff {
            return self.vop3_compare(w, ops, opc, &m, [c0, c1, c2], dst);
        }
        if m.abs != 0 || m.neg != 0 || m.omod != 0 || m.clamp {
            return Err(gray(pc, "VOP3 abs/neg/omod/clamp on an integer op"));
        }
        let opsel = m.opsel;
        if opsel != 0 && !matches!(opc, 0x377 | 0x378) {
            return Err(gray(pc, "VOP3 opsel on a 32-bit op"));
        }
        match opc {
            0x148 | 0x149 | 0x14a | 0x14e | 0x14f | 0x363 | 0x364 => {
                let a = self.read_v(w, ops, c0)?;
                let b = self.read_v(w, ops, c1)?;
                let c = if matches!(opc, 0x363 | 0x364) { [0; LANES] } else { self.read_v(w, ops, c2)? };
                for lane in 0..LANES {
                    if w.on(lane) {
                        w.v[dst as usize][lane] = alu3(opc, a[lane], b[lane], c[lane]);
                    }
                }
            }
            0x2ff..=0x301 => {
                if dst as usize + 1 >= VGPRS {
                    return Err(bad(pc, w0, "64-bit VGPR destination past v255"));
                }
                let sh = self.read_v(w, ops, c0)?;
                let x = self.read_v64(w, ops, c1)?;
                for lane in 0..LANES {
                    if w.on(lane) {
                        let s = sh[lane] & 63;
                        let r = match opc {
                            0x2ff => x[lane] << s,
                            0x300 => x[lane] >> s,
                            _ => ((x[lane] as i64) >> s) as u64,
                        };
                        w.v[dst as usize][lane] = r as u32;
                        w.v[dst as usize + 1][lane] = (r >> 32) as u32;
                    }
                }
            }
            0x101 => {
                let a = self.read_v(w, ops, c0)?;
                let b = self.read_v(w, ops, c1)?;
                let m = self.read_s64(w, ops, c2)?;
                for lane in 0..LANES {
                    if w.on(lane) {
                        w.v[dst as usize][lane] = if m >> lane & 1 == 1 { b[lane] } else { a[lane] };
                    }
                }
            }
            0x143 => {
                let a = self.read_v(w, ops, c0)?;
                let b = self.read_v(w, ops, c1)?;
                let c = self.read_v(w, ops, c2)?;
                for lane in 0..LANES {
                    if w.on(lane) {
                        w.v[dst as usize][lane] = (a[lane] & 0xff_ffff).wrapping_mul(b[lane] & 0xff_ffff).wrapping_add(c[lane]);
                    }
                }
            }
            0x360 => {
                let a = self.read_v(w, ops, c0)?;
                let sel = self.read_s(w, ops, c1)? as usize & 63;
                w.set_s(dst, a[sel]);
            }
            0x361 => {
                let x = self.read_s(w, ops, c0)?;
                let sel = self.read_s(w, ops, c1)? as usize & 63;
                w.v[dst as usize][sel] = x;
            }
            0x365 | 0x366 => {
                let a = self.read_v(w, ops, c0)?;
                let b = self.read_v(w, ops, c1)?;
                for lane in 0..LANES {
                    if !w.on(lane) {
                        continue;
                    }
                    let below = if opc == 0x365 {
                        if lane >= 32 { u32::MAX } else { (1u32 << lane) - 1 }
                    } else if lane < 32 {
                        0
                    } else {
                        ((1u64 << (lane - 32)) - 1) as u32
                    };
                    w.v[dst as usize][lane] = (a[lane] & below).count_ones().wrapping_add(b[lane]);
                }
            }
            0x377 | 0x378 => {
                let x = w.v[(c0.checked_sub(256).ok_or_else(|| gray(pc, "permlane scalar source"))?) as usize];
                let s1 = self.read_s(w, ops, c1)?;
                let s2 = self.read_s(w, ops, c2)?;
                let (fi, bc) = (opsel & 1 == 1, opsel & 2 == 2);
                let exec = w.exec();
                for lane in 0..LANES {
                    if !w.on(lane) {
                        continue;
                    }
                    let n = lane & 15;
                    let word = if n >= 8 { s2 } else { s1 };
                    let pick = ((word >> (4 * (n & 7))) & 15) as usize;
                    let row = if opc == 0x378 { (lane & !31) | ((lane & 16) ^ 16) } else { lane & !15 };
                    let src = row | pick;
                    if fi || exec >> src & 1 == 1 {
                        w.v[dst as usize][lane] = x[src];
                    } else if bc {
                        w.v[dst as usize][lane] = 0;
                    }
                }
            }
            0x100..=0x13f => {
                let a = self.read_v(w, ops, c0)?;
                let b = self.read_v(w, ops, c1)?;
                for lane in 0..LANES {
                    if w.on(lane) {
                        w.v[dst as usize][lane] = self.alu2(pc, opc - 0x100, a[lane], b[lane], false)?;
                    }
                }
            }
            _ => return Err(bad(pc, w0, &format!("VOP3 op {opc:#x}"))),
        }
        Ok(())
    }

    fn ds(&mut self, w: &mut Wave, ops: &mut Ops<'_>, w0: u32) -> R<()> {
        let w1 = ops.literal()?;
        let opc = (w0 >> 18) & 0xff;
        let offset = w0 & 0xffff;
        if (w0 >> 17) & 1 != 0 {
            return Err(gray(ops.pc, "GDS"));
        }
        let (addr_r, data_r, data1_r, dst_r) = ((w1 & 0xff) as usize, ((w1 >> 8) & 0xff) as usize, ((w1 >> 16) & 0xff) as usize, ((w1 >> 24) & 0xff) as usize);
        let addr = w.v[addr_r];
        let data = w.v[data_r];
        let data1 = w.v[data1_r];
        let exec = w.exec();
        match opc {
            0x21 | 0x25..=0x2b | 0x2d | 0x30 => {
                for lane in 0..LANES {
                    if exec >> lane & 1 == 0 {
                        continue;
                    }
                    let a = addr[lane].wrapping_add(offset);
                    if a & 3 != 0 {
                        return Err(gray(ops.pc, "unaligned DS atomic"));
                    }
                    let old = self.lds_load(a);
                    let (d0, d1) = (data[lane], data1[lane]);
                    let new = match opc {
                        0x21 => old.wrapping_sub(d0),
                        0x25 => (old as i32).min(d0 as i32) as u32,
                        0x26 => (old as i32).max(d0 as i32) as u32,
                        0x27 => old.min(d0),
                        0x28 => old.max(d0),
                        0x29 => old & d0,
                        0x2a => old | d0,
                        0x2b => old ^ d0,
                        0x2d => d0,
                        _ => if old == d0 { d1 } else { old },
                    };
                    self.lds_store(a, new);
                    w.v[dst_r][lane] = old;
                }
            }
            0x00 | 0x0d | 0x20 => {
                for lane in 0..LANES {
                    if exec >> lane & 1 == 0 {
                        continue;
                    }
                    let a = addr[lane].wrapping_add(offset);
                    if opc != 0x0d && a & 3 != 0 {
                        return Err(gray(ops.pc, "unaligned DS atomic"));
                    }
                    let old = self.lds_load(a);
                    match opc {
                        0x0d => self.lds_store(a, data[lane]),
                        _ => self.lds_store(a, old.wrapping_add(data[lane])),
                    }
                    if opc == 0x20 {
                        w.v[dst_r][lane] = old;
                    }
                }
            }
            0x36 => {
                for lane in 0..LANES {
                    if exec >> lane & 1 == 1 {
                        w.v[dst_r][lane] = self.lds_load(addr[lane].wrapping_add(offset));
                    }
                }
            }
            0x35 => {
                let x = addr;
                let mut out = [0u32; LANES];
                for lane in 0..LANES {
                    let src = if offset & 0x8000 != 0 {
                        if offset >= 0xc000 {
                            return Err(gray(ops.pc, "swizzle FFT/rotate mode"));
                        }
                        (lane & !3) | ((offset as usize >> (2 * (lane & 3))) & 3)
                    } else {
                        let (and, or, xor) = (offset & 0x1f, (offset >> 5) & 0x1f, (offset >> 10) & 0x1f);
                        (lane & !31) | ((((lane as u32 & 31) & and) | or) ^ xor) as usize
                    };
                    if exec >> lane & 1 == 1 && exec >> src & 1 == 0 {
                        return Err(gray(ops.pc, "swizzle read of an inactive lane"));
                    }
                    out[lane] = x[src];
                }
                for lane in 0..LANES {
                    if exec >> lane & 1 == 1 {
                        w.v[dst_r][lane] = out[lane];
                    }
                }
            }
            0xb3 => {
                let mut out = [0u32; LANES];
                for lane in 0..LANES {
                    let src = (lane & !31) | ((addr[lane].wrapping_add(offset) >> 2) & 31) as usize;
                    out[lane] = if exec >> src & 1 == 1 { data[src] } else { 0 };
                }
                for lane in 0..LANES {
                    if exec >> lane & 1 == 1 {
                        w.v[dst_r][lane] = out[lane];
                    }
                }
            }
            _ => return Err(bad(ops.pc, w0, &format!("DS op {opc:#x}"))),
        }
        Ok(())
    }

    fn flat(&mut self, w: &mut Wave, ops: &mut Ops<'_>, w0: u32) -> R<()> {
        let w1 = ops.literal()?;
        let pc = ops.pc;
        if (w0 >> 14) & 3 != 2 {
            return Err(gray(pc, "non-global FLAT segment"));
        }
        let opc = (w0 >> 18) & 0x7f;
        let off = sext(w0 & 0xfff, 12);
        let (vaddr, data_r, saddr, vdst) = ((w1 & 0xff) as usize, ((w1 >> 8) & 0xff) as usize, (w1 >> 16) & 0x7f, ((w1 >> 24) & 0xff) as usize);
        let base = if saddr == 0x7d || saddr == 0x7f { None } else { Some(self.read_s64(w, ops, saddr)?) };
        for lane in 0..LANES {
            if !w.on(lane) {
                continue;
            }
            let a = match base {
                Some(b) => b.wrapping_add(u64::from(w.v[vaddr][lane])),
                None => u64::from(w.v[vaddr][lane]) | (u64::from(w.v[vaddr + 1][lane]) << 32),
            }
            .wrapping_add(off as u64);
            match opc {
                0x0c => {
                    let at = self.addr(pc, a, 4)?;
                    w.v[vdst][lane] = u32::from_le_bytes(self.mem[at..at + 4].try_into().unwrap());
                }
                0x1c => self.store(pc, a, w.v[data_r][lane])?,
                _ => return Err(bad(pc, w0, &format!("global op {opc:#x}"))),
            }
        }
        Ok(())
    }

    fn smem(&mut self, w: &mut Wave, ops: &mut Ops<'_>, w0: u32) -> R<()> {
        let w1 = ops.literal()?;
        let pc = ops.pc;
        let opc = (w0 >> 18) & 0xff;
        let sdata = (w0 >> 6) & 0x7f;
        let sbase = (w0 & 0x3f) << 1;
        let off = sext(w1 & 0x1f_ffff, 21);
        let soffset = w1 >> 25;
        let so = if soffset == NULL as u32 { 0 } else { self.read_s(w, ops, soffset)? };
        let (count, buffer) = match opc {
            0x00 => (1, false),
            0x01 => (2, false),
            0x02 => (4, false),
            0x08 => (1, true),
            0x09 => (2, true),
            _ => return Err(bad(pc, w0, &format!("SMEM op {opc:#x}"))),
        };
        let (base, records) = if buffer {
            let d0 = w.s[sbase as usize];
            let d1 = w.s[sbase as usize + 1];
            if (d1 >> 16) & 0x3fff != 0 {
                return Err(gray(pc, "strided s_buffer_load"));
            }
            (u64::from(d0) | (u64::from(d1 & 0xffff) << 32), Some(w.s[sbase as usize + 2]))
        } else {
            (u64::from(w.s[sbase as usize]) | (u64::from(w.s[sbase as usize + 1]) << 32), None)
        };
        if buffer && base & 3 != 0 {
            return Err(gray(pc, "unaligned s_buffer_load base"));
        }
        let byte = (off as u64).wrapping_add(u64::from(so));
        for k in 0..count {
            let at = byte.wrapping_add(4 * k);
            let x = match records {
                Some(n) if at & !3 >= u64::from(n) => 0,
                _ => self.load(pc, base.wrapping_add(at) & !3)?,
            };
            w.set_s(sdata + k as u32, x);
        }
        Ok(())
    }

    fn buffer(&mut self, w: &mut Wave, ops: &mut Ops<'_>, w0: u32) -> R<()> {
        let w1 = ops.literal()?;
        let pc = ops.pc;
        if w1 & (1 << 23) != 0 {
            return Err(gray(pc, "buffer TFE"));
        }
        let typed = w0 >> 26 == 0x3a;
        let (opc, fmt, count) = if typed {
            let op = (w0 >> 16) & 7;
            let fmt = Format::decode((w0 >> 19) & 127).ok_or_else(|| bad(pc, w0, "MTBUF format"))?;
            if w1 & (1 << 21) != 0 || op & 3 == 2 || (op >= 4 && (op & 3) + 1 != fmt.channels) {
                return Err(bad(pc, w0, "MTBUF form"));
            }
            (op, Some(fmt), (op & 3) + 1)
        } else {
            let op = (w0 >> 18) & 255;
            let count = match op {
                0x08 | 0x18 | 0x0c | 0x1c | 0x30..=0x33 | 0x35..=0x3b => 1,
                0x0d | 0x1d => 2,
                0x0e | 0x1e => 4,
                _ => return Err(bad(pc, w0, "MUBUF opcode")),
            };
            if w0 & (1 << 16) != 0 {
                return Err(bad(pc, w0, "MUBUF LDS"));
            }
            (op, None, count)
        };
        let (idxen, offen, glc) = (w0 & 0x2000 != 0, w0 & 0x1000 != 0, w0 & 0x4000 != 0);
        let (addr, data, rsrc) = ((w1 & 255) as usize, ((w1 >> 8) & 255) as usize, ((w1 >> 16) & 31) as usize * 4);
        if data + count as usize > VGPRS || (opc == 0x31 && data == 255) || (idxen && offen && addr == 255) {
            return Err(gray(pc, "buffer register range"));
        }
        let so = u64::from(self.read_s(w, ops, w1 >> 24)?);
        let imm = u64::from(w0 & 0xfff);
        let d = &w.s[rsrc..rsrc + 4];
        let base = u64::from(d[0]) | (u64::from(d[1] & 0xffff) << 32);
        let stride = u64::from((d[1] >> 16) & 0x3fff);
        let records = u64::from(d[2]);
        let legacy = d[3] == LEGACY_VIEW_DWORD3;
        let null = d == [0; 4];
        let mode = if legacy { 3 } else { d[3] >> 28 & 3 };
        // RDNA2 table 31 gives MTBUF identity selection even when the descriptor requests SEL_1.
        let sel_one = typed && d[3] >> 9 & 7 == 1;
        let expected = (VIEW_DWORD3_OOB3 & !(3 << 28)) | (mode << 28);
        let control = if sel_one { (expected & !(7 << 9)) | (1 << 9) } else { expected };
        if d[1] >> 30 != 0 || !(null || (legacy && stride == 0 && opc == 0x0c) || (d[3] == control && (stride != 0 || mode == 3))) {
            return Err(gray(pc, "unsupported buffer descriptor"));
        }
        let byte = matches!(opc, 0x08 | 0x18);
        let width = if byte { 1 } else { 4 };
        let store = (0x18..=0x1e).contains(&opc);
        for lane in 0..LANES {
            if !w.on(lane) {
                continue;
            }
            let idx = if idxen { u64::from(w.v[addr][lane]) } else { 0 };
            let voff = if offen { u64::from(w.v[addr + usize::from(idxen)][lane]) } else { 0 };
            if !byte && !legacy && ((base | stride | imm | so | voff) & 3 != 0 || (!typed && mode == 3 && records & 3 != 0)) {
                return Err(gray(pc, "unaligned buffer dword access"));
            }
            if let Some(fmt) = fmt {
                let field = imm + voff;
                let valid = match mode {
                    0 => idx < records && field < stride,
                    1 => idx < records,
                    2 => records != 0,
                    _ => fmt.fits_mode3(pc, field + so, records, count)?,
                };
                let mut values = [0; 4];
                if valid {
                    let va = sign_extend48(base + idx * stride + field + so);
                    let bytes = fmt.bytes() as usize;
                    let p = self.addr(pc, va, bytes)?;
                    let memory = &mut self.mem[p..p + bytes];
                    if opc >= 4 {
                        for j in 0..count as usize {
                            values[j] = w.v[data + j][lane];
                        }
                        memory.copy_from_slice(&fmt.pack(values).to_le_bytes()[..bytes]);
                    } else {
                        let mut raw = [0; 16];
                        raw[..bytes].copy_from_slice(memory);
                        values = fmt.unpack(u128::from_le_bytes(raw));
                    }
                }
                if opc < 4 {
                    for j in 0..count as usize {
                        w.v[data + j][lane] = values[j];
                    }
                }
                continue;
            }
            for i in 0..count {
                let field = imm + voff + u64::from(i) * 4;
                let offset = idx * stride + field + so;
                if legacy && offset > u64::from(u32::MAX) {
                    return Err(gray(pc, "buffer offset past 32 bits"));
                }
                let valid = match mode {
                    0 => idx < records && field + width <= stride,
                    1 => idx < records,
                    2 => records != 0,
                    _ => field + so + width <= records,
                };
                let va = sign_extend48(base + offset);
                let at = if valid { Some(self.addr(pc, va, width as usize)?) } else { None };
                let reg = data + i as usize;
                let old = at.map_or(0, |p| if byte { u32::from(self.mem[p]) } else { u32::from_le_bytes(self.mem[p..p + 4].try_into().unwrap()) });
                let x = w.v[reg][lane];
                let new = match opc {
                    0x08 | 0x0c..=0x0e => {
                        w.v[reg][lane] = old;
                        continue;
                    }
                    0x18 | 0x1c..=0x1e | 0x30 => x,
                    0x31 => if old == w.v[reg + 1][lane] { x } else { old },
                    0x32 => old.wrapping_add(x),
                    0x33 => old.wrapping_sub(x),
                    0x35 => (old as i32).min(x as i32) as u32,
                    0x36 => old.min(x),
                    0x37 => (old as i32).max(x as i32) as u32,
                    0x38 => old.max(x),
                    0x39 => old & x,
                    0x3a => old | x,
                    0x3b => old ^ x,
                    _ => unreachable!(),
                };
                if let Some(p) = at {
                    self.mem[p..p + width as usize].copy_from_slice(&new.to_le_bytes()[..width as usize]);
                }
                if !store && glc {
                    w.v[reg][lane] = old;
                }
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct Format {
    code: u32,
    channels: u32,
}

impl Format {
    fn decode(code: u32) -> Option<Self> {
        let channels = match code {
            20..=22 => 1,
            62..=64 => 2,
            50 | 56..=57 | 71 | 75..=77 => 4,
            _ => return None,
        };
        Some(Self { code, channels })
    }

    fn bytes(self) -> u64 {
        match self.code {
            50 | 56 | 57 => 4,
            71 => 8,
            _ => 4 * u64::from(self.channels),
        }
    }

    fn fits_mode3(self, pc: usize, offset: u64, records: u64, dwords: u32) -> R<bool> {
        // Table 35 counts transferred dwords, but the linear descriptor limit is in bytes.
        let fits = offset + u64::from(dwords) <= records;
        if fits != (offset + self.bytes() <= records) {
            return Err(gray(pc, "ambiguous MTBUF mode-3 payload boundary"));
        }
        Ok(fits)
    }

    fn field(self, i: usize) -> (usize, u32) {
        match self.code {
            50 => (10 * i, if i == 3 { 3 } else { 1023 }),
            56 | 57 => (8 * i, 255),
            71 => (16 * i, 65535),
            _ => (32 * i, u32::MAX),
        }
    }

    fn unpack(self, raw: u128) -> [u32; 4] {
        let mut result = [0; 4];
        for (i, out) in result.iter_mut().take(self.channels as usize).enumerate() {
            let (shift, mask) = self.field(i);
            let x = (raw >> shift) as u32 & mask;
            *out = match self.code {
                50 | 56 => (x as f32 / mask as f32).to_bits(),
                57 => ((x as i8 as f32 / 127.0).max(-1.0)).to_bits(),
                71 if x & 0x7fff > 0x7c00 => ((x & 0x8000) << 16) | 0x7fc0_0000 | ((x & 0x3ff) << 13),
                71 => (f16_to_f64(x as u16) as f32).to_bits(),
                _ => x,
            };
        }
        result
    }

    fn pack(self, values: [u32; 4]) -> u128 {
        let mut raw = 0;
        for (i, x) in values.into_iter().take(self.channels as usize).enumerate() {
            let (shift, mask) = self.field(i);
            let f = f32::from_bits(x) as f64;
            let field = match self.code {
                50 | 56 => (f.clamp(0.0, 1.0) * f64::from(mask)).round_ties_even() as u32,
                57 => (f.clamp(-1.0, 1.0) * 127.0).round_ties_even() as i32 as u32,
                71 => u32::from(f64_to_f16_rne(f)),
                _ => x,
            };
            raw |= u128::from(field & mask) << shift;
        }
        raw
    }
}

fn sign_extend48(x: u64) -> u64 {
    ((x << 16) as i64 >> 16) as u64
}

pub fn run(code: &[u32], launch: &Launch, mem: &mut [u8]) -> Result<(), Fault> {
    assert!(launch.threads > 0);
    let mut waves: Vec<Wave> = (0..launch.threads.div_ceil(LANES as u32)).map(|i| {
        let mut w = Wave::new(i, &launch.user_sgprs);
        let active = (launch.threads - i * LANES as u32).min(LANES as u32);
        w.set_s64(EXEC as u32, u64::MAX >> (LANES as u32 - active));
        w
    }).collect();
    let mut g = Group { code, lds: vec![0; launch.lds_bytes as usize], mem, base: sign_extend48(launch.base) };
    let mut steps = 0usize;
    loop {
        let mut progressed = false;
        for w in waves.iter_mut() {
            while !w.done && !w.at_barrier {
                g.step(w)?;
                progressed = true;
                steps += 1;
                if steps > STEP_LIMIT {
                    return Err(Fault::Hang);
                }
            }
        }
        if waves.iter().all(|w| w.done) {
            return Ok(());
        }
        if waves.iter().filter(|w| !w.done).all(|w| w.at_barrier) {
            for w in waves.iter_mut() {
                w.at_barrier = false;
            }
            continue;
        }
        if !progressed {
            return Err(Fault::Hang);
        }
    }
}
