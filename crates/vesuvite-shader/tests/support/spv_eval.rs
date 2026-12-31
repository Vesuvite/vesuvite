//! Shared CPU SPIR-V compute evaluator (`SpvCsEval`) and RDNA2 test compilation harness.
use vesuvite_gpu_abi::push_plan::{RootKind, RootWord, place_roots};
use vesuvite_shader::emit_spirv::types::{self, glsl_op, op};
use vesuvite_shader::emit_spirv::{SpirvOptions, SpirvShader, validate_spirv};
use vesuvite_shader::v2::contracts::EntryFp32Mode;
use vesuvite_shader::v2::ir::Width;
use vesuvite_shader::{
    CompilerProvenance, ComputeIo, FloatContract, HwStage, NativeProgram, ResourceType, RootParam, RootType,
    SelectError, ShaderInterface, StageIo, UsedResource,
};
use std::collections::{HashMap, HashSet};

#[path = "spv_layout.rs"]
mod layout;
pub(crate) use layout::check_layout;

pub(crate) fn run_spirv_val(words: &[u32]) {
    if !vesuvite_shader::spirv_val::is_available_for("vulkan1.3") {
        return;
    }
    if let Err(err) = vesuvite_shader::spirv_val::validate_words(words, "vulkan1.3") {
        panic!("spirv-val failed:\n{err}");
    }
}

pub(crate) fn minimal_osg1_dxbc() -> Vec<u8> {
    let mut osg1 = Vec::new();
    for w in [1u32, 8, 0, 40, 0, 1, 3, 0] {
        osg1.extend_from_slice(&w.to_le_bytes());
    }
    osg1.extend_from_slice(&[0x0Fu8, 0x0Fu8, 0, 0]);
    osg1.extend_from_slice(&0u32.to_le_bytes());
    osg1.extend_from_slice(b"SV_Position\0");
    let mut dxbc = Vec::new();
    dxbc.extend_from_slice(b"DXBC");
    dxbc.extend_from_slice(&[0u8; 16]);
    dxbc.extend_from_slice(&1u32.to_le_bytes());
    let part_off = 36u32;
    let total = part_off + 8 + osg1.len() as u32;
    dxbc.extend_from_slice(&total.to_le_bytes());
    dxbc.extend_from_slice(&1u32.to_le_bytes());
    dxbc.extend_from_slice(&part_off.to_le_bytes());
    dxbc.extend_from_slice(b"OSG1");
    dxbc.extend_from_slice(&(osg1.len() as u32).to_le_bytes());
    dxbc.extend_from_slice(&osg1);
    dxbc
}

pub(crate) fn spv_operands(words: &[u32], target_op: u16) -> impl Iterator<Item = &[u32]> {
    let mut stream = words.get(5..).unwrap_or_default();
    std::iter::from_fn(move || {
        let header = *stream.first()?;
        let len = (header >> 16) as usize;
        if len == 0 || len > stream.len() {
            return None;
        }
        let (inst, rest) = stream.split_at(len);
        stream = rest;
        Some(inst)
    })
    .filter(move |inst| inst[0] as u16 == target_op)
    .map(|inst| &inst[1..])
}

pub(crate) fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

pub(crate) fn host_f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = u32::from((h >> 10) & 0x1F);
    let frac = u32::from(h & 0x3FF);
    let bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut m = frac;
            let mut e = 113u32;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x3FF) << 13)
        }
    } else if exp == 31 {
        if frac == 0 {
            sign | 0x7F80_0000
        } else {
            sign | 0x7FC0_0000 | (frac << 13)
        }
    } else {
        sign | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

pub(crate) fn host_f16_bits(f: f32, rtz: bool) -> u16 {
    let x = f.to_bits();
    let sign = (x >> 16) & 0x8000;
    let a = x & 0x7FFF_FFFF;
    let rebased = a.wrapping_sub(0x3800_0000);
    let normal = if rtz {
        rebased >> 13
    } else {
        let lsb = (rebased >> 13) & 1;
        rebased.wrapping_add(0xFFF).wrapping_add(lsb) >> 13
    };
    let big = if rtz { 0x7BFF } else { 0x7C00 };
    let normal = if normal >= 0x7C00 { big } else { normal };
    let normal = if a == 0x7F80_0000 { 0x7C00 } else { normal };
    let r = if a < 0x3880_0000 {
        let e = a >> 23;
        let s = 126u32.wrapping_sub(e).min(31);
        let mant = if e == 0 { 0 } else { (a & 0x7F_FFFF) | 0x80_0000 };
        let q = mant >> s;
        if rtz {
            q
        } else {
            let s1 = s - 1;
            let half = (mant >> s1) & 1;
            let below = (1u32 << s1) - 1;
            let rest_u = u32::from((mant & below) != 0);
            let lsb = q & 1;
            q.wrapping_add(half & (rest_u | lsb))
        }
    } else {
        normal
    };
    let nan = ((a >> 13) & 0x3FF) | 0x7E00;
    let r = if a > 0x7F80_0000 { nan } else { r };
    (r | sign) as u16
}

pub(crate) fn f16_is_nan(h: u16) -> bool {
    (h & 0x7FFF) > 0x7C00
}

pub(crate) fn f16_is_inf(h: u16) -> bool {
    (h & 0x7FFF) == 0x7C00
}

pub(crate) fn f16_is_zero(h: u16) -> bool {
    (h & 0x7FFF) == 0
}

fn f16_scaled_24(h: u16) -> i128 {
    let exp = (h >> 10) & 0x1F;
    let frac = h & 0x3FF;
    let mag = if exp == 0 {
        i128::from(frac)
    } else {
        (1024 + i128::from(frac)) << (exp - 1)
    };
    if (h & 0x8000) != 0 { -mag } else { mag }
}

// Exact integer oracle in units of 2^-48 with RDNA IEEE=0 NaN/invalid bit semantics.
pub(crate) fn oracle_fma_f16(a: u16, b: u16, c: u16, rtz: bool) -> u16 {
    if f16_is_nan(a) {
        return a;
    }
    if f16_is_nan(b) {
        return b;
    }
    let sign_a = a & 0x8000;
    let sign_b = b & 0x8000;
    let sign_c = c & 0x8000;
    let sign_p = sign_a ^ sign_b;
    let inf_a = f16_is_inf(a);
    let inf_b = f16_is_inf(b);
    if (inf_a && f16_is_zero(b)) || (inf_b && f16_is_zero(a)) {
        return 0xFE00;
    }
    if f16_is_nan(c) {
        return c;
    }
    let inf_c = f16_is_inf(c);
    let inf_p = inf_a || inf_b;
    if inf_p && inf_c {
        return if sign_p == sign_c { sign_p | 0x7C00 } else { 0xFE00 };
    }
    if inf_p {
        return sign_p | 0x7C00;
    }
    if inf_c {
        return sign_c | 0x7C00;
    }
    let p_zero = f16_is_zero(a) || f16_is_zero(b);
    if p_zero && f16_is_zero(c) {
        return if sign_p == 0x8000 && sign_c == 0x8000 { 0x8000 } else { 0x0000 };
    }
    let exact48 = f16_scaled_24(a) * f16_scaled_24(b) + (f16_scaled_24(c) << 24);
    if exact48 == 0 {
        return 0x0000;
    }
    let sign_bit: u16 = if exact48 < 0 { 0x8000 } else { 0x0000 };
    let mag: u128 = exact48.unsigned_abs();
    if mag < (1u128 << 34) {
        let q = mag >> 24;
        let rem = mag & ((1u128 << 24) - 1);
        let half = 1u128 << 23;
        let rounded = if rtz {
            q
        } else if rem > half || (rem == half && (q & 1) == 1) {
            q + 1
        } else {
            q
        };
        return sign_bit | (rounded as u16);
    }
    let msb = 127 - mag.leading_zeros();
    let mut bexp = (msb as i32) - 48 + 15;
    let shift = msb - 10;
    let q = mag >> shift;
    let rem = mag & ((1u128 << shift) - 1);
    let half = 1u128 << (shift - 1);
    let mut sig = if rtz {
        q
    } else if rem > half || (rem == half && (q & 1) == 1) {
        q + 1
    } else {
        q
    };
    if sig == 2048 {
        sig = 1024;
        bexp += 1;
    }
    if bexp >= 31 {
        return sign_bit | if rtz { 0x7BFF } else { 0x7C00 };
    }
    sign_bit | ((bexp as u16) << 10) | ((sig - 1024) as u16)
}

/// The root constants that are a program's inputs, and the table of its output.
const INPUT_SLOT: u8 = 0;
const TABLE_SLOT: u8 = 1;
const INPUTS: u8 = 4;

pub(crate) fn alu_options() -> SpirvOptions {
    SpirvOptions { interface: Some(ShaderInterface::Records { k_high: 0 }), ..SpirvOptions::default() }
}

/// The inputs in push data, where every plan of [`alu_test_cs`] puts them.
pub(crate) fn input_root() -> RootWord {
    place_roots([(INPUT_SLOT, RootKind::Constants(INPUTS)), (TABLE_SLOT, RootKind::Table)]).expect("root words")[0]
}

/// The words of a translated [`alu_test_cs`], whose plan has its inputs where the evaluator reads them, and which stores into its output alone.
pub(crate) fn planned_words(shader: SpirvShader) -> Vec<u32> {
    let plan = shader.push_plan.expect("a push plan");
    check_layout(&shader.spirv, &plan).unwrap_or_else(|why| panic!("{why}"));
    shader.spirv
}

pub(crate) fn alu_test_cs(words: &[u32], wave64: bool) -> NativeProgram {
    NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs: 8,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: INPUTS.into(),
                base_register: 0,
                user_data: 0,
                slot: INPUT_SLOT,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: TABLE_SLOT,
            },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 4,
            dwords: 4,
            user_data: 4,
            slot: TABLE_SLOT,
        }],
        io: StageIo::Cs(ComputeIo {
            threads: [64, 1, 1],
            rsrc2: 5 << 1,
        }),
        code: words_to_bytes(words),
    }
}

pub(crate) fn build_f16_words_with_dst(prefix: &[u32], inst: &[u32]) -> Vec<u32> {
    let mut w = prefix.to_vec();
    w.push(0xbe85_0380);
    w.push(0xf408_0202);
    w.push(0xfa00_0000);
    w.push(0x7E00_0200);
    w.push(0x7E02_0201);
    w.push(0x7E04_0202);
    w.push(0x7E06_0203);
    w.extend_from_slice(inst);
    w.push((0x38 << 26) | (0x1C << 18) | (1 << 13));
    w.push((0x80 << 24) | (2 << 16) | (3 << 8));
    w.push(0xBF81_0000);
    w
}

pub(crate) fn pack_f16(lo: u16, hi: u16) -> u32 {
    u32::from(lo) | (u32::from(hi) << 16)
}

pub(crate) fn vop1_v3_v0(op: u32) -> Vec<u32> {
    vec![0x7E00_0000 | (3 << 17) | (op << 9) | 256]
}

pub(crate) fn vop2_v3_v0_v1(opcode: u32) -> [u32; 1] {
    [(opcode << 25) | (3 << 17) | (1 << 9) | 256]
}

pub(crate) fn vop3_v3(opcode: u32, opsel: u8, abs: u8, neg: u8, omod: u8, clamp: bool) -> [u32; 2] {
    let w0 = (0x35 << 26)
        | ((opcode & 0x3FF) << 16)
        | (u32::from(clamp) << 15)
        | (u32::from(opsel & 0xF) << 11)
        | (u32::from(abs & 0x7) << 8)
        | 3;
    let w1 = (u32::from(neg & 0x7) << 29) | (u32::from(omod & 0x3) << 27) | (258 << 18) | (257 << 9) | 256;
    [w0, w1]
}

pub(crate) fn vop3_srcs(opcode: u32, src: [u32; 3]) -> [u32; 2] {
    let [w0, w1] = vop3_v3(opcode, 0, 0, 0, 0, false);
    [w0, (w1 & !0x7FF_FFFF) | (src[2] << 18) | (src[1] << 9) | src[0]]
}

pub(crate) fn vop3p_v3(opcode: u32, opsel: u8, opsel_hi: u8, neg: u8, neg_hi: u8, clamp: bool) -> [u32; 2] {
    let w0 = (0x33 << 26)
        | ((opcode & 0x7F) << 16)
        | (u32::from(clamp) << 15)
        | (u32::from((opsel_hi >> 2) & 1) << 14)
        | (u32::from(opsel & 0x7) << 11)
        | (u32::from(neg_hi & 0x7) << 8)
        | 3;
    let w1 = (u32::from(neg & 0x7) << 29)
        | (u32::from(opsel_hi & 0x3) << 27)
        | (258 << 18)
        | (257 << 9)
        | 256;
    [w0, w1]
}

#[derive(Clone, Copy)]
enum EvalVal {
    U32(u32),
    Bool(bool),
    Vec2F32([f32; 2]),
    PairU32([u32; 2]),
    F64(f64),
    Frexp(f64, i32),
    Frexp32(u32, i32),
    F16(u16),
    V2F16([u16; 2]),
}

impl EvalVal {
    fn u32(self) -> u32 {
        match self {
            Self::U32(x) => x,
            _ => panic!("expected u32"),
        }
    }

    fn f32(self) -> f32 {
        f32::from_bits(self.u32())
    }

    fn bool(self) -> bool {
        match self {
            Self::Bool(b) => b,
            _ => panic!("expected bool"),
        }
    }

    fn f64(self) -> f64 {
        match self {
            Self::F64(x) => x,
            _ => panic!("expected f64"),
        }
    }

    fn f16(self) -> u16 {
        match self {
            Self::F16(h) => h,
            _ => panic!("expected f16"),
        }
    }

    fn half_lanes(self) -> ([u16; 2], usize) {
        match self {
            Self::F16(h) => ([h, 0], 1),
            Self::V2F16(v) => (v, 2),
            _ => panic!("expected f16 or v2half"),
        }
    }
}

enum SpvDef {
    U32(u32),
    U64(u64),
    Bool(bool),
    RootConst(usize),
    Param(usize),
    Call(u32, Vec<u32>),
    Op(u16, Vec<u32>),
    ExtInst(u32, Vec<u32>),
    CompositeExtract(u32, u32),
    CompositeConstruct(Vec<u32>),
    Null,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HalfRes {
    F16,
    V2F16,
    F32,
    F64,
    Other,
}

enum FlatDef {
    U32(u32),
    F64(f64),
    Bool(bool),
    Const(EvalVal),
    RootConst(usize),
    Param(usize),
    Call(usize, Vec<usize>),
    CompositeExtract(usize, usize),
    ExtInst(u32, [usize; 4]),
    Op(u16, [usize; 4]),
    CompositeConstruct(Vec<usize>),
    F64Op(u16, [usize; 4], bool),
    F64ExtInst(u32, [usize; 4]),
    HalfOp(u16, [usize; 4], HalfRes),
    HalfExtInst(u32, [usize; 4]),
}

pub(crate) struct Plan {
    steps: Vec<FlatDef>,
    root: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SpvTy {
    Void,
    Bool,
    Int(u32),
    Float(u32),
    Vector(u32, u32),
}

#[derive(Default)]
pub(crate) struct SpvFunc {
    ret_ty: u32,
    fn_ty: u32,
    params: Vec<u32>,
    returns: Vec<u32>,
    stores: Vec<u32>,
    calls: Vec<u32>,
}

pub(crate) const MODE_DENORM_PRESERVE: u32 = 4459;
pub(crate) const MODE_DENORM_FTZ: u32 = 4460;
pub(crate) const MODE_ROUND_RTE: u32 = 4462;
pub(crate) const MODE_ROUND_RTZ: u32 = 4463;

#[derive(Default)]
pub(crate) struct SpvModule {
    entry: u32,
    pub(crate) functions: HashMap<u32, SpvFunc>,
    defs: HashMap<u32, SpvDef>,
    owner: HashMap<u32, u32>,
    result_ty: HashMap<u32, u32>,
    types: HashMap<u32, SpvTy>,
    fn_types: HashMap<u32, (u32, Vec<u32>)>,
    pub(crate) denorm32: EntryFp32Mode,
    pub(crate) rte32: bool,
}

pub(crate) struct SpvCsEval {
    pub(crate) module: SpvModule,
    entry: Plan,
    pub(crate) callees: Vec<Plan>,
    assume_rne32: bool,
}

fn unpack_half_clobber_nan(h: u16) -> f32 {
    if f16_is_nan(h) { f32::from_bits(0x7FC0_0000) } else { host_f16_to_f32(h) }
}

fn clobber_f32_nan(f: f32) -> u32 {
    if f.is_nan() { 0x7FC0_0000 } else { f.to_bits() }
}

pub(crate) fn flush_f32_denorm(f: f32) -> f32 {
    let bits = f.to_bits();
    if (bits & 0x7F80_0000) == 0 { f32::from_bits(bits & 0x8000_0000) } else { f }
}

// Rounds a finite non-zero f32 to 21-bit significand (20 explicit mantissa bits) matching NVIDIA Ada MUFU.EX2/LG2.
pub(crate) fn ada_sfu_round_21bit(x: f32) -> f32 {
    if !x.is_finite() || x == 0.0 {
        return x;
    }
    let bits = x.to_bits();
    let sign = bits & 0x8000_0000;
    let mag = bits & 0x7FFF_FFFF;
    let lsb = (mag >> 3) & 1;
    let rounded = mag.wrapping_add(3).wrapping_add(lsb) & !7;
    if rounded >= 0x7F80_0000 {
        f32::from_bits(sign | 0x7F80_0000)
    } else {
        f32::from_bits(sign | rounded)
    }
}

// Quantizes trig output to 21-bit fixed-point (2^-21 floor) + 21-bit significand matching NVIDIA Ada MUFU.SIN/COS.
pub(crate) fn ada_sfu_trig_21bit(val: f64) -> f32 {
    if !val.is_finite() || val == 0.0 {
        return val as f32;
    }
    const SCALE: f64 = (1u64 << 21) as f64;
    let q = (val * SCALE).round_ties_even() / SCALE;
    let f = if q == 0.0 {
        if val.is_sign_negative() { -0.0f32 } else { 0.0f32 }
    } else {
        q as f32
    };
    ada_sfu_round_21bit(f)
}

pub(crate) fn f32_ulp_dist(a: u32, b: u32) -> u32 {
    if (a & 0x7FFF_FFFF) == 0 && (b & 0x7FFF_FFFF) == 0 {
        return 0;
    }
    let ord = |u: u32| {
        if (u & 0x8000_0000) != 0 {
            0x8000_0000u32.wrapping_sub(u & 0x7FFF_FFFF)
        } else {
            0x8000_0000u32.wrapping_add(u)
        }
    };
    ord(a).abs_diff(ord(b))
}

#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(crate) enum RoundMode {
    #[default]
    Rne,
    TowardNegInf,
    TowardPosInf,
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Fp32EvalCfg {
    pub(crate) ftz: bool,
    pub(crate) fdiv_ulp_err: i32,
    pub(crate) sqrt_ulp_err: i32,
    pub(crate) clobber_nan: bool,
    pub(crate) split_fma: bool,
    pub(crate) round_mode: RoundMode,
    pub(crate) flush_unpack_half: bool,
    pub(crate) poison_glsl_specials: bool,
    pub(crate) early_flush: bool,
    pub(crate) ada_sfu_21bit_trig: bool,
    pub(crate) ada_sfu_21bit_all: bool,
    /// `NMin`, `NMax` and `NClamp` put -0 below +0. Without it a tie returns the second operand, which SPIR-V and Direct3D allow as well.
    pub(crate) ordered_zeros: bool,
}

/// `NMin`/`NMax` on two operands that compare equal, as bits: the 4090's answer (`ordered`) or the second operand.
///
/// Direct3D 11.3 functional spec, 3.1: "min(-0,+0) == min(+0,-0) == -0, and max(-0,+0) == max(+0,-0) == +0 ... D3D11 recommends the IEEE 754R behavior here,
/// but it will not be enforced; it is permissible for the result of comparing zeros to be dependent on the order of parameters".
/// Measured on the RTX 4090, driver 620.85.02, 24 Dec 2026 (`native-compute/float-findings.md`, table A, row "min(+0, -0) / max(+0, -0)": 80000000 / 00000000):
/// all 112 pairs of zeros in 32 bit and all 88 in 16 bit, either operand order, also behind a med3 and in front of a reciprocal. RDNA2's V_MIN and V_MAX order them alike.
/// Another driver may choose otherwise. 64 bit was not measured and keeps the second operand.
fn tied_zero(x: u32, y: u32, max: bool, ordered: bool) -> u32 {
    match (ordered, max) {
        (true, true) => x & y,
        (true, false) => x | y,
        (false, _) => y,
    }
}

fn nminmax_f32(x: f32, y: f32, max: bool, ordered_zeros: bool) -> f32 {
    if x.is_nan() {
        y
    } else if y.is_nan() || (max && x > y) || (!max && x < y) {
        x
    } else if x == 0.0 && y == 0.0 {
        f32::from_bits(tied_zero(x.to_bits(), y.to_bits(), max, ordered_zeros))
    } else {
        y
    }
}

fn perturb_f32_ulp(x: f32, ulp_err: i32) -> f32 {
    if ulp_err == 0 || !x.is_finite() || x == 0.0 {
        return x;
    }
    let bits = x.to_bits();
    let sign = bits & 0x8000_0000;
    let mag = (bits & 0x7FFF_FFFF) as i64;
    let moved = (mag + i64::from(ulp_err)).clamp(0, 0x7F7F_FFFF) as u32;
    f32::from_bits(sign | moved)
}

fn f32_next_down(x: f32) -> f32 {
    if x == 0.0 {
        f32::from_bits(0x8000_0001)
    } else if x > 0.0 {
        f32::from_bits(x.to_bits() - 1)
    } else if x.is_infinite() {
        x
    } else {
        f32::from_bits(x.to_bits() + 1)
    }
}

fn f32_next_up(x: f32) -> f32 {
    -f32_next_down(-x)
}

fn f64_pair_to_f32_rtn(hi: f64, lo: f64) -> f32 {
    let n = hi as f32;
    if n.is_infinite() {
        return if n.is_sign_positive() { f32::MAX } else { f32::NEG_INFINITY };
    }
    let nf = f64::from(n);
    if hi < nf || (hi == nf && lo < 0.0) { f32_next_down(n) } else { n }
}

fn f64_pair_to_f32_mode(hi: f64, lo: f64, mode: RoundMode) -> f32 {
    match mode {
        RoundMode::Rne => {
            let mut z = hi.to_bits();
            if lo != 0.0 && (z & 1) == 0 {
                z = if hi.is_sign_negative() == (lo < 0.0) { z + 1 } else { z - 1 };
            }
            f64::from_bits(z) as f32
        }
        RoundMode::TowardNegInf => f64_pair_to_f32_rtn(hi, lo),
        RoundMode::TowardPosInf => -f64_pair_to_f32_rtn(-hi, -lo),
    }
}

pub(crate) fn f32_add_mode(x: f32, y: f32, mode: RoundMode) -> f32 {
    if mode == RoundMode::Rne || !x.is_finite() || !y.is_finite() {
        return x + y;
    }
    let (a, b) = (f64::from(x), f64::from(y));
    let hi = a + b;
    let v = hi - a;
    let lo = (a - (hi - v)) + (b - v);
    if hi == 0.0 && lo == 0.0 {
        return match mode {
            RoundMode::TowardNegInf => {
                if x == 0.0 && y == 0.0 && !x.is_sign_negative() && !y.is_sign_negative() {
                    0.0
                } else {
                    -0.0
                }
            }
            RoundMode::TowardPosInf => {
                if x == 0.0 && y == 0.0 && x.is_sign_negative() && y.is_sign_negative() {
                    -0.0
                } else {
                    0.0
                }
            }
            RoundMode::Rne => unreachable!(),
        };
    }
    f64_pair_to_f32_mode(hi, lo, mode)
}

fn f32_sub_mode(x: f32, y: f32, mode: RoundMode) -> f32 {
    if mode == RoundMode::Rne || !x.is_finite() || !y.is_finite() {
        return x - y;
    }
    f32_add_mode(x, -y, mode)
}

fn f32_mul_mode(x: f32, y: f32, mode: RoundMode) -> f32 {
    if mode == RoundMode::Rne || !x.is_finite() || !y.is_finite() {
        return x * y;
    }
    let exact = f64::from(x) * f64::from(y);
    if exact == 0.0 {
        return x * y;
    }
    f64_pair_to_f32_mode(exact, 0.0, mode)
}

fn f32_fma_mode(x: f32, y: f32, z: f32, mode: RoundMode) -> f32 {
    if mode == RoundMode::Rne || !x.is_finite() || !y.is_finite() || !z.is_finite() {
        return x.mul_add(y, z);
    }
    let p = f64::from(x) * f64::from(y);
    let c = f64::from(z);
    let hi = p + c;
    let v = hi - p;
    let lo = (p - (hi - v)) + (c - v);
    if hi == 0.0 && lo == 0.0 {
        let p_neg = x.is_sign_negative() != y.is_sign_negative();
        let c_neg = z.is_sign_negative();
        return match mode {
            RoundMode::TowardNegInf => {
                if p == 0.0 && c == 0.0 && !p_neg && !c_neg { 0.0 } else { -0.0 }
            }
            RoundMode::TowardPosInf => {
                if p == 0.0 && c == 0.0 && p_neg && c_neg { -0.0 } else { 0.0 }
            }
            RoundMode::Rne => unreachable!(),
        };
    }
    f64_pair_to_f32_mode(hi, lo, mode)
}

fn f32_div_mode(x: f32, y: f32, mode: RoundMode) -> f32 {
    if mode == RoundMode::Rne || !x.is_finite() || !y.is_finite() || y == 0.0 || x == 0.0 {
        return x / y;
    }
    let n = (f64::from(x) / f64::from(y)) as f32;
    if n.is_infinite() {
        return match (mode, n.is_sign_positive()) {
            (RoundMode::TowardNegInf, true) => f32::MAX,
            (RoundMode::TowardPosInf, false) => -f32::MAX,
            _ => n,
        };
    }
    let prod = f64::from(n) * f64::from(y);
    let xf = f64::from(x);
    let y_pos = y > 0.0;
    let q_lt_n = if y_pos { xf < prod } else { xf > prod };
    let q_gt_n = if y_pos { xf > prod } else { xf < prod };
    match mode {
        RoundMode::Rne => unreachable!(),
        RoundMode::TowardNegInf => if q_lt_n { f32_next_down(n) } else { n },
        RoundMode::TowardPosInf => if q_gt_n { f32_next_up(n) } else { n },
    }
}

fn f32_sqrt_mode(x: f32, mode: RoundMode) -> f32 {
    if mode == RoundMode::Rne || !x.is_finite() || x <= 0.0 {
        return x.sqrt();
    }
    let n = (f64::from(x).sqrt()) as f32;
    let sq = f64::from(n) * f64::from(n);
    let xf = f64::from(x);
    match mode {
        RoundMode::Rne => unreachable!(),
        RoundMode::TowardNegInf => if sq > xf { f32_next_down(n) } else { n },
        RoundMode::TowardPosInf => if sq < xf { f32_next_up(n) } else { n },
    }
}

fn f32_from_i32_mode(v: i32, mode: RoundMode) -> f32 {
    if mode == RoundMode::Rne || v == 0 {
        return v as f32;
    }
    f64_pair_to_f32_mode(f64::from(v), 0.0, mode)
}

fn eval_f32_op(opc: u16, x: f32, y: f32) -> u32 {
    let r = match opc {
        op::F_ADD => x + y,
        op::F_SUB => x - y,
        op::F_MUL => x * y,
        _ => unreachable!(),
    };
    clobber_f32_nan(r)
}

impl SpvModule {
    fn parse(words: &[u32]) -> Result<Self, String> {
        let mut m = Self::default();
        let mut entry = None;
        let mut pc_vars = HashSet::new();
        let mut fn_vars = HashSet::new();
        let mut pc_ptrs = HashMap::new();
        let mut cur: Option<(u32, SpvFunc)> = None;
        let mut denorm = HashMap::new();
        let mut rounding = HashMap::new();
        let inputs = input_root();
        let mut i = 5usize;
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            let opc = (words[i] & 0xFFFF) as u16;
            if wc == 0 || i + wc > words.len() {
                return Err(format!("malformed instruction at word {i}"));
            }
            let w = &words[i + 1..i + wc];
            i += wc;
            let owner = cur.as_ref().map(|(fid, _)| *fid);
            match opc {
                op::ENTRY_POINT if w.len() >= 2 => entry = Some(w[1]),
                op::EXECUTION_MODE if w.len() >= 3 && Some(w[0]) == entry => {
                    let modes = match w[1] {
                        MODE_DENORM_PRESERVE | MODE_DENORM_FTZ => &mut denorm,
                        MODE_ROUND_RTE | MODE_ROUND_RTZ => &mut rounding,
                        _ => continue,
                    };
                    if modes.insert(w[2], w[1]).is_some() {
                        return Err(format!("conflicting float controls for width {}", w[2]));
                    }
                }
                op::TYPE_VOID => {
                    m.types.insert(w[0], SpvTy::Void);
                }
                op::TYPE_BOOL => {
                    m.types.insert(w[0], SpvTy::Bool);
                }
                op::TYPE_INT if w.len() >= 2 => {
                    m.types.insert(w[0], SpvTy::Int(w[1]));
                }
                op::TYPE_FLOAT if w.len() >= 2 => {
                    m.types.insert(w[0], SpvTy::Float(w[1]));
                }
                op::TYPE_VECTOR if w.len() >= 3 => {
                    m.types.insert(w[0], SpvTy::Vector(w[1], w[2]));
                }
                op::CONSTANT_NULL if w.len() == 2 => m.define(None, w[0], w[1], SpvDef::Null),
                op::CONSTANT_COMPOSITE if w.len() >= 3 => {
                    m.define(None, w[0], w[1], SpvDef::CompositeConstruct(w[2..].to_vec()))
                }
                op::TYPE_FUNCTION if w.len() >= 2 => {
                    m.fn_types.insert(w[0], (w[1], w[2..].to_vec()));
                }
                op::VARIABLE if w.len() >= 3 => {
                    if w[2] == types::storage::PUSH_CONSTANT {
                        pc_vars.insert(w[1]);
                    } else if w[2] == types::storage::FUNCTION {
                        fn_vars.insert(w[1]);
                    }
                }
                op::CONSTANT if w.len() == 3 => m.define(None, w[0], w[1], SpvDef::U32(w[2])),
                op::CONSTANT if w.len() == 4 => {
                    m.define(None, w[0], w[1], SpvDef::U64(u64::from(w[2]) | (u64::from(w[3]) << 32)))
                }
                op::CONSTANT_TRUE if w.len() == 2 => m.define(None, w[0], w[1], SpvDef::Bool(true)),
                op::CONSTANT_FALSE if w.len() == 2 => m.define(None, w[0], w[1], SpvDef::Bool(false)),
                op::FUNCTION if w.len() >= 4 => {
                    if cur.is_some() {
                        return Err(format!("OpFunction %{} inside a function", w[1]));
                    }
                    let f = SpvFunc { ret_ty: w[0], fn_ty: w[3], ..SpvFunc::default() };
                    cur = Some((w[1], f));
                }
                op::FUNCTION_END => {
                    let (fid, f) = cur.take().ok_or("OpFunctionEnd outside a function")?;
                    m.functions.insert(fid, f);
                }
                _ if owner.is_none() => {}
                op::FUNCTION_PARAMETER if w.len() >= 2 => {
                    let f = &mut cur.as_mut().expect("inside a function").1;
                    let k = f.params.len();
                    f.params.push(w[0]);
                    m.define(owner, w[0], w[1], SpvDef::Param(k));
                }
                op::ACCESS_CHAIN if w.len() >= 5 && pc_vars.contains(&w[2]) => {
                    if let Some(&SpvDef::U32(idx)) = m.defs.get(&w[4])
                        && let Some(input) = (0..INPUTS.into()).find(|&k| inputs.word(k).map(u32::from) == Some(idx))
                    {
                        pc_ptrs.insert(w[1], input as usize);
                    }
                }
                op::LOAD if w.len() >= 3 => {
                    if let Some(&slot) = pc_ptrs.get(&w[2]) {
                        m.define(owner, w[0], w[1], SpvDef::RootConst(slot));
                    }
                }
                op::STORE if w.len() >= 2 && !fn_vars.contains(&w[0]) => {
                    cur.as_mut().expect("inside a function").1.stores.push(w[1]);
                }
                op::RETURN_VALUE if !w.is_empty() => {
                    cur.as_mut().expect("inside a function").1.returns.push(w[0]);
                }
                op::FUNCTION_CALL if w.len() >= 3 => {
                    cur.as_mut().expect("inside a function").1.calls.push(w[1]);
                    m.define(owner, w[0], w[1], SpvDef::Call(w[2], w[3..].to_vec()));
                }
                op::EXT_INST if w.len() >= 5 => {
                    m.define(owner, w[0], w[1], SpvDef::ExtInst(w[3], w[4..].to_vec()));
                }
                op::COMPOSITE_EXTRACT if w.len() >= 4 => {
                    m.define(owner, w[0], w[1], SpvDef::CompositeExtract(w[2], w[3]));
                }
                op::COMPOSITE_CONSTRUCT if w.len() >= 3 => {
                    m.define(owner, w[0], w[1], SpvDef::CompositeConstruct(w[2..].to_vec()));
                }
                op::BITCAST
                | op::BITWISE_AND
                | op::BITWISE_OR
                | op::BITWISE_XOR
                | op::NOT
                | op::BIT_FIELD_INSERT
                | op::BIT_FIELD_U_EXTRACT
                | op::SHIFT_LEFT_LOGICAL
                | op::SHIFT_RIGHT_LOGICAL
                | op::SHIFT_RIGHT_ARITHMETIC
                | op::I_ADD
                | op::I_SUB
                | op::I_MUL
                | op::I_ADD_CARRY
                | op::I_SUB_BORROW
                | op::U_MUL_EXTENDED
                | op::I_EQUAL
                | op::I_NOT_EQUAL
                | op::U_GREATER_THAN
                | op::U_GREATER_THAN_EQUAL
                | op::U_LESS_THAN
                | op::U_LESS_THAN_EQUAL
                | op::LOGICAL_AND
                | op::LOGICAL_OR
                | op::LOGICAL_NOT
                | op::LOGICAL_EQUAL
                | op::LOGICAL_NOT_EQUAL
                | op::SELECT
                | op::F_ADD
                | op::F_SUB
                | op::F_MUL
                | op::F_DIV
                | op::F_NEGATE
                | op::F_ORD_EQUAL
                | op::F_ORD_NOT_EQUAL
                | op::F_ORD_LESS_THAN
                | op::F_ORD_LESS_THAN_EQUAL
                | op::F_ORD_GREATER_THAN
                | op::F_ORD_GREATER_THAN_EQUAL
                | op::F_UNORD_EQUAL
                | op::F_UNORD_NOT_EQUAL
                | op::F_UNORD_LESS_THAN
                | op::F_UNORD_LESS_THAN_EQUAL
                | op::F_UNORD_GREATER_THAN
                | op::F_UNORD_GREATER_THAN_EQUAL
                | op::IS_NAN
                | op::IS_INF
                | op::CONVERT_S_TO_F
                | op::CONVERT_U_TO_F
                | op::CONVERT_F_TO_U
                | op::CONVERT_F_TO_S
                | op::F_CONVERT
                    if w.len() >= 3 =>
                {
                    m.define(owner, w[0], w[1], SpvDef::Op(opc, w[2..].to_vec()));
                }
                _ => {}
            }
        }
        if let Some((fid, _)) = cur {
            return Err(format!("OpFunction %{fid} has no OpFunctionEnd"));
        }
        m.entry = entry.ok_or("no OpEntryPoint")?;
        if !m.functions.contains_key(&m.entry) {
            return Err(format!("entry point %{} has no body", m.entry));
        }
        m.denorm32 = match denorm.get(&32) {
            None => EntryFp32Mode::Unconstrained,
            Some(&MODE_DENORM_FTZ) => EntryFp32Mode::FlushToZero,
            Some(_) => EntryFp32Mode::Preserve,
        };
        m.rte32 = match rounding.get(&32) {
            None => false,
            Some(&MODE_ROUND_RTE) => true,
            Some(_) => return Err("RoundingModeRTZ 32 is outside the evaluator's host model".into()),
        };
        Ok(m)
    }

    fn define(&mut self, owner: Option<u32>, ty: u32, id: u32, def: SpvDef) {
        self.result_ty.insert(id, ty);
        if let Some(f) = owner {
            self.owner.insert(id, f);
        }
        self.defs.insert(id, def);
    }

    fn scalar_value_ty(&self, ty: u32) -> bool {
        matches!(self.types.get(&ty), Some(SpvTy::Bool | SpvTy::Int(32) | SpvTy::Float(32 | 64)))
    }

    fn is_f64(&self, id: u32) -> bool {
        self.result_ty.get(&id).and_then(|t| self.types.get(t)) == Some(&SpvTy::Float(64))
    }

    fn half_res(&self, id: u32) -> HalfRes {
        match self.result_ty.get(&id).and_then(|t| self.types.get(t)) {
            Some(SpvTy::Float(16)) => HalfRes::F16,
            Some(&SpvTy::Vector(e, 2)) if self.types.get(&e) == Some(&SpvTy::Float(16)) => HalfRes::V2F16,
            Some(SpvTy::Float(32)) => HalfRes::F32,
            Some(SpvTy::Float(64)) => HalfRes::F64,
            _ => HalfRes::Other,
        }
    }

    fn is_half(&self, id: u32) -> bool {
        matches!(self.half_res(id), HalfRes::F16 | HalfRes::V2F16)
    }

    fn store_value(&self) -> Result<u32, String> {
        let entry = &self.functions[&self.entry];
        if let Some(&v) = entry.stores.last() {
            return Ok(v);
        }
        entry
            .calls
            .iter()
            .rev()
            .find_map(|call| {
                let SpvDef::Call(callee, args) = &self.defs[call] else {
                    return None;
                };
                let f = self.functions.get(callee)?;
                if self.types.get(&f.ret_ty) != Some(&SpvTy::Void) {
                    return None;
                }
                f.stores.iter().rev().find_map(|v| match self.defs.get(v) {
                    Some(&SpvDef::Param(k)) => args.get(k).copied(),
                    _ => None,
                })
            })
            .ok_or_else(|| "entry has no output store".to_string())
    }

    fn is_math_helper(&self, f: &SpvFunc) -> bool {
        f.stores.is_empty() && self.scalar_value_ty(f.ret_ty) && f.params.iter().all(|&t| self.scalar_value_ty(t))
    }

    pub(crate) fn math_helpers(&self) -> usize {
        self.functions.iter().filter(|&(&id, f)| id != self.entry && self.is_math_helper(f)).count()
    }

    pub(crate) fn math_helper_calls(&self) -> Vec<(u32, u32)> {
        self.functions[&self.entry]
            .calls
            .iter()
            .filter_map(|call| match &self.defs[call] {
                SpvDef::Call(callee, _) if self.functions.get(callee).is_some_and(|f| self.is_math_helper(f)) => {
                    Some((*call, *callee))
                }
                _ => None,
            })
            .collect()
    }
}

struct PlanBuilder<'m> {
    m: &'m SpvModule,
    callee_slot: HashMap<u32, usize>,
    callees: Vec<Plan>,
    active: Vec<u32>,
}

impl PlanBuilder<'_> {
    fn plan(&mut self, func: u32, root: u32) -> Result<Plan, String> {
        let mut slot_of = HashMap::new();
        let mut steps = Vec::new();
        let root = self.flatten(func, root, &mut slot_of, &mut steps)?;
        Ok(Plan { steps, root })
    }

    fn flatten_args(
        &mut self,
        func: u32,
        args: &[u32],
        slot_of: &mut HashMap<u32, usize>,
        steps: &mut Vec<FlatDef>,
    ) -> Result<[usize; 4], String> {
        if args.len() > 4 {
            return Err(format!("{} operands exceed the evaluator's four", args.len()));
        }
        let mut slots = [0usize; 4];
        for (dst, &src) in slots.iter_mut().zip(args) {
            *dst = self.flatten(func, src, slot_of, steps)?;
        }
        Ok(slots)
    }

    fn flatten(
        &mut self,
        func: u32,
        id: u32,
        slot_of: &mut HashMap<u32, usize>,
        steps: &mut Vec<FlatDef>,
    ) -> Result<usize, String> {
        if let Some(&s) = slot_of.get(&id) {
            return Ok(s);
        }
        let m = self.m;
        let def = m.defs.get(&id).ok_or_else(|| format!("missing SPIR-V definition for %{id}"))?;
        if let Some(&owner) = m.owner.get(&id)
            && owner != func
        {
            return Err(format!("%{id} of function %{owner} is used by function %{func}"));
        }
        let half = |a: &[u32]| m.is_half(id) || a.iter().any(|&x| m.is_half(x));
        let flat = match def {
            SpvDef::U32(v) if m.half_res(id) == HalfRes::F16 => FlatDef::Const(EvalVal::F16(*v as u16)),
            SpvDef::U32(v) => FlatDef::U32(*v),
            SpvDef::Null => FlatDef::Const(match m.half_res(id) {
                HalfRes::F16 => EvalVal::F16(0),
                HalfRes::V2F16 => EvalVal::V2F16([0; 2]),
                HalfRes::F32 => EvalVal::U32(0),
                HalfRes::F64 => EvalVal::F64(0.0),
                HalfRes::Other => return Err(format!("OpConstantNull %{id} of an unevaluated type")),
            }),
            SpvDef::U64(v) if m.is_f64(id) => FlatDef::F64(f64::from_bits(*v)),
            SpvDef::U64(_) => return Err(format!("64-bit integer constant %{id} is outside the evaluator")),
            SpvDef::Bool(b) => FlatDef::Bool(*b),
            SpvDef::RootConst(_) if func != m.entry => {
                return Err(format!("helper %{func} reads push constants"));
            }
            SpvDef::RootConst(slot) => FlatDef::RootConst(*slot),
            SpvDef::Param(k) => FlatDef::Param(*k),
            SpvDef::CompositeExtract(src, idx) => {
                FlatDef::CompositeExtract(self.flatten(func, *src, slot_of, steps)?, *idx as usize)
            }
            SpvDef::CompositeConstruct(args) => {
                let mut parts = Vec::with_capacity(args.len());
                for &arg in args {
                    parts.push(self.flatten(func, arg, slot_of, steps)?);
                }
                FlatDef::CompositeConstruct(parts)
            }
            SpvDef::ExtInst(ext, args) if half(args.as_slice()) => {
                FlatDef::HalfExtInst(*ext, self.flatten_args(func, args, slot_of, steps)?)
            }
            SpvDef::ExtInst(ext, args) if m.is_f64(id) || args.iter().any(|&a| m.is_f64(a)) => {
                FlatDef::F64ExtInst(*ext, self.flatten_args(func, args, slot_of, steps)?)
            }
            SpvDef::ExtInst(ext, args) => FlatDef::ExtInst(*ext, self.flatten_args(func, args, slot_of, steps)?),
            SpvDef::Op(opc, args) if half(args.as_slice()) => {
                FlatDef::HalfOp(*opc, self.flatten_args(func, args, slot_of, steps)?, m.half_res(id))
            }
            SpvDef::Op(opc, args) if m.is_f64(id) || args.iter().any(|&a| m.is_f64(a)) => {
                FlatDef::F64Op(*opc, self.flatten_args(func, args, slot_of, steps)?, m.is_f64(id))
            }
            SpvDef::Op(opc, args) => FlatDef::Op(*opc, self.flatten_args(func, args, slot_of, steps)?),
            SpvDef::Call(callee, args) => {
                let index = self.callee(id, *callee, args)?;
                let mut frame = Vec::with_capacity(args.len());
                for &arg in args {
                    frame.push(self.flatten(func, arg, slot_of, steps)?);
                }
                FlatDef::Call(index, frame)
            }
        };
        let s = steps.len();
        steps.push(flat);
        slot_of.insert(id, s);
        Ok(s)
    }

    fn callee(&mut self, call: u32, callee: u32, args: &[u32]) -> Result<usize, String> {
        let m = self.m;
        if self.active.contains(&callee) {
            return Err(format!("recursive call %{call} to %{callee}"));
        }
        let f = m.functions.get(&callee).ok_or_else(|| format!("call %{call} to unknown function %{callee}"))?;
        let (ret, params) = m
            .fn_types
            .get(&f.fn_ty)
            .ok_or_else(|| format!("%{callee} has unknown signature %{}", f.fn_ty))?;
        if *ret != f.ret_ty || *params != f.params {
            return Err(format!("%{callee} disagrees with its signature %{}", f.fn_ty));
        }
        if let Some(t) = std::iter::once(ret).chain(params).find(|&&t| !m.scalar_value_ty(t)) {
            return Err(format!("%{callee} signature has unsupported type %{t}"));
        }
        if m.result_ty.get(&call) != Some(ret) {
            return Err(format!("call %{call} result type differs from %{callee}"));
        }
        if args.len() != params.len() {
            return Err(format!("call %{call} passes {} arguments to {} parameters", args.len(), params.len()));
        }
        if let Some((a, p)) = args.iter().zip(params).find(|&(a, p)| m.result_ty.get(a) != Some(p)) {
            return Err(format!("call %{call} argument %{a} is not of type %{p}"));
        }
        if !f.stores.is_empty() {
            return Err(format!("helper %{callee} has side effects"));
        }
        if let Some(&slot) = self.callee_slot.get(&callee) {
            return Ok(slot);
        }
        let &[ret_val] = f.returns.as_slice() else {
            return Err(format!("helper %{callee} has {} OpReturnValue", f.returns.len()));
        };
        self.active.push(callee);
        let plan = self.plan(callee, ret_val);
        self.active.pop();
        self.callees.push(plan?);
        self.callee_slot.insert(callee, self.callees.len() - 1);
        Ok(self.callees.len() - 1)
    }
}

impl SpvCsEval {
    pub(crate) fn parse(words: &[u32]) -> Self {
        Self::try_parse(words).unwrap_or_else(|e| panic!("SPIR-V evaluator: {e}"))
    }

    pub(crate) fn try_parse(words: &[u32]) -> Result<Self, String> {
        let module = SpvModule::parse(words)?;
        let root = module.store_value()?;
        Self::with_root(module, root)
    }

    pub(crate) fn try_parse_value(words: &[u32], id: u32) -> Result<Self, String> {
        Self::with_root(SpvModule::parse(words)?, id)
    }

    fn with_root(module: SpvModule, root: u32) -> Result<Self, String> {
        let mut b = PlanBuilder {
            m: &module,
            callee_slot: HashMap::new(),
            callees: Vec::new(),
            active: vec![module.entry],
        };
        let entry = b.plan(module.entry, root)?;
        let callees = b.callees;
        Ok(Self { module, entry, callees, assume_rne32: false })
    }

    pub(crate) fn with_float_contract(mut self, float: FloatContract) -> Self {
        self.assume_rne32 = float == FloatContract::NvObservation;
        self
    }

    fn run(
        &self,
        plan: &Plan,
        frame: &[EvalVal],
        inputs: [u32; 4],
        step: &mut dyn FnMut(&FlatDef, &[EvalVal]) -> EvalVal,
    ) -> EvalVal {
        let mut vals: Vec<EvalVal> = Vec::with_capacity(plan.steps.len());
        for def in &plan.steps {
            let v = match def {
                FlatDef::U32(v) => EvalVal::U32(*v),
                FlatDef::F64(x) => EvalVal::F64(*x),
                FlatDef::Bool(b) => EvalVal::Bool(*b),
                FlatDef::Const(v) => *v,
                FlatDef::RootConst(rc) => EvalVal::U32(inputs[*rc]),
                FlatDef::Param(k) => frame[*k],
                FlatDef::Call(callee, args) => {
                    let callee_frame: Vec<EvalVal> = args.iter().map(|&s| vals[s]).collect();
                    self.run(&self.callees[*callee], &callee_frame, inputs, step)
                }
                FlatDef::CompositeExtract(src, idx) => match vals[*src] {
                    EvalVal::Vec2F32(v) => EvalVal::U32(v[*idx].to_bits()),
                    EvalVal::PairU32(p) => EvalVal::U32(p[*idx]),
                    EvalVal::V2F16(h) => EvalVal::F16(h[*idx]),
                    EvalVal::Frexp(m, _) if *idx == 0 => EvalVal::F64(m),
                    EvalVal::Frexp(_, e) | EvalVal::Frexp32(_, e) if *idx == 1 => EvalVal::U32(e as u32),
                    EvalVal::Frexp32(m, _) if *idx == 0 => EvalVal::U32(m),
                    _ => panic!("expected composite value for CompositeExtract"),
                },
                FlatDef::CompositeConstruct(parts) => match (parts.as_slice(), parts.first().map(|&p| vals[p])) {
                    (&[lo, hi], Some(EvalVal::F16(_))) => EvalVal::V2F16([vals[lo].f16(), vals[hi].f16()]),
                    (&[lo, hi], _) => EvalVal::PairU32([vals[lo].u32(), vals[hi].u32()]),
                    _ => panic!("only two-lane composites are evaluated"),
                },
                FlatDef::F64Op(..) | FlatDef::F64ExtInst(..) => step_f64(def, &vals),
                FlatDef::ExtInst(..) | FlatDef::Op(..) | FlatDef::HalfOp(..) | FlatDef::HalfExtInst(..) => {
                    step(def, &vals)
                }
            };
            vals.push(v);
        }
        vals[plan.root]
    }

    pub(crate) fn eval(&self, inputs: [u32; 4]) -> u32 {
        self.run(&self.entry, &[], inputs, &mut step_ieee).u32()
    }

    pub(crate) fn eval_f32(&self, inputs: [u32; 4], cfg: Fp32EvalCfg) -> u32 {
        self.run(&self.entry, &[], inputs, &mut |def, vals| step_f32(def, vals, cfg)).u32()
    }

    // Target hardware keeps denormals when Unconstrained and models 21-bit Ada SFU precision on native GLSL trig/exp2/log2.
    pub(crate) fn host_cfgs(&self, base: Fp32EvalCfg) -> Vec<(String, Fp32EvalCfg)> {
        let denorm: &[(&str, bool, bool)] = match self.module.denorm32 {
            EntryFp32Mode::Preserve | EntryFp32Mode::Unconstrained => &[("preserve", false, false)],
            EntryFp32Mode::FlushToZero => &[("ftz", true, false)],
        };
        let rounding: &[RoundMode] = if self.module.rte32 || self.assume_rne32 {
            &[RoundMode::Rne]
        } else {
            &[RoundMode::Rne, RoundMode::TowardNegInf, RoundMode::TowardPosInf]
        };
        let ada_sfu_21bit_all = base.ada_sfu_21bit_all || self.assume_rne32;
        // `NvObservation` is built for the card as measured; `Exact` may not rely on which zero a host picks.
        let ordered_zeros = base.ordered_zeros || self.assume_rne32;
        denorm
            .iter()
            .flat_map(|&(name, ftz, early_flush)| {
                rounding.iter().map(move |&round_mode| {
                    let cfg = Fp32EvalCfg {
                        ftz,
                        early_flush,
                        round_mode,
                        ada_sfu_21bit_trig: true,
                        ada_sfu_21bit_all,
                        ordered_zeros,
                        ..base
                    };
                    (format!("{name}/{round_mode:?}"), cfg)
                })
            })
            .collect()
    }

    pub(crate) fn eval_host(&self, inputs: [u32; 4], base: Fp32EvalCfg) -> Vec<(String, u32)> {
        self.host_cfgs(base)
            .into_iter()
            .map(|(label, cfg)| (label, self.eval_f32(inputs, cfg)))
            .collect()
    }
}

fn ldexp_f64(x: f64, e: i32) -> f64 {
    let (m, ex) = frexp_f64(x);
    if m == 0.0 || !m.is_finite() {
        return x;
    }
    let t = ex.saturating_add(e);
    if t > 1024 {
        m * f64::INFINITY
    } else if t >= -1021 {
        m * 2f64.powi(t)
    } else {
        m * 2f64.powi(-1000) * 2f64.powi(t.max(-1100) + 1000)
    }
}

fn frexp_f64(x: f64) -> (f64, i32) {
    if x == 0.0 || !x.is_finite() {
        return (x, 0);
    }
    let (x, bias) = if x.abs() < f64::MIN_POSITIVE { (x * 2f64.powi(64), 64) } else { (x, 0) };
    let bits = x.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i32;
    let m = f64::from_bits((bits & !(0x7ffu64 << 52)) | (1022u64 << 52));
    (m, exp - 1022 - bias)
}

fn f64_cmp(opc: u16, x: f64, y: f64) -> bool {
    let unordered = x.is_nan() || y.is_nan();
    let ordered = match opc {
        op::F_ORD_EQUAL | op::F_UNORD_EQUAL => x == y,
        op::F_ORD_NOT_EQUAL | op::F_UNORD_NOT_EQUAL => x != y,
        op::F_ORD_LESS_THAN | op::F_UNORD_LESS_THAN => x < y,
        op::F_ORD_LESS_THAN_EQUAL | op::F_UNORD_LESS_THAN_EQUAL => x <= y,
        op::F_ORD_GREATER_THAN | op::F_UNORD_GREATER_THAN => x > y,
        op::F_ORD_GREATER_THAN_EQUAL | op::F_UNORD_GREATER_THAN_EQUAL => x >= y,
        other => panic!("not a float compare {other}"),
    };
    let unord = matches!(
        opc,
        op::F_UNORD_EQUAL
            | op::F_UNORD_NOT_EQUAL
            | op::F_UNORD_LESS_THAN
            | op::F_UNORD_LESS_THAN_EQUAL
            | op::F_UNORD_GREATER_THAN
            | op::F_UNORD_GREATER_THAN_EQUAL
    );
    if unordered { unord } else { ordered }
}

fn step_f64(def: &FlatDef, vals: &[EvalVal]) -> EvalVal {
    let r = step_f64_exact(def, vals);
    let passthrough = matches!(*def, FlatDef::F64Op(op::SELECT | op::BITCAST | op::F_NEGATE, ..))
        || matches!(*def, FlatDef::F64ExtInst(glsl_op::F_ABS, _));
    match r {
        EvalVal::F64(x) if x.is_nan() && !passthrough => EvalVal::F64(f64::from_bits(0xFFF7_FFFF_DEAD_BEEF)),
        r => r,
    }
}

fn step_f64_exact(def: &FlatDef, vals: &[EvalVal]) -> EvalVal {
    let nmin = |x: f64, y: f64| if x.is_nan() { y } else if y.is_nan() || x < y { x } else { y };
    let nmax = |x: f64, y: f64| if x.is_nan() { y } else if y.is_nan() || x > y { x } else { y };
    match *def {
        FlatDef::F64ExtInst(ext, a) => {
            let x = |i: usize| vals[a[i]].f64();
            match ext {
                glsl_op::F_ABS => EvalVal::F64(x(0).abs()),
                glsl_op::FLOOR => EvalVal::F64(x(0).floor()),
                glsl_op::CEIL => EvalVal::F64(x(0).ceil()),
                glsl_op::TRUNC => EvalVal::F64(x(0).trunc()),
                glsl_op::ROUND_EVEN => EvalVal::F64(x(0).round_ties_even()),
                glsl_op::FRACT => EvalVal::F64(x(0) - x(0).floor()),
                glsl_op::SQRT => EvalVal::F64(x(0).sqrt()),
                glsl_op::INVERSE_SQRT => EvalVal::F64(1.0 / x(0).sqrt()),
                glsl_op::FMA => EvalVal::F64(x(0).mul_add(x(1), x(2))),
                glsl_op::N_MIN | glsl_op::F_MIN => EvalVal::F64(nmin(x(0), x(1))),
                glsl_op::N_MAX | glsl_op::F_MAX => EvalVal::F64(nmax(x(0), x(1))),
                glsl_op::N_CLAMP | glsl_op::F_CLAMP => EvalVal::F64(nmin(nmax(x(0), x(1)), x(2))),
                glsl_op::LDEXP => EvalVal::F64(ldexp_f64(x(0), vals[a[1]].u32() as i32)),
                glsl_op::FREXP_STRUCT => {
                    let (m, e) = frexp_f64(x(0));
                    EvalVal::Frexp(m, e)
                }
                other => panic!("unexpected f64 GLSL ext op {other}"),
            }
        }
        FlatDef::F64Op(opc, a, res64) => {
            let x = |i: usize| vals[a[i]].f64();
            match opc {
                op::F_ADD => EvalVal::F64(x(0) + x(1)),
                op::F_SUB => EvalVal::F64(x(0) - x(1)),
                op::F_MUL => EvalVal::F64(x(0) * x(1)),
                op::F_DIV => EvalVal::F64(x(0) / x(1)),
                op::F_NEGATE => EvalVal::F64(-x(0)),
                op::IS_NAN => EvalVal::Bool(x(0).is_nan()),
                op::IS_INF => EvalVal::Bool(x(0).is_infinite()),
                op::SELECT => if vals[a[0]].bool() { vals[a[1]] } else { vals[a[2]] },
                op::BITCAST => match vals[a[0]] {
                    EvalVal::PairU32([lo, hi]) if res64 => {
                        EvalVal::F64(f64::from_bits(u64::from(lo) | (u64::from(hi) << 32)))
                    }
                    EvalVal::F64(v) if !res64 => {
                        let b = v.to_bits();
                        EvalVal::PairU32([b as u32, (b >> 32) as u32])
                    }
                    _ => panic!("f64 bitcast between unsupported shapes"),
                },
                op::CONVERT_U_TO_F if res64 => EvalVal::F64(f64::from(vals[a[0]].u32())),
                op::CONVERT_S_TO_F if res64 => EvalVal::F64(f64::from(vals[a[0]].u32() as i32)),
                op::CONVERT_F_TO_U => EvalVal::U32(x(0) as u32),
                op::CONVERT_F_TO_S => EvalVal::U32(x(0) as i32 as u32),
                op::F_CONVERT if res64 => EvalVal::F64(f64::from(vals[a[0]].f32())),
                op::F_CONVERT => EvalVal::U32((x(0) as f32).to_bits()),
                opc if (op::F_ORD_EQUAL..=op::F_UNORD_GREATER_THAN_EQUAL).contains(&opc) => {
                    EvalVal::Bool(f64_cmp(opc, x(0), x(1)))
                }
                other => panic!("unexpected f64 SPIR-V op {other}"),
            }
        }
        _ => unreachable!("step_f64 evaluates f64-typed ops only"),
    }
}

fn f64_to_f16_rne(x: f64) -> u16 {
    let sign = if x.is_sign_negative() { 0x8000u16 } else { 0 };
    let a = x.abs();
    if a.is_nan() {
        return sign | 0x7E00 | ((x.to_bits() >> 42) as u16 & 0x3FF);
    }
    if a.is_infinite() {
        return sign | 0x7C00;
    }
    if a < 2f64.powi(-14) {
        return sign | (a * 2f64.powi(24)).round_ties_even() as u16;
    }
    let mut e = frexp_f64(a).1 - 1;
    let mut r = (a * 2f64.powi(10 - e)).round_ties_even();
    if r >= 2048.0 {
        r = 1024.0;
        e += 1;
    }
    if e > 15 {
        return sign | 0x7C00;
    }
    sign | (((e + 15) as u16) << 10) | (r as u16 - 1024)
}

fn half_fma(a: u16, b: u16, c: u16) -> u16 {
    let r = oracle_fma_f16(a, b, c, false);
    if f16_is_nan(r) { 0x7FFF } else { r }
}

fn half_nminmax(x: u16, y: u16, max: bool, ordered_zeros: bool) -> u16 {
    let (wx, wy) = (host_f16_to_f32(x), host_f16_to_f32(y));
    if f16_is_nan(x) {
        y
    } else if f16_is_nan(y) || (max && wx > wy) || (!max && wx < wy) {
        x
    } else if wx == 0.0 && wy == 0.0 {
        tied_zero(u32::from(x), u32::from(y), max, ordered_zeros) as u16
    } else {
        y
    }
}

fn step_half(def: &FlatDef, vals: &[EvalVal], cfg: Fp32EvalCfg) -> EvalVal {
    let f32_in = |v: EvalVal| if cfg.ftz { flush_f32_denorm(v.f32()) } else { v.f32() };
    let wide = host_f16_to_f32;
    let narrow = |f: f32| host_f16_bits(f, false);
    let map = |a: &[usize; 4], args: usize, f: &dyn Fn(&[u16]) -> u16| -> EvalVal {
        let n = vals[a[0]].half_lanes().1;
        let mut out = [0u16; 2];
        for (l, o) in out.iter_mut().enumerate().take(n) {
            let xs: Vec<u16> = (0..args).map(|i| vals[a[i]].half_lanes().0[l]).collect();
            *o = f(&xs);
        }
        if n == 1 { EvalVal::F16(out[0]) } else { EvalVal::V2F16(out) }
    };
    match *def {
        FlatDef::HalfExtInst(ext, a) => match ext {
            glsl_op::FMA => map(&a, 3, &|x: &[u16]| half_fma(x[0], x[1], x[2])),
            glsl_op::N_MIN | glsl_op::F_MIN => map(&a, 2, &|x: &[u16]| half_nminmax(x[0], x[1], false, cfg.ordered_zeros)),
            glsl_op::N_MAX | glsl_op::F_MAX => map(&a, 2, &|x: &[u16]| half_nminmax(x[0], x[1], true, cfg.ordered_zeros)),
            glsl_op::N_CLAMP | glsl_op::F_CLAMP => {
                map(&a, 3, &|x: &[u16]| half_nminmax(half_nminmax(x[0], x[1], true, cfg.ordered_zeros), x[2], false, cfg.ordered_zeros))
            }
            glsl_op::F_ABS => map(&a, 1, &|x: &[u16]| x[0] & 0x7FFF),
            glsl_op::FLOOR => map(&a, 1, &|x: &[u16]| narrow(wide(x[0]).floor())),
            glsl_op::CEIL => map(&a, 1, &|x: &[u16]| narrow(wide(x[0]).ceil())),
            glsl_op::TRUNC => map(&a, 1, &|x: &[u16]| narrow(wide(x[0]).trunc())),
            glsl_op::ROUND_EVEN => map(&a, 1, &|x: &[u16]| narrow(wide(x[0]).round_ties_even())),
            other => panic!("unexpected f16 GLSL ext op {other}"),
        },
        FlatDef::HalfOp(opc, a, res) => match opc {
            op::F_ADD => map(&a, 2, &|x: &[u16]| half_fma(x[0], 0x3C00, x[1])),
            op::F_SUB => map(&a, 2, &|x: &[u16]| half_fma(x[0], 0x3C00, x[1] ^ 0x8000)),
            op::F_MUL => map(&a, 2, &|x: &[u16]| half_fma(x[0], x[1], 0x8000)),
            op::F_NEGATE => map(&a, 1, &|x: &[u16]| x[0] ^ 0x8000),
            op::SELECT => if vals[a[0]].bool() { vals[a[1]] } else { vals[a[2]] },
            op::IS_NAN => EvalVal::Bool(f16_is_nan(vals[a[0]].f16())),
            op::IS_INF => EvalVal::Bool(f16_is_inf(vals[a[0]].f16())),
            opc if (op::F_ORD_EQUAL..=op::F_UNORD_GREATER_THAN_EQUAL).contains(&opc) => {
                let (x, y) = (wide(vals[a[0]].f16()), wide(vals[a[1]].f16()));
                EvalVal::Bool(f64_cmp(opc, f64::from(x), f64::from(y)))
            }
            op::BITCAST => match (vals[a[0]], res) {
                (EvalVal::U32(w), HalfRes::V2F16) => EvalVal::V2F16([w as u16, (w >> 16) as u16]),
                (EvalVal::U32(w), HalfRes::F16) => EvalVal::F16(w as u16),
                (EvalVal::V2F16([lo, hi]), _) => EvalVal::U32(pack_f16(lo, hi)),
                (EvalVal::F16(h), _) => EvalVal::U32(u32::from(h)),
                _ => panic!("f16 bitcast between unsupported shapes"),
            },
            op::F_CONVERT => match (vals[a[0]], res) {
                (EvalVal::F16(h), HalfRes::F64) => EvalVal::F64(f64::from(wide(h))),
                (EvalVal::F16(h), _) => EvalVal::U32(wide(h).to_bits()),
                (EvalVal::V2F16([lo, hi]), _) => EvalVal::Vec2F32([wide(lo), wide(hi)]),
                (EvalVal::F64(x), HalfRes::F16) => EvalVal::F16(f64_to_f16_rne(x)),
                (v @ EvalVal::U32(_), HalfRes::F16) => EvalVal::F16(narrow(f32_in(v))),
                (EvalVal::PairU32([lo, hi]), HalfRes::V2F16) => {
                    EvalVal::V2F16([narrow(f32_in(EvalVal::U32(lo))), narrow(f32_in(EvalVal::U32(hi)))])
                }
                (EvalVal::Vec2F32([lo, hi]), HalfRes::V2F16) => EvalVal::V2F16([narrow(lo), narrow(hi)]),
                _ => panic!("f16 FConvert between unsupported shapes"),
            },
            op::CONVERT_F_TO_U => EvalVal::U32(wide(vals[a[0]].f16()) as u32),
            op::CONVERT_F_TO_S => EvalVal::U32(wide(vals[a[0]].f16()) as i32 as u32),
            op::CONVERT_U_TO_F => EvalVal::F16(f64_to_f16_rne(f64::from(vals[a[0]].u32()))),
            op::CONVERT_S_TO_F => EvalVal::F16(f64_to_f16_rne(f64::from(vals[a[0]].u32() as i32))),
            other => panic!("unexpected f16 SPIR-V op {other}"),
        },
        _ => unreachable!("step_half evaluates f16-typed ops only"),
    }
}

fn step_f32(def: &FlatDef, vals: &[EvalVal], cfg: Fp32EvalCfg) -> EvalVal {
    let ftz = |f: f32| if cfg.ftz { flush_f32_denorm(f) } else { f };
    let finish = |f: f32| {
        let f = ftz(f);
        if cfg.clobber_nan && f.is_nan() { 0x7FFF_FFFF } else { f.to_bits() }
    };
    let early = |exact: f64, rounded: f32| {
        if cfg.ftz && cfg.early_flush && exact != 0.0 && exact.abs() < f64::from(f32::MIN_POSITIVE) {
            if exact < 0.0 { -0.0 } else { 0.0 }
        } else {
            rounded
        }
    };
    match *def {
        FlatDef::ExtInst(ext, a) => match ext {
            glsl_op::UNPACK_HALF2X16 => {
                let raw = vals[a[0]].u32();
                let unpack = |h: u16| {
                    if cfg.clobber_nan && f16_is_nan(h) {
                        f32::from_bits(0x7FFF_FFFF)
                    } else if cfg.flush_unpack_half && (h & 0x7C00) == 0 && (h & 0x03FF) != 0 {
                        0.0f32
                    } else {
                        host_f16_to_f32(h)
                    }
                };
                EvalVal::Vec2F32([unpack(raw as u16), unpack((raw >> 16) as u16)])
            }
            glsl_op::FIND_U_MSB => {
                let v = vals[a[0]].u32();
                EvalVal::U32(if v == 0 { u32::MAX } else { 31 - v.leading_zeros() })
            }
            glsl_op::S_CLAMP => {
                let x = vals[a[0]].u32() as i32;
                let lo = vals[a[1]].u32() as i32;
                let hi = vals[a[2]].u32() as i32;
                EvalVal::U32(x.clamp(lo, hi) as u32)
            }
            glsl_op::LDEXP => {
                let x = ftz(vals[a[0]].f32());
                let exp = vals[a[1]].u32() as i32;
                if exp < -126 || exp > 128 {
                    EvalVal::U32(0x7FFF_FFFF)
                } else if cfg.poison_glsl_specials && (x == 0.0 || x.is_infinite() || x.is_nan()) {
                    EvalVal::U32(0x7FFF_FFFF)
                } else {
                    let scaled = (f64::from(x) * 2.0f64.powi(exp)) as f32;
                    EvalVal::U32(finish(scaled))
                }
            }
            glsl_op::FMA => {
                let (x, y, z) = (ftz(vals[a[0]].f32()), ftz(vals[a[1]].f32()), ftz(vals[a[2]].f32()));
                let r = if cfg.split_fma {
                    let p = ftz(early(f64::from(x) * f64::from(y), f32_mul_mode(x, y, cfg.round_mode)));
                    early(f64::from(p) + f64::from(z), f32_add_mode(p, z, cfg.round_mode))
                } else {
                    let exact = f64::from(x).mul_add(f64::from(y), f64::from(z));
                    early(exact, f32_fma_mode(x, y, z, cfg.round_mode))
                };
                EvalVal::U32(finish(r))
            }
            glsl_op::SQRT => {
                let x = ftz(vals[a[0]].f32());
                if cfg.poison_glsl_specials && (x == 0.0 || x.is_infinite() || x < 0.0 || x.is_nan()) {
                    let poison = if x == 0.0 && x.is_sign_negative() { 0x0000_0000 } else { 0x7FFF_FFFF };
                    EvalVal::U32(poison)
                } else {
                    let r = perturb_f32_ulp(f32_sqrt_mode(x, cfg.round_mode), cfg.sqrt_ulp_err);
                    EvalVal::U32(finish(r))
                }
            }
            glsl_op::INVERSE_SQRT => {
                let x = ftz(vals[a[0]].f32());
                if cfg.poison_glsl_specials && (x == 0.0 || x.is_infinite() || x < 0.0 || x.is_nan()) {
                    let poison = if x == 0.0 && x.is_sign_negative() { 0x7F80_0000 } else { 0x7FFF_FFFF };
                    EvalVal::U32(poison)
                } else {
                    EvalVal::U32(finish(1.0f32 / x.sqrt()))
                }
            }
            glsl_op::EXP2 => {
                let x = ftz(vals[a[0]].f32());
                if cfg.poison_glsl_specials && (x == 0.0 || x.is_infinite() || x.is_nan()) {
                    EvalVal::U32(0x7FFF_FFFF)
                } else {
                    let r = x.exp2();
                    let r = if cfg.ada_sfu_21bit_all { ada_sfu_round_21bit(r) } else { r };
                    EvalVal::U32(finish(r))
                }
            }
            glsl_op::LOG2 => {
                let x = ftz(vals[a[0]].f32());
                if cfg.poison_glsl_specials && (x == 0.0 || x.is_infinite() || x < 0.0 || x.is_nan()) {
                    let poison = if x == 0.0 { 0x7F80_0000 } else { 0x7FFF_FFFF };
                    EvalVal::U32(poison)
                } else {
                    let r = x.log2();
                    let r = if cfg.ada_sfu_21bit_all { ada_sfu_round_21bit(r) } else { r };
                    EvalVal::U32(finish(r))
                }
            }
            glsl_op::TRUNC => {
                let x = ftz(vals[a[0]].f32());
                if cfg.poison_glsl_specials && (x == 0.0 || x.is_infinite() || x.is_nan()) {
                    EvalVal::U32(0x7FFF_FFFF)
                } else {
                    let r = x.trunc();
                    EvalVal::U32(if cfg.poison_glsl_specials && r == 0.0 { 0 } else { finish(r) })
                }
            }
            glsl_op::FLOOR => {
                let x = ftz(vals[a[0]].f32());
                if cfg.poison_glsl_specials && (x == 0.0 || x.is_infinite() || x.is_nan()) {
                    EvalVal::U32(0x7FFF_FFFF)
                } else {
                    let r = x.floor();
                    EvalVal::U32(if cfg.poison_glsl_specials && r == 0.0 { 0 } else { finish(r) })
                }
            }
            glsl_op::CEIL => {
                let x = ftz(vals[a[0]].f32());
                if cfg.poison_glsl_specials && (x == 0.0 || x.is_infinite() || x.is_nan()) {
                    EvalVal::U32(0x7FFF_FFFF)
                } else {
                    let r = x.ceil();
                    EvalVal::U32(if cfg.poison_glsl_specials && r == 0.0 { 0 } else { finish(r) })
                }
            }
            glsl_op::FRACT => {
                let x = ftz(vals[a[0]].f32());
                if cfg.poison_glsl_specials && (x == 0.0 || x.is_infinite() || x.is_nan()) {
                    EvalVal::U32(0x7FFF_FFFF)
                } else {
                    EvalVal::U32(finish(x - x.floor()))
                }
            }
            glsl_op::ROUND_EVEN => {
                let x = ftz(vals[a[0]].f32());
                if cfg.poison_glsl_specials && (x == 0.0 || x.is_infinite() || x.is_nan()) {
                    EvalVal::U32(0x7FFF_FFFF)
                } else {
                    let r = x.round_ties_even();
                    EvalVal::U32(if cfg.poison_glsl_specials && r == 0.0 { 0 } else { finish(r) })
                }
            }
            glsl_op::F_ABS => EvalVal::U32(finish(ftz(vals[a[0]].f32()).abs())),
            glsl_op::FREXP_STRUCT => {
                let (m, e) = frexp_f64(f64::from(ftz(vals[a[0]].f32())));
                EvalVal::Frexp32((m as f32).to_bits(), e)
            }
            glsl_op::N_MIN => EvalVal::U32(finish(nminmax_f32(ftz(vals[a[0]].f32()), ftz(vals[a[1]].f32()), false, cfg.ordered_zeros))),
            glsl_op::N_MAX => EvalVal::U32(finish(nminmax_f32(ftz(vals[a[0]].f32()), ftz(vals[a[1]].f32()), true, cfg.ordered_zeros))),
            glsl_op::N_CLAMP => {
                let (x, lo, hi) = (ftz(vals[a[0]].f32()), ftz(vals[a[1]].f32()), ftz(vals[a[2]].f32()));
                if cfg.poison_glsl_specials && (x.is_infinite() || lo.is_infinite() || hi.is_infinite()) {
                    EvalVal::U32(0x7FFF_FFFF)
                } else {
                    let r = if cfg.ordered_zeros {
                        nminmax_f32(nminmax_f32(x, lo, true, true), hi, false, true)
                    } else if x.is_nan() {
                        lo
                    } else {
                        x.max(lo).min(hi)
                    };
                    EvalVal::U32(finish(r))
                }
            }
            glsl_op::SIN => {
                let x = ftz(vals[a[0]].f32());
                let r = if cfg.ada_sfu_21bit_trig || cfg.ada_sfu_21bit_all {
                    ada_sfu_trig_21bit(f64::from(x).sin())
                } else {
                    x.sin()
                };
                EvalVal::U32(finish(r))
            }
            glsl_op::COS => {
                let x = ftz(vals[a[0]].f32());
                let r = if cfg.ada_sfu_21bit_trig || cfg.ada_sfu_21bit_all {
                    ada_sfu_trig_21bit(f64::from(x).cos())
                } else {
                    x.cos()
                };
                EvalVal::U32(finish(r))
            }
            glsl_op::PACK_HALF2X16 => match vals[a[0]] {
                EvalVal::PairU32([lo, hi]) => {
                    let h = |w: u32| u32::from(host_f16_bits(ftz(f32::from_bits(w)), false));
                    EvalVal::U32(h(lo) | (h(hi) << 16))
                }
                _ => panic!("PackHalf2x16 of a non-vec2 operand"),
            },
            glsl_op::PACK_SNORM2X16 | glsl_op::PACK_UNORM2X16 => {
                let [lo, hi] = match vals[a[0]] {
                    EvalVal::PairU32(p) => p.map(f32::from_bits),
                    EvalVal::Vec2F32(v) => v,
                    _ => panic!("PackSnorm/PackUnorm2x16 of a non-vec2 operand"),
                };
                let snorm = ext == glsl_op::PACK_SNORM2X16;
                let q = |f: f32| -> u32 {
                    let f = ftz(f);
                    if snorm {
                        ((f.clamp(-1.0, 1.0) * 32767.0).round_ties_even() as i32 as u32) & 0xFFFF
                    } else {
                        (f.clamp(0.0, 1.0) * 65535.0).round_ties_even() as u32
                    }
                };
                EvalVal::U32(q(lo) | (q(hi) << 16))
            }
            other => panic!("unexpected GLSL ext op {other}"),
        },
        FlatDef::HalfOp(..) | FlatDef::HalfExtInst(..) => step_half(def, vals, cfg),
        FlatDef::Op(opc, a) => match opc {
            op::BITCAST => EvalVal::U32(vals[a[0]].u32()),
            op::BITWISE_AND => EvalVal::U32(vals[a[0]].u32() & vals[a[1]].u32()),
            op::BITWISE_OR => EvalVal::U32(vals[a[0]].u32() | vals[a[1]].u32()),
            op::BITWISE_XOR => EvalVal::U32(vals[a[0]].u32() ^ vals[a[1]].u32()),
            op::NOT => EvalVal::U32(!vals[a[0]].u32()),
            op::BIT_FIELD_INSERT => {
                let (base, ins, off, count) =
                    (vals[a[0]].u32(), vals[a[1]].u32(), vals[a[2]].u32(), vals[a[3]].u32());
                let mask = (if count >= 32 { u32::MAX } else { (1u32 << count) - 1 }).wrapping_shl(off);
                EvalVal::U32((base & !mask) | (ins.wrapping_shl(off) & mask))
            }
            op::BIT_FIELD_U_EXTRACT => {
                let (base, off, count) = (vals[a[0]].u32(), vals[a[1]].u32(), vals[a[2]].u32());
                let mask = if count >= 32 { u32::MAX } else { (1u32 << count) - 1 };
                EvalVal::U32(base.wrapping_shr(off) & mask)
            }
            op::SHIFT_LEFT_LOGICAL => EvalVal::U32(vals[a[0]].u32().wrapping_shl(vals[a[1]].u32())),
            op::SHIFT_RIGHT_LOGICAL => EvalVal::U32(vals[a[0]].u32().wrapping_shr(vals[a[1]].u32())),
            op::SHIFT_RIGHT_ARITHMETIC => {
                EvalVal::U32((vals[a[0]].u32() as i32).wrapping_shr(vals[a[1]].u32()) as u32)
            }
            op::I_ADD => EvalVal::U32(vals[a[0]].u32().wrapping_add(vals[a[1]].u32())),
            op::I_SUB => EvalVal::U32(vals[a[0]].u32().wrapping_sub(vals[a[1]].u32())),
            op::I_MUL => EvalVal::U32(vals[a[0]].u32().wrapping_mul(vals[a[1]].u32())),
            op::I_ADD_CARRY => {
                let (s, c) = vals[a[0]].u32().overflowing_add(vals[a[1]].u32());
                EvalVal::PairU32([s, u32::from(c)])
            }
            op::I_SUB_BORROW => {
                let (d, b) = vals[a[0]].u32().overflowing_sub(vals[a[1]].u32());
                EvalVal::PairU32([d, u32::from(b)])
            }
            op::U_MUL_EXTENDED => {
                let p = u64::from(vals[a[0]].u32()) * u64::from(vals[a[1]].u32());
                EvalVal::PairU32([p as u32, (p >> 32) as u32])
            }
            op::I_EQUAL => EvalVal::Bool(vals[a[0]].u32() == vals[a[1]].u32()),
            op::I_NOT_EQUAL => EvalVal::Bool(vals[a[0]].u32() != vals[a[1]].u32()),
            op::U_GREATER_THAN => EvalVal::Bool(vals[a[0]].u32() > vals[a[1]].u32()),
            op::U_GREATER_THAN_EQUAL => EvalVal::Bool(vals[a[0]].u32() >= vals[a[1]].u32()),
            op::U_LESS_THAN => EvalVal::Bool(vals[a[0]].u32() < vals[a[1]].u32()),
            op::U_LESS_THAN_EQUAL => EvalVal::Bool(vals[a[0]].u32() <= vals[a[1]].u32()),
            op::LOGICAL_AND => EvalVal::Bool(vals[a[0]].bool() && vals[a[1]].bool()),
            op::LOGICAL_OR => EvalVal::Bool(vals[a[0]].bool() || vals[a[1]].bool()),
            op::LOGICAL_NOT => EvalVal::Bool(!vals[a[0]].bool()),
            op::LOGICAL_EQUAL => EvalVal::Bool(vals[a[0]].bool() == vals[a[1]].bool()),
            op::LOGICAL_NOT_EQUAL => EvalVal::Bool(vals[a[0]].bool() != vals[a[1]].bool()),
            op::SELECT => if vals[a[0]].bool() { vals[a[1]] } else { vals[a[2]] },
            op::F_ADD | op::F_SUB | op::F_MUL => {
                let (x, y) = (ftz(vals[a[0]].f32()), ftz(vals[a[1]].f32()));
                let (exact, rounded) = match opc {
                    op::F_ADD => (f64::from(x) + f64::from(y), f32_add_mode(x, y, cfg.round_mode)),
                    op::F_SUB => (f64::from(x) - f64::from(y), f32_sub_mode(x, y, cfg.round_mode)),
                    _ => (f64::from(x) * f64::from(y), f32_mul_mode(x, y, cfg.round_mode)),
                };
                EvalVal::U32(finish(early(exact, rounded)))
            }
            op::F_DIV => {
                let (x, y) = (ftz(vals[a[0]].f32()), ftz(vals[a[1]].f32()));
                if cfg.poison_glsl_specials && (y == 0.0 || y.is_infinite() || x.is_nan() || y.is_nan()) {
                    let poison = if y == 0.0 && y.is_sign_negative() {
                        0x7F80_0000
                    } else if y.is_infinite() && y.is_sign_negative() {
                        0x0000_0000
                    } else {
                        0x7FFF_FFFF
                    };
                    EvalVal::U32(poison)
                } else {
                    EvalVal::U32(finish(perturb_f32_ulp(f32_div_mode(x, y, cfg.round_mode), cfg.fdiv_ulp_err)))
                }
            }
            op::F_NEGATE => EvalVal::U32(finish(-ftz(vals[a[0]].f32()))),
            opc if (op::F_ORD_EQUAL..=op::F_UNORD_GREATER_THAN_EQUAL).contains(&opc) => {
                let (x, y) = (ftz(vals[a[0]].f32()), ftz(vals[a[1]].f32()));
                EvalVal::Bool(f64_cmp(opc, f64::from(x), f64::from(y)))
            }
            op::CONVERT_S_TO_F => {
                EvalVal::U32(f32_from_i32_mode(vals[a[0]].u32() as i32, cfg.round_mode).to_bits())
            }
            op::CONVERT_U_TO_F => {
                EvalVal::U32(f64_pair_to_f32_mode(f64::from(vals[a[0]].u32()), 0.0, cfg.round_mode).to_bits())
            }
            op::IS_NAN => EvalVal::Bool(vals[a[0]].f32().is_nan()),
            op::IS_INF => EvalVal::Bool(vals[a[0]].f32().is_infinite()),
            op::CONVERT_F_TO_U => EvalVal::U32(ftz(vals[a[0]].f32()) as u32),
            op::CONVERT_F_TO_S => EvalVal::U32(ftz(vals[a[0]].f32()) as i32 as u32),
            other => panic!("unexpected SPIR-V op {other}"),
        },
        _ => unreachable!("SpvCsEval::run evaluates constants, frames, calls and extracts"),
    }
}

fn step_ieee(def: &FlatDef, vals: &[EvalVal]) -> EvalVal {
    match *def {
        FlatDef::ExtInst(ext, a) => match ext {
            glsl_op::UNPACK_HALF2X16 => {
                let raw = vals[a[0]].u32();
                EvalVal::Vec2F32([unpack_half_clobber_nan(raw as u16), unpack_half_clobber_nan((raw >> 16) as u16)])
            }
            glsl_op::FIND_U_MSB => {
                let v = vals[a[0]].u32();
                EvalVal::U32(if v == 0 { u32::MAX } else { 31 - v.leading_zeros() })
            }
            glsl_op::FMA => panic!("f16 ALU tests must not depend on unfused-allowed GLSL.std.450 Fma"),
            glsl_op::F_ABS => EvalVal::U32(vals[a[0]].u32() & 0x7FFF_FFFF),
            glsl_op::N_MIN => EvalVal::U32(nminmax_f32(vals[a[0]].f32(), vals[a[1]].f32(), false, false).to_bits()),
            glsl_op::N_MAX => EvalVal::U32(nminmax_f32(vals[a[0]].f32(), vals[a[1]].f32(), true, false).to_bits()),
            glsl_op::N_CLAMP => {
                let (x, lo, hi) = (vals[a[0]].f32(), vals[a[1]].f32(), vals[a[2]].f32());
                let r = if x.is_nan() { lo } else { x.max(lo).min(hi) };
                EvalVal::U32(r.to_bits())
            }
            other => panic!("unexpected GLSL ext op {other}"),
        },
        FlatDef::HalfOp(..) | FlatDef::HalfExtInst(..) => step_half(def, vals, Fp32EvalCfg::default()),
        FlatDef::Op(opc, a) => match opc {
            op::BITCAST => EvalVal::U32(vals[a[0]].u32()),
            op::BITWISE_AND => EvalVal::U32(vals[a[0]].u32() & vals[a[1]].u32()),
            op::BITWISE_OR => EvalVal::U32(vals[a[0]].u32() | vals[a[1]].u32()),
            op::BITWISE_XOR => EvalVal::U32(vals[a[0]].u32() ^ vals[a[1]].u32()),
            op::SHIFT_LEFT_LOGICAL => EvalVal::U32(vals[a[0]].u32().wrapping_shl(vals[a[1]].u32())),
            op::SHIFT_RIGHT_LOGICAL => EvalVal::U32(vals[a[0]].u32().wrapping_shr(vals[a[1]].u32())),
            op::SHIFT_RIGHT_ARITHMETIC => {
                EvalVal::U32((vals[a[0]].u32() as i32).wrapping_shr(vals[a[1]].u32()) as u32)
            }
            op::I_ADD => EvalVal::U32(vals[a[0]].u32().wrapping_add(vals[a[1]].u32())),
            op::I_SUB => EvalVal::U32(vals[a[0]].u32().wrapping_sub(vals[a[1]].u32())),
            op::I_MUL => EvalVal::U32(vals[a[0]].u32().wrapping_mul(vals[a[1]].u32())),
            op::I_ADD_CARRY => {
                let (s, c) = vals[a[0]].u32().overflowing_add(vals[a[1]].u32());
                EvalVal::PairU32([s, u32::from(c)])
            }
            op::I_SUB_BORROW => {
                let (d, b) = vals[a[0]].u32().overflowing_sub(vals[a[1]].u32());
                EvalVal::PairU32([d, u32::from(b)])
            }
            op::U_MUL_EXTENDED => {
                let p = u64::from(vals[a[0]].u32()) * u64::from(vals[a[1]].u32());
                EvalVal::PairU32([p as u32, (p >> 32) as u32])
            }
            op::I_EQUAL => EvalVal::Bool(vals[a[0]].u32() == vals[a[1]].u32()),
            op::I_NOT_EQUAL => EvalVal::Bool(vals[a[0]].u32() != vals[a[1]].u32()),
            op::U_GREATER_THAN => EvalVal::Bool(vals[a[0]].u32() > vals[a[1]].u32()),
            op::U_GREATER_THAN_EQUAL => EvalVal::Bool(vals[a[0]].u32() >= vals[a[1]].u32()),
            op::U_LESS_THAN => EvalVal::Bool(vals[a[0]].u32() < vals[a[1]].u32()),
            op::U_LESS_THAN_EQUAL => EvalVal::Bool(vals[a[0]].u32() <= vals[a[1]].u32()),
            op::LOGICAL_AND => EvalVal::Bool(vals[a[0]].bool() && vals[a[1]].bool()),
            op::LOGICAL_OR => EvalVal::Bool(vals[a[0]].bool() || vals[a[1]].bool()),
            op::LOGICAL_NOT => EvalVal::Bool(!vals[a[0]].bool()),
            op::LOGICAL_EQUAL => EvalVal::Bool(vals[a[0]].bool() == vals[a[1]].bool()),
            op::LOGICAL_NOT_EQUAL => EvalVal::Bool(vals[a[0]].bool() != vals[a[1]].bool()),
            op::SELECT => if vals[a[0]].bool() { vals[a[1]] } else { vals[a[2]] },
            op::F_ADD | op::F_SUB | op::F_MUL => EvalVal::U32(eval_f32_op(opc, vals[a[0]].f32(), vals[a[1]].f32())),
            op::F_NEGATE => EvalVal::U32(vals[a[0]].u32() ^ 0x8000_0000),
            op::F_ORD_EQUAL => EvalVal::Bool(vals[a[0]].f32() == vals[a[1]].f32()),
            op::F_ORD_GREATER_THAN_EQUAL => EvalVal::Bool(vals[a[0]].f32() >= vals[a[1]].f32()),
            other => panic!("unexpected SPIR-V op {other}"),
        },
        _ => unreachable!("SpvCsEval::run evaluates constants, frames, calls and extracts"),
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Fp32Caps {
    pub(crate) ftz32: bool,
    pub(crate) preserve32: bool,
}

impl Fp32Caps {
    pub(crate) const DENIED: Self = Self { ftz32: false, preserve32: false };
    pub(crate) const FTZ_ONLY: Self = Self { ftz32: true, preserve32: false };
    pub(crate) const PRESERVE_ONLY: Self = Self { ftz32: false, preserve32: true };
    pub(crate) const ALL: [Self; 4] = [
        Self::DENIED,
        Self::FTZ_ONLY,
        Self::PRESERVE_ONLY,
        Self { ftz32: true, preserve32: true },
    ];
}

pub(crate) struct CompiledAlu {
    pub(crate) labels: Vec<String>,
    pub(crate) spirv: Vec<Vec<u32>>,
    pub(crate) evals: Vec<SpvCsEval>,
}

impl CompiledAlu {
    pub(crate) fn compile_selected(prefix: &[u32], inst: &[u32], caps: Fp32Caps) -> Self {
        Self::compile_selected_with(prefix, inst, caps, FloatContract::Exact)
    }

    pub(crate) fn compile_selected_with(
        prefix: &[u32],
        inst: &[u32],
        caps: Fp32Caps,
        float: FloatContract,
    ) -> Self {
        Self::try_compile_selected(prefix, inst, caps, float).unwrap_or_else(|(label, e)| panic!("{label}: {e}"))
    }

    pub(crate) fn compile_half(prefix: &[u32], inst: &[u32], caps: Fp32Caps, float: FloatContract) -> Self {
        Self::try_compile_opts(prefix, inst, caps, float, true, false, false)
            .unwrap_or_else(|(label, e)| panic!("{label}: {e}"))
    }

    pub(crate) fn compile_radv_aco(prefix: &[u32], inst: &[u32], caps: Fp32Caps, float: FloatContract) -> Self {
        Self::try_compile_opts(prefix, inst, caps, float, true, true, true)
            .unwrap_or_else(|(label, e)| panic!("{label}: {e}"))
    }

    pub(crate) fn try_compile_selected(
        prefix: &[u32],
        inst: &[u32],
        caps: Fp32Caps,
        float: FloatContract,
    ) -> Result<Self, (String, SelectError)> {
        Self::try_compile_opts(prefix, inst, caps, float, false, false, false)
    }

    fn try_compile_opts(
        prefix: &[u32],
        inst: &[u32],
        caps: Fp32Caps,
        float: FloatContract,
        native_half: bool,
        host_isa_rdna2_aco: bool,
        float_controls_32_only: bool,
    ) -> Result<Self, (String, SelectError)> {
        let dxbc = minimal_osg1_dxbc();
        let words = build_f16_words_with_dst(prefix, inst);
        let mut out = Self { labels: Vec::new(), spirv: Vec::new(), evals: Vec::new() };
        for guest64 in [false, true] {
            let nat = alu_test_cs(&words, guest64);
            for host in [Width::W32, Width::W64] {
                for disable_opt in [true, false] {
                    let label = format!(
                        "v2 guest_wave64={guest64} host={host:?} disable_opt={disable_opt} native_half={native_half} radv_aco={host_isa_rdna2_aco} {caps:?} {float:?}"
                    );
                    let opts = SpirvOptions {
                        compiler: CompilerProvenance::V2,
                        host_wave: Some(host),
                        disable_opt,
                        native_half,
                        ftz32: caps.ftz32,
                        preserve32: caps.preserve32,
                        float_contract: float,
                        host_isa_rdna2_aco,
                        float_controls_32_only,
                        ..alu_options()
                    };
                    let sel = vesuvite_shader::translate_raw_selected(&dxbc, &nat, &opts).map_err(|e| (label.clone(), e))?;
                    assert_eq!(sel.compiler, CompilerProvenance::V2, "{label}");
                    let identity = sel.translation_identity.expect("v2 carries its identity");
                    let spirv = planned_words(sel.translated.shader);
                    validate_spirv(&spirv).unwrap_or_else(|e| panic!("{label}: {e}"));
                    run_spirv_val(&spirv);
                    let eval = SpvCsEval::try_parse(&spirv)
                        .unwrap_or_else(|e| panic!("{label}: {e}"))
                        .with_float_contract(float);
                    assert_eq!(
                        eval.module.rte32,
                        float == FloatContract::Exact,
                        "{label}: RoundingModeRTE 32 must match float contract"
                    );
                    let mode = eval.module.denorm32;
                    assert_eq!(
                        mode, identity.execution.fp32_mode,
                        "{label}: emitted FP32 denorm mode is not the certified one"
                    );
                    assert!(caps.ftz32 || mode != EntryFp32Mode::FlushToZero, "{label}: DenormFlushToZero without ftz32");
                    assert!(caps.preserve32 || mode != EntryFp32Mode::Preserve, "{label}: DenormPreserve without preserve32");
                    out.labels.push(label);
                    out.evals.push(eval);
                    out.spirv.push(spirv);
                }
            }
        }
        Ok(out)
    }

    pub(crate) fn assert_host_exact(&self, inputs: [u32; 4], expected: u32, base: Fp32EvalCfg, label: &str) {
        for (eval, target) in self.evals.iter().zip(&self.labels) {
            for (host, got) in eval.eval_host(inputs, base) {
                assert_eq!(
                    got, expected,
                    "{label} [{target} host={host}] inputs={inputs:#010x?}: got {got:#010x}, expected {expected:#010x}"
                );
            }
        }
    }
}

pub(crate) fn compile_single_v2(
    inst: &[u32],
    caps: Fp32Caps,
    float: FloatContract,
    external_val: bool,
) -> (Vec<u32>, SpvCsEval) {
    let dxbc = minimal_osg1_dxbc();
    let words = build_f16_words_with_dst(&[], inst);
    let nat = alu_test_cs(&words, false);
    let opts = SpirvOptions {
        compiler: CompilerProvenance::V2,
        host_wave: Some(Width::W32),
        disable_opt: false,
        ftz32: caps.ftz32,
        preserve32: caps.preserve32,
        float_contract: float,
        ..alu_options()
    };
    let label = format!("v2 single {caps:?} {float:?}");
    let sel = vesuvite_shader::translate_raw_selected(&dxbc, &nat, &opts)
        .unwrap_or_else(|e| panic!("{label}: {e}"));
    assert_eq!(sel.compiler, CompilerProvenance::V2, "{label}");
    let spirv = planned_words(sel.translated.shader);
    validate_spirv(&spirv).unwrap_or_else(|e| panic!("{label}: {e}"));
    if external_val {
        run_spirv_val(&spirv);
    }
    let eval = SpvCsEval::try_parse(&spirv)
        .unwrap_or_else(|e| panic!("{label}: {e}"))
        .with_float_contract(float);
    (spirv, eval)
}
