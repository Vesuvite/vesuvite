//! Static cost model of one translated SPIR-V module (port of the lean-spec `own4.py`): exclusive op ownership, weighted SASS proxy, blocks, S-1 census.
use crate::parity::ModuleKey;
use crate::spirv::{Inst, ModuleIndex, SpvConst, SpvType, result_type_and_id};
use vesuvite_shader::HwStage;
use vesuvite_shader::emit_spirv::types::{cap, glsl_op, op, storage};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::sync::Mutex;

pub const SASS_PER_WEIGHTED_OP: f64 = 0.853;
pub const BRANCH_WEIGHT: f64 = 2.7;
/// Entry functions above this many native (RDNA2) instructions cannot reach 5 s by emission alone.
pub const NATIVE_FLOOR_INSNS: u64 = 25_000;
const ANCHOR_SECONDS: f64 = 55.0;
const ANCHOR_SASS: f64 = 160_600.0;
const ANCHOR_BLOCKS: f64 = 14_153.0;
const EXPONENT_SASS: f64 = 1.27;
const EXPONENT_BLOCKS: f64 = 0.31;
const COMPILE_BAR_SECONDS: f64 = 5.0;
const EXP_MASK: u32 = 0x7F80_0000;
const SIGN_MASK: u32 = 0x8000_0000;
const ABS_MASK: u32 = 0x7FFF_FFFF;
const F32_MIN_POSITIVE_BITS: u32 = 0x0080_0000;
const MAX_INLINE_DEPTH: usize = 256;
const TOP_OPS: usize = 6;
const GUARDED_LOAD_KEY: u32 = 0xFFFF_0001;

macro_rules! cats {
    ($($v:ident => $n:literal),* $(,)?) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
        pub enum Cat { $($v),* }
        impl Cat {
            pub const ALL: &'static [Cat] = &[$(Cat::$v),*];
            pub const fn name(self) -> &'static str { match self { $(Cat::$v => $n),* } }
        }
    };
}

cats! {
    Ftz => "ftz", Lmul => "lmul", Table => "table", MathHelper => "mathhelper", Lane => "lane",
    GLen => "g_len", GBda => "g_bda", GSsbo => "g_ssbo", GGroup => "g_group", GBdaArm => "g_bda_arm", GSsboArm => "g_ssbo_arm",
    MemPayload => "mem_payload", ExecSelect => "exec_select", SzeroMinmax => "szero_minmax", NanChain => "nan_chain",
    LmulZero => "lmul_zero", FtzBoundary => "ftz_boundary", LmulBoundary => "lmul_boundary",
    GBdaAddr => "g_bda_addr", GSsboAddr => "g_ssbo_addr", GGroupAddr => "g_group_addr", GLenAddr => "g_len_addr", TableArgs => "table_args",
    CfOther => "cf_other", PhiOther => "phi_other", BitcastOther => "bitcast_other", VectorGlue => "vector_glue",
    SelectOther => "select_other", MemOther => "mem_other", ComputeFp => "compute_fp", WaveOps => "wave_ops",
    BoolOther => "bool_other", ComputeInt => "compute_int", DeadOrSide => "dead_or_side",
}

/// The spec's §1.2 grouping of categories.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Group {
    FloatEmulation,
    MemoryDescriptor,
    Core,
}

impl Group {
    pub const ALL: [Group; 3] = [Group::FloatEmulation, Group::MemoryDescriptor, Group::Core];

    pub const fn name(self) -> &'static str {
        match self {
            Self::FloatEmulation => "float_emulation",
            Self::MemoryDescriptor => "memory_descriptor",
            Self::Core => "core",
        }
    }
}

impl Cat {
    pub const fn group(self) -> Group {
        match self {
            Self::Ftz | Self::Lmul | Self::MathHelper | Self::NanChain | Self::LmulZero | Self::SzeroMinmax | Self::FtzBoundary | Self::LmulBoundary => {
                Group::FloatEmulation
            }
            Self::GLen
            | Self::GBda
            | Self::GSsbo
            | Self::GGroup
            | Self::GBdaArm
            | Self::GSsboArm
            | Self::GBdaAddr
            | Self::GSsboAddr
            | Self::GGroupAddr
            | Self::GLenAddr
            | Self::Table
            | Self::TableArgs
            | Self::MemPayload
            | Self::MemOther => Group::MemoryDescriptor,
            _ => Group::Core,
        }
    }
}

/// SASS weight of one SPIR-V op as seen by NV after inlining (spec §1.1).
pub fn weight(opcode: u16) -> f64 {
    match opcode {
        op::BITCAST
        | op::COPY_OBJECT
        | op::COMPOSITE_EXTRACT
        | op::COMPOSITE_CONSTRUCT
        | op::LABEL
        | op::SELECTION_MERGE
        | op::LOOP_MERGE
        | op::ACCESS_CHAIN
        | op::SAMPLED_IMAGE
        | op::U_CONVERT
        | op::BRANCH
        | op::CONVERT_U_TO_PTR => 0.0,
        op::LOGICAL_AND | op::LOGICAL_OR | op::LOGICAL_NOT | op::LOGICAL_EQUAL | op::BITWISE_AND => 0.5,
        op::BRANCH_CONDITIONAL => BRANCH_WEIGHT,
        _ => 1.0,
    }
}

fn is_skipped(opcode: u16) -> bool {
    matches!(opcode, op::FUNCTION_PARAMETER | op::RETURN | op::RETURN_VALUE)
}

fn is_image_op(opcode: u16) -> bool {
    matches!(opcode, 60 | 87..=107 | 305..=320)
}

fn is_float_family(opcode: u16) -> bool {
    matches!(
        opcode,
        op::F_NEGATE
            | op::F_ADD
            | op::F_SUB
            | op::F_MUL
            | op::F_DIV
            | op::F_REM
            | op::F_MOD
            | op::F_CONVERT
            | op::F_ORD_EQUAL
            | op::F_UNORD_EQUAL
            | op::F_ORD_NOT_EQUAL
            | op::F_UNORD_NOT_EQUAL
            | op::F_ORD_LESS_THAN
            | op::F_UNORD_LESS_THAN
            | op::F_ORD_GREATER_THAN
            | op::F_UNORD_GREATER_THAN
            | op::F_ORD_LESS_THAN_EQUAL
            | op::F_UNORD_LESS_THAN_EQUAL
            | op::F_ORD_GREATER_THAN_EQUAL
            | op::F_UNORD_GREATER_THAN_EQUAL
            | op::FWIDTH
            | op::FWIDTH_FINE
            | op::FWIDTH_COARSE
            | op::FUNCTION_CALL
            | op::EXT_INST
            | op::IS_NAN
            | op::IS_INF
            | op::CONVERT_U_TO_F
            | op::CONVERT_S_TO_F
            | op::CONVERT_F_TO_U
            | op::CONVERT_F_TO_S
    )
}

fn family(opcode: u16) -> Cat {
    match opcode {
        op::LABEL | op::BRANCH | op::BRANCH_CONDITIONAL | op::SELECTION_MERGE | op::LOOP_MERGE => Cat::CfOther,
        op::PHI => Cat::PhiOther,
        op::BITCAST => Cat::BitcastOther,
        op::COMPOSITE_EXTRACT | op::COMPOSITE_CONSTRUCT | op::COPY_OBJECT => Cat::VectorGlue,
        op::SELECT => Cat::SelectOther,
        op::LOAD | op::ACCESS_CHAIN | op::CONVERT_U_TO_PTR | op::U_CONVERT | op::SAMPLED_IMAGE | op::ATOMIC_AND | op::ATOMIC_OR => Cat::MemOther,
        o if is_image_op(o) => Cat::MemOther,
        o if is_float_family(o) => Cat::ComputeFp,
        op::GROUP_NON_UNIFORM_ELECT..=op::GROUP_NON_UNIFORM_QUAD_SWAP => Cat::WaveOps,
        op::LOGICAL_EQUAL..=op::LOGICAL_NOT => Cat::BoolOther,
        _ => Cat::ComputeInt,
    }
}

fn is_boundary_op(opcode: u16) -> bool {
    matches!(opcode, op::BITCAST | op::COMPOSITE_EXTRACT | op::COPY_OBJECT)
}

fn is_ownership_excluded(opcode: u16) -> bool {
    matches!(
        opcode,
        op::LABEL
            | op::BRANCH
            | op::BRANCH_CONDITIONAL
            | op::SELECTION_MERGE
            | op::LOOP_MERGE
            | op::STORE
            | op::FUNCTION_CALL
            | op::LOAD
            | op::ATOMIC_AND
            | op::ATOMIC_OR
            | op::IMAGE_SAMPLE_EXPLICIT_LOD
            | op::IMAGE_FETCH
            | op::IMAGE_WRITE
            | op::IMAGE_GATHER
            | op::IMAGE_SAMPLE_IMPLICIT_LOD
            | op::IMAGE_SAMPLE_DREF_EXPLICIT_LOD
            | op::IMAGE_QUERY_SIZE_LOD
            | op::IMAGE_QUERY_LEVELS
    )
}

/// Mnemonic of an opcode as it prints in the tables; unknown opcodes print `op#N`.
pub fn op_name(opcode: u16) -> String {
    macro_rules! names {
        ($($c:ident),* $(,)?) => {
            match opcode {
                $(op::$c => stringify!($c),)*
                _ => return format!("op#{opcode}"),
            }
        };
    }
    let upper = names!(
        LABEL, BRANCH, BRANCH_CONDITIONAL, SELECTION_MERGE, LOOP_MERGE, PHI, SELECT, LOAD, STORE, ACCESS_CHAIN, ARRAY_LENGTH, BITCAST,
        COPY_OBJECT, COMPOSITE_EXTRACT, COMPOSITE_CONSTRUCT, COMPOSITE_INSERT, FUNCTION_CALL, EXT_INST, I_ADD, I_SUB, I_MUL, F_ADD, F_SUB,
        F_MUL, F_DIV, F_NEGATE, I_EQUAL, I_NOT_EQUAL, U_GREATER_THAN, U_GREATER_THAN_EQUAL, U_LESS_THAN, U_LESS_THAN_EQUAL, S_LESS_THAN,
        S_GREATER_THAN, F_ORD_EQUAL, F_ORD_NOT_EQUAL, F_UNORD_NOT_EQUAL, F_ORD_LESS_THAN, F_ORD_GREATER_THAN, F_UNORD_GREATER_THAN_EQUAL, SHIFT_RIGHT_LOGICAL, SHIFT_LEFT_LOGICAL, SHIFT_RIGHT_ARITHMETIC,
        BITWISE_AND, BITWISE_OR, BITWISE_XOR, NOT, LOGICAL_AND, LOGICAL_OR, LOGICAL_NOT, LOGICAL_EQUAL, LOGICAL_NOT_EQUAL, IS_NAN, IS_INF,
        CONVERT_U_TO_F, CONVERT_S_TO_F, CONVERT_F_TO_U, CONVERT_F_TO_S, U_CONVERT, S_CONVERT, F_CONVERT, CONVERT_U_TO_PTR, SAMPLED_IMAGE,
        IMAGE_SAMPLE_EXPLICIT_LOD, IMAGE_SAMPLE_IMPLICIT_LOD, IMAGE_FETCH, IMAGE_READ, IMAGE_WRITE, IMAGE_GATHER, GROUP_NON_UNIFORM_BALLOT,
        GROUP_NON_UNIFORM_BROADCAST, GROUP_NON_UNIFORM_ANY, GROUP_NON_UNIFORM_ALL, GROUP_NON_UNIFORM_SHUFFLE, VARIABLE, DPDX, DPDY, FWIDTH,
        BIT_COUNT, BIT_FIELD_U_EXTRACT, BIT_FIELD_INSERT, VECTOR_SHUFFLE, ATOMIC_I_ADD, ATOMIC_LOAD, ATOMIC_AND, ATOMIC_OR, CONTROL_BARRIER,
    );
    let mut out = String::from("Op");
    let mut upper_next = true;
    for ch in upper.chars() {
        if ch == '_' {
            upper_next = true;
        } else if upper_next {
            out.push(ch);
            upper_next = false;
        } else {
            out.push(ch.to_ascii_lowercase());
        }
    }
    out
}

struct Ins<'a> {
    op: u16,
    rid: u32,
    ty: u32,
    args: &'a [u32],
}

fn decode<'a>(inst: Inst<'a>) -> Ins<'a> {
    let (ty, id) = result_type_and_id(inst.opcode, inst.operands);
    let skip = usize::from(ty.is_some()) + usize::from(id.is_some());
    Ins { op: inst.opcode, rid: id.unwrap_or(0), ty: ty.unwrap_or(0), args: inst.operands.get(skip..).unwrap_or(&[]) }
}

/// Operand words of `ins` that can name a value (literals and block ids are left to the caller's definition filter).
fn value_operands<'a>(ins: &Ins<'a>) -> &'a [u32] {
    let a = ins.args;
    match ins.op {
        op::FUNCTION_CALL => a.get(1..).unwrap_or(&[]),
        op::EXT_INST => a.get(2..).unwrap_or(&[]),
        op::COMPOSITE_EXTRACT | op::LOAD | op::ARRAY_LENGTH | op::SWITCH => &a[..a.len().min(1)],
        op::COMPOSITE_INSERT | op::STORE => &a[..a.len().min(2)],
        op::BRANCH_CONDITIONAL => &a[..a.len().min(3)],
        op::LOOP_MERGE => &a[..a.len().min(2)],
        _ => a,
    }
}

fn for_each_value(ins: &Ins<'_>, mut f: impl FnMut(u32)) {
    if ins.op == op::PHI {
        ins.args.iter().step_by(2).for_each(|&w| f(w));
    } else {
        value_operands(ins).iter().for_each(|&w| f(w));
    }
}

type Counter = BTreeMap<u16, u64>;

#[derive(Default, Clone)]
struct HelperCost {
    ops: u64,
    weighted: f64,
    blocks: u64,
    counts: Counter,
}

/// Helper entry functions, as detected by body shape (own4 `--auto`).
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Helpers {
    pub ftz: Vec<u32>,
    pub lmul: Vec<u32>,
    pub table: Vec<u32>,
}

fn inline_counts(f: u32, bodies: &HashMap<u32, Vec<Ins<'_>>>, memo: &mut HashMap<u32, Counter>, depth: usize) -> Counter {
    if let Some(done) = memo.get(&f) {
        return done.clone();
    }
    let mut h = Counter::new();
    if depth < MAX_INLINE_DEPTH {
        for ins in bodies.get(&f).map_or(&[][..], Vec::as_slice) {
            if is_skipped(ins.op) {
                continue;
            }
            if ins.op == op::FUNCTION_CALL {
                if let Some(&callee) = ins.args.first() {
                    for (k, v) in inline_counts(callee, bodies, memo, depth + 1) {
                        let entry = h.entry(k).or_default();
                        *entry += if k == op::LABEL { v.saturating_sub(1) } else { v };
                    }
                }
                continue;
            }
            *h.entry(ins.op).or_default() += 1;
        }
    }
    memo.insert(f, h.clone());
    h
}

fn detect_helpers(index: &ModuleIndex<'_>, entry: u32, bodies: &HashMap<u32, Vec<Ins<'_>>>) -> Helpers {
    let sig = |f: u32| {
        let body = &bodies[&f];
        let mut ops = Counter::new();
        let mut calls = Vec::new();
        for ins in body {
            if ins.op == op::LABEL {
                continue;
            }
            if !is_skipped(ins.op) {
                *ops.entry(ins.op).or_default() += 1;
                if ins.op == op::FUNCTION_CALL {
                    calls.extend(ins.args.first().copied());
                }
            }
        }
        (ops, calls)
    };
    let func_sig = |f: u32| -> Option<(u32, Vec<u32>)> {
        let func = index.function(f)?;
        match index.type_of(func.func_type) {
            Some(SpvType::Function { ret, params }) => Some((*ret, params.clone())),
            _ => None,
        }
    };
    let u32t = |t: u32| index.int_type(t) == Some((32, false));
    let u64t = |t: u32| index.int_type(t) == Some((64, false));
    let f32t = |t: u32| index.float_type(t) == Some(32);
    let mut ids: Vec<u32> = bodies.keys().copied().filter(|&f| f != entry).collect();
    ids.sort_unstable();
    let count = |ops: &Counter, k: u16| ops.get(&k).copied().unwrap_or(0);
    let mut found = Helpers::default();
    for &f in &ids {
        let (ops, calls) = sig(f);
        let ftz_sig = func_sig(f).is_some_and(|(ret, params)| params.len() == 1 && params[0] == ret && (u32t(ret) || f32t(ret)));
        let n: u64 = ops.values().sum();
        let bit_ftz = count(&ops, op::BITWISE_AND) == 2 && count(&ops, op::I_EQUAL) == 1 && count(&ops, op::SELECT) == 1;
        let fp_ftz = count(&ops, op::F_UNORD_GREATER_THAN_EQUAL) == 1 && count(&ops, op::SELECT) == 1;
        if ftz_sig && n <= 6 && (bit_ftz || fp_ftz) && calls.is_empty() {
            found.ftz.push(f);
        }
    }
    for &f in &ids {
        if found.ftz.contains(&f) {
            continue;
        }
        let (ops, _) = sig(f);
        let Some((ret, params)) = func_sig(f) else { continue };
        let has_fma = bodies[&f].iter().any(|i| i.op == op::EXT_INST && i.args.get(1) == Some(&glsl_op::FMA));
        let legacy_zero_select = count(&ops, op::LOGICAL_OR) >= 1
            && count(&ops, op::SELECT) >= 1
            && count(&ops, op::F_ORD_EQUAL) + count(&ops, op::F_ORD_LESS_THAN) + count(&ops, op::I_EQUAL) >= 1;
        let table_sig = u32t(ret) && matches!(params.len(), 5 | 6) && u64t(params[0]) && params[1..].iter().all(|&t| u32t(t));
        if table_sig && count(&ops, op::CONVERT_U_TO_PTR) >= 1 && count(&ops, op::LOAD) >= 1 {
            found.table.push(f);
        } else if f32t(ret) && params.len() == 2 && params.iter().all(|&t| f32t(t)) && count(&ops, op::F_MUL) >= 1 && legacy_zero_select {
            found.lmul.push(f);
        } else if f32t(ret)
            && params.len() == 3
            && params.iter().all(|&t| f32t(t))
            && (count(&ops, op::F_MUL) >= 1 || has_fma)
            && count(&ops, op::F_ADD) >= 1
            && legacy_zero_select
        {
            found.lmul.push(f);
        }
    }
    found
}

/// Decoded bodies (between `OpFunction` and `OpFunctionEnd`) of every function in the module.
fn function_bodies<'a>(index: &ModuleIndex<'a>) -> HashMap<u32, Vec<Ins<'a>>> {
    let mut bodies = HashMap::with_capacity(index.functions.len());
    for func in &index.functions {
        let all = index.function_instructions(func);
        let inner = all.get(1..all.len().saturating_sub(1)).unwrap_or(&[]);
        bodies.insert(func.id, inner.iter().map(|i| decode(*i)).collect());
    }
    bodies
}

/// Helper-census class of a non-entry module function (`check --helper-census`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HelperBucket {
    Ftz,
    Lmul,
    Table,
    F64ToF32,
    H2f,
    F2h,
    F32Unary,
    PackF32,
    Dot2,
    Bvh,
    U32Unary,
    U32Binary,
    U32Ternary,
    Other,
}

impl HelperBucket {
    pub const ALL: &'static [HelperBucket] = &[
        Self::Ftz,
        Self::Lmul,
        Self::Table,
        Self::F64ToF32,
        Self::H2f,
        Self::F2h,
        Self::F32Unary,
        Self::PackF32,
        Self::Dot2,
        Self::Bvh,
        Self::U32Unary,
        Self::U32Binary,
        Self::U32Ternary,
        Self::Other,
    ];
    pub const COUNT: usize = 14;

    pub const fn name(self) -> &'static str {
        match self {
            Self::Ftz => "ftz",
            Self::Lmul => "lmul",
            Self::Table => "table",
            Self::F64ToF32 => "f64_to_f32",
            Self::H2f => "h2f",
            Self::F2h => "f2h",
            Self::F32Unary => "f32_unary",
            Self::PackF32 => "pack_f32",
            Self::Dot2 => "dot2",
            Self::Bvh => "bvh",
            Self::U32Unary => "u32_unary",
            Self::U32Binary => "u32_binary",
            Self::U32Ternary => "u32_ternary",
            Self::Other => "other",
        }
    }

    pub const fn index(self) -> usize {
        self as usize
    }
}

const _: () = assert!(HelperBucket::ALL.len() == HelperBucket::COUNT);

/// Signature class of `f`: one char per type (return first), `u`=u32 `U`=u64 `f`=f32 `d`=f64 `4`=uvec4 `3`=vec3<f32>.
fn signature_bucket(index: &ModuleIndex<'_>, f: u32) -> HelperBucket {
    let Some(SpvType::Function { ret, params }) = index.function(f).and_then(|func| index.type_of(func.func_type)) else {
        return HelperBucket::Other;
    };
    let vector_of = |t: u32, count: u32, elem: &dyn Fn(u32) -> bool| matches!(index.type_of(t), Some(SpvType::Vector { elem: e, count: n }) if *n == count && elem(*e));
    let u32t = |t: u32| index.int_type(t) == Some((32, false));
    let f32t = |t: u32| index.float_type(t) == Some(32);
    let kind = |t: u32| {
        if u32t(t) {
            'u'
        } else if index.int_type(t) == Some((64, false)) {
            'U'
        } else if f32t(t) {
            'f'
        } else if index.float_type(t) == Some(64) {
            'd'
        } else if vector_of(t, 4, &u32t) {
            '4'
        } else if vector_of(t, 3, &f32t) {
            '3'
        } else {
            '?'
        }
    };
    let sig: String = std::iter::once(*ret).chain(params.iter().copied()).map(kind).collect();
    match sig.as_str() {
        "ud" => HelperBucket::F64ToF32,
        "fu" => HelperBucket::H2f,
        "uf" => HelperBucket::F2h,
        "ff" => HelperBucket::F32Unary,
        "uff" | "ufuu" => HelperBucket::PackF32,
        "uuuuuu" => HelperBucket::Dot2,
        "4UuUf333" => HelperBucket::Bvh,
        "uu" => HelperBucket::U32Unary,
        "uuu" => HelperBucket::U32Binary,
        "uuuu" => HelperBucket::U32Ternary,
        _ => HelperBucket::Other,
    }
}

/// Body-shape classes (`detect_helpers`) win over the signature class.
fn classify_helper(index: &ModuleIndex<'_>, helpers: &Helpers, f: u32) -> HelperBucket {
    if helpers.ftz.contains(&f) {
        HelperBucket::Ftz
    } else if helpers.lmul.contains(&f) {
        HelperBucket::Lmul
    } else if helpers.table.contains(&f) {
        HelperBucket::Table
    } else {
        signature_bucket(index, f)
    }
}

/// Per-module helper census: one instruction pass plus helper classification, no def-use or S-1 analysis.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ModuleHelperCensus {
    pub spirv_words: u64,
    pub spirv_insns: u64,
    pub op_control_barrier: u64,
    pub op_select: u64,
    pub op_phi: u64,
    pub total_op_function_calls: u64,
    pub entry_helper_calls: u64,
    pub has_float16: bool,
    pub has_float64: bool,
    pub bucket_entry_calls: [u64; HelperBucket::COUNT],
    pub bucket_defs: [u64; HelperBucket::COUNT],
}

pub fn scan_helper_census_index(index: &ModuleIndex<'_>) -> Result<ModuleHelperCensus, String> {
    let entry = index.entry_points.first().ok_or("module has no entry point")?.func_id;
    let entry_fn = index.function(entry).ok_or("entry function has no body")?;
    let has_cap = |c: u32| index.capabilities.iter().any(|d| d.capability == c);
    let has_float = |w: u32| index.types.values().any(|t| matches!(t, SpvType::Float { width } if *width == w));
    let mut m = ModuleHelperCensus {
        spirv_words: index.words().len() as u64,
        spirv_insns: index.instructions.len() as u64,
        has_float16: has_cap(cap::FLOAT16) || has_float(16),
        has_float64: has_cap(cap::FLOAT64) || has_float(64),
        ..ModuleHelperCensus::default()
    };
    for inst in &index.instructions {
        match inst.opcode {
            op::CONTROL_BARRIER => m.op_control_barrier += 1,
            op::SELECT => m.op_select += 1,
            op::PHI => m.op_phi += 1,
            op::FUNCTION_CALL => m.total_op_function_calls += 1,
            _ => {}
        }
    }
    let bodies = function_bodies(index);
    let helpers = detect_helpers(index, entry, &bodies);
    let mut buckets = HashMap::with_capacity(index.functions.len());
    for func in index.functions.iter().filter(|f| f.id != entry) {
        let b = classify_helper(index, &helpers, func.id);
        m.bucket_defs[b.index()] += 1;
        buckets.insert(func.id, b);
    }
    for inst in index.function_instructions(entry_fn).iter().filter(|i| i.opcode == op::FUNCTION_CALL) {
        let callee = decode(*inst).args.first().copied();
        let b = callee.and_then(|c| buckets.get(&c).copied()).unwrap_or(HelperBucket::Other);
        m.entry_helper_calls += 1;
        m.bucket_entry_calls[b.index()] += 1;
    }
    Ok(m)
}

pub fn scan_helper_census(words: &[u32]) -> Result<ModuleHelperCensus, String> {
    let index = ModuleIndex::build(words).map_err(|e| format!("malformed SPIR-V: {e}"))?;
    scan_helper_census_index(&index)
}

/// Helper census of one wave width (or the sum of several, see [`HelperCensusReport::total`]).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WaveHelperCensus {
    pub wave: u32,
    pub elapsed_ms: u64,
    pub translated: u64,
    pub refused: u64,
    pub faulted: u64,
    pub panics: u64,
    pub spirv_words: u64,
    pub spirv_insns: u64,
    pub op_control_barrier: u64,
    pub op_select: u64,
    pub op_phi: u64,
    pub total_op_function_calls: u64,
    pub entry_helper_calls: u64,
    pub float16_modules: u64,
    pub float64_modules: u64,
    pub wave_models: BTreeMap<String, u64>,
    pub fp32_modes: BTreeMap<String, u64>,
    pub bucket_entry_calls: [u64; HelperBucket::COUNT],
    pub bucket_modules: [u64; HelperBucket::COUNT],
    pub bucket_defs: [u64; HelperBucket::COUNT],
}

impl WaveHelperCensus {
    pub fn new(wave: u32) -> Self {
        Self { wave, ..Self::default() }
    }

    pub fn observe_module(&mut self, wave_model: &str, fp32_mode: &str, m: &ModuleHelperCensus) {
        self.translated += 1;
        self.spirv_words += m.spirv_words;
        self.spirv_insns += m.spirv_insns;
        self.op_control_barrier += m.op_control_barrier;
        self.op_select += m.op_select;
        self.op_phi += m.op_phi;
        self.total_op_function_calls += m.total_op_function_calls;
        self.entry_helper_calls += m.entry_helper_calls;
        self.float16_modules += u64::from(m.has_float16);
        self.float64_modules += u64::from(m.has_float64);
        *self.wave_models.entry(wave_model.to_string()).or_default() += 1;
        *self.fp32_modes.entry(fp32_mode.to_string()).or_default() += 1;
        for i in 0..HelperBucket::COUNT {
            self.bucket_entry_calls[i] += m.bucket_entry_calls[i];
            self.bucket_defs[i] += m.bucket_defs[i];
            self.bucket_modules[i] += u64::from(m.bucket_entry_calls[i] > 0);
        }
    }

    /// Adds `other`'s counts; `self.wave` is kept.
    pub fn merge(&mut self, other: &WaveHelperCensus) {
        self.elapsed_ms += other.elapsed_ms;
        self.translated += other.translated;
        self.refused += other.refused;
        self.faulted += other.faulted;
        self.panics += other.panics;
        self.spirv_words += other.spirv_words;
        self.spirv_insns += other.spirv_insns;
        self.op_control_barrier += other.op_control_barrier;
        self.op_select += other.op_select;
        self.op_phi += other.op_phi;
        self.total_op_function_calls += other.total_op_function_calls;
        self.entry_helper_calls += other.entry_helper_calls;
        self.float16_modules += other.float16_modules;
        self.float64_modules += other.float64_modules;
        for (k, v) in &other.wave_models {
            *self.wave_models.entry(k.clone()).or_default() += v;
        }
        for (k, v) in &other.fp32_modes {
            *self.fp32_modes.entry(k.clone()).or_default() += v;
        }
        for i in 0..HelperBucket::COUNT {
            self.bucket_entry_calls[i] += other.bucket_entry_calls[i];
            self.bucket_modules[i] += other.bucket_modules[i];
            self.bucket_defs[i] += other.bucket_defs[i];
        }
    }

    fn render_into(&self, out: &mut String, label: &str) {
        let _ = writeln!(
            out,
            "{label}: translated {}, refused {}, faulted {}, panics {}, elapsed {} ms",
            self.translated, self.refused, self.faulted, self.panics, self.elapsed_ms
        );
        let _ = writeln!(
            out,
            "  spirv words {}, insns {}, OpControlBarrier {}, OpSelect {}, OpPhi {}",
            self.spirv_words, self.spirv_insns, self.op_control_barrier, self.op_select, self.op_phi
        );
        let _ = writeln!(
            out,
            "  Float16 modules {}, Float64 modules {}, entry_helper_calls {} of {} total_op_function_calls",
            self.float16_modules, self.float64_modules, self.entry_helper_calls, self.total_op_function_calls
        );
        for (title, dist) in [("WaveModel", &self.wave_models), ("EntryFp32Mode", &self.fp32_modes)] {
            let mut rows: Vec<(&String, &u64)> = dist.iter().collect();
            rows.sort_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));
            let body = if rows.is_empty() { "(none)".to_string() } else { rows.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join(", ") };
            let _ = writeln!(out, "  {title}: {body}");
        }
        let mut buckets: Vec<HelperBucket> =
            HelperBucket::ALL.iter().copied().filter(|b| self.bucket_entry_calls[b.index()] > 0 || self.bucket_defs[b.index()] > 0).collect();
        buckets.sort_by(|a, b| {
            let (x, y) = (a.index(), b.index());
            self.bucket_entry_calls[y]
                .cmp(&self.bucket_entry_calls[x])
                .then_with(|| self.bucket_defs[y].cmp(&self.bucket_defs[x]))
                .then_with(|| a.name().cmp(b.name()))
        });
        if buckets.is_empty() {
            let _ = writeln!(out, "  helper buckets: (none)");
            return;
        }
        let _ = writeln!(out, "  helper buckets: {:<12} {:>12} {:>9} {:>9}", "bucket", "entry_calls", "modules", "defs");
        for b in buckets {
            let i = b.index();
            let _ = writeln!(
                out,
                "                  {:<12} {:>12} {:>9} {:>9}",
                b.name(),
                self.bucket_entry_calls[i],
                self.bucket_modules[i],
                self.bucket_defs[i]
            );
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HelperCensusReport {
    pub waves: Vec<WaveHelperCensus>,
}

impl HelperCensusReport {
    pub fn total(&self) -> WaveHelperCensus {
        let mut total = WaveHelperCensus::new(0);
        self.waves.iter().for_each(|w| total.merge(w));
        total
    }

    pub fn render(&self, header: &str) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "{header}");
        for w in &self.waves {
            w.render_into(&mut out, &format!("w{}", w.wave));
        }
        if self.waves.len() > 1 {
            self.total().render_into(&mut out, "total");
        }
        out
    }
}

/// Ownership, totals and S-1 census of one module (only the entry function's body plus its inlined helpers).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CatCost {
    pub ops: u64,
    pub weighted: f64,
    pub blocks: u64,
}

/// S-1 census: reads in the entry body against distinct value-numbered keys (provenance + dword).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct S1Census {
    pub ssbo_reads: u64,
    pub ssbo_keys: u64,
    pub ssbo_ro_reads: u64,
    pub ssbo_ro_keys: u64,
    pub ssbo_vars_written: u64,
    pub bda_reads: u64,
    pub bda_keys: u64,
    pub bda_stores: u64,
    pub table_calls: u64,
    pub table_keys: u64,
}

#[derive(Debug, Clone)]
pub struct CostReport {
    pub analysis_ms: f64,
    pub helpers: Helpers,
    pub cats: Vec<CatCost>,
    pub top_ops: Vec<Vec<(u16, u64)>>,
    pub s1: S1Census,
}

impl CostReport {
    pub fn total_ops(&self) -> u64 {
        self.cats.iter().map(|c| c.ops).sum()
    }

    pub fn weighted_ops(&self) -> f64 {
        self.cats.iter().map(|c| c.weighted).sum()
    }

    pub fn blocks(&self) -> u64 {
        self.cats.iter().map(|c| c.blocks).sum()
    }

    pub fn proxy_sass(&self) -> f64 {
        self.weighted_ops() * SASS_PER_WEIGHTED_OP
    }

    pub fn group_sass(&self, group: Group) -> f64 {
        Cat::ALL.iter().zip(&self.cats).filter(|(c, _)| c.group() == group).map(|(_, k)| k.weighted).sum::<f64>() * SASS_PER_WEIGHTED_OP
    }

    pub fn est_compile_seconds(&self) -> f64 {
        est_compile_seconds(self.proxy_sass(), self.blocks())
    }

    pub fn summary(&self) -> CostSummary {
        CostSummary {
            ops: self.total_ops(),
            proxy_sass: self.proxy_sass(),
            blocks: self.blocks(),
            float_sass: self.group_sass(Group::FloatEmulation),
            memory_sass: self.group_sass(Group::MemoryDescriptor),
            core_sass: self.group_sass(Group::Core),
            s1: self.s1,
        }
    }

    pub fn render(&self, label: &str) -> String {
        let total_ops = self.total_ops().max(1) as f64;
        let weighted = self.weighted_ops().max(f64::MIN_POSITIVE);
        let mut out = String::new();
        let _ = writeln!(
            out,
            "== cost {label}: inlined ops {} weighted {:.0} proxy SASS {:.0} blocks {} est compile {:.1}s (model, +-30%), analysis {:.0} ms ==",
            self.total_ops(),
            self.weighted_ops(),
            self.proxy_sass(),
            self.blocks(),
            self.est_compile_seconds(),
            self.analysis_ms
        );
        let _ = writeln!(
            out,
            "helpers: ftz {} lmul {} table {}  (detected by body shape)",
            fmt_ids(&self.helpers.ftz),
            fmt_ids(&self.helpers.lmul),
            fmt_ids(&self.helpers.table)
        );
        let _ = writeln!(out, "{:<18} {:>8} {:>6} {:>9} {:>6} {:>9} {:>7}  top ops", "category", "ops", "ops%", "weighted", "w%", "sass", "blocks");
        let mut rows: Vec<usize> = (0..Cat::ALL.len()).filter(|&i| self.cats[i].ops > 0).collect();
        rows.sort_by(|&a, &b| self.cats[b].weighted.total_cmp(&self.cats[a].weighted).then(a.cmp(&b)));
        for i in rows {
            let c = self.cats[i];
            let top: Vec<String> = self.top_ops[i].iter().map(|(o, n)| format!("{} {n}", op_name(*o).trim_start_matches("Op"))).collect();
            let _ = writeln!(
                out,
                "{:<18} {:>8} {:>5.1}% {:>9.0} {:>5.1}% {:>9.0} {:>7}  {}",
                Cat::ALL[i].name(),
                c.ops,
                100.0 * c.ops as f64 / total_ops,
                c.weighted,
                100.0 * c.weighted / weighted,
                c.weighted * SASS_PER_WEIGHTED_OP,
                c.blocks,
                top.join(", ")
            );
        }
        for g in Group::ALL {
            let _ = writeln!(out, "group {:<18} sass {:>9.0} ({:.1}%)", g.name(), self.group_sass(g), 100.0 * self.group_sass(g) / self.proxy_sass().max(f64::MIN_POSITIVE));
        }
        out.push_str(&self.s1.render());
        out
    }

    pub fn to_json(&self) -> Value {
        let cats: Vec<Value> = Cat::ALL
            .iter()
            .zip(&self.cats)
            .filter(|(_, c)| c.ops > 0)
            .map(|(cat, c)| json!({"category": cat.name(), "group": cat.group().name(), "ops": c.ops, "weighted": c.weighted, "sass": c.weighted * SASS_PER_WEIGHTED_OP, "blocks": c.blocks}))
            .collect();
        json!({
            "model": {"sass_per_weighted_op": SASS_PER_WEIGHTED_OP, "branch_weight": BRANCH_WEIGHT},
            "analysis_ms": self.analysis_ms,
            "inlined_ops": self.total_ops(),
            "weighted_ops": self.weighted_ops(),
            "proxy_sass": self.proxy_sass(),
            "blocks": self.blocks(),
            "est_compile_seconds": self.est_compile_seconds(),
            "helpers": {"ftz": self.helpers.ftz, "lmul": self.helpers.lmul, "table": self.helpers.table},
            "categories": cats,
            "groups": Group::ALL.iter().map(|g| json!({"group": g.name(), "sass": self.group_sass(*g)})).collect::<Vec<_>>(),
            "s1": self.s1.to_json(),
        })
    }
}

fn fmt_ids(ids: &[u32]) -> String {
    if ids.is_empty() { "-".to_string() } else { ids.iter().map(|i| format!("%{i}")).collect::<Vec<_>>().join(",") }
}

impl S1Census {
    fn render(&self) -> String {
        format!(
            "S-1 census (SPIR-V-level approximation of the IR census, not the IR census; entry body, SPIR-V value numbering): ssbo reads {} -> {} distinct keys; never-written roots (variable + constant descriptor index) {} -> {} ({} written vars); bda reads {} -> {} keys ({} bda stores); table calls {} -> {} distinct\n",
            self.ssbo_reads, self.ssbo_keys, self.ssbo_ro_reads, self.ssbo_ro_keys, self.ssbo_vars_written, self.bda_reads, self.bda_keys, self.bda_stores, self.table_calls, self.table_keys
        )
    }

    pub fn to_json(&self) -> Value {
        json!({
            "ssbo_reads": self.ssbo_reads, "ssbo_keys": self.ssbo_keys, "ssbo_ro_reads": self.ssbo_ro_reads, "ssbo_ro_keys": self.ssbo_ro_keys,
            "ssbo_vars_written": self.ssbo_vars_written, "bda_reads": self.bda_reads, "bda_keys": self.bda_keys, "bda_stores": self.bda_stores,
            "table_calls": self.table_calls, "table_keys": self.table_keys,
            "approximation": "SPIR-V-level approximation of the IR census: value numbering over pure ops, helper calls and IAdd-constant chains; Phi/Load/atomic results and cyclic operands are opaque; read-only = no write to the same variable + constant descriptor index (any dynamic-index write taints the variable)",
        })
    }
}

/// Anchored on dbba (55 s, 160.6k SASS, 14,153 blocks); over-predicts the largest modules.
pub fn est_compile_seconds(proxy_sass: f64, blocks: u64) -> f64 {
    ANCHOR_SECONDS * (proxy_sass / ANCHOR_SASS).powf(EXPONENT_SASS) * (blocks.max(1) as f64 / ANCHOR_BLOCKS).powf(EXPONENT_BLOCKS)
}

struct Walker<'a, 'm> {
    index: &'m ModuleIndex<'a>,
    main: &'m [Ins<'a>],
    pos: HashMap<u32, usize>,
}

impl Walker<'_, '_> {
    fn def(&self, id: u32) -> Option<&Ins<'_>> {
        self.pos.get(&id).map(|&i| &self.main[i])
    }

    fn const_is(&self, id: u32, v: u32) -> bool {
        matches!(self.index.constants.get(&id), Some(SpvConst::Int { width: 32, bits, .. }) if *bits == u64::from(v))
    }

    fn const_u32(&self, id: u32) -> Option<u32> {
        match self.index.constants.get(&id) {
            Some(SpvConst::Int { width: 32, bits, .. }) => Some(*bits as u32),
            _ => None,
        }
    }

    fn const_f32_bits(&self, id: u32) -> Option<u32> {
        match self.index.constants.get(&id) {
            Some(SpvConst::Float { width: 32, bits }) => Some(*bits as u32),
            Some(SpvConst::Null { type_id }) if self.index.float_type(*type_id) == Some(32) => Some(0),
            _ => None,
        }
    }

    fn const_f32_is(&self, id: u32, bits: u32) -> bool {
        self.const_f32_bits(id) == Some(bits)
    }

    fn const_f32_is_zero(&self, id: u32) -> bool {
        self.const_f32_bits(id).is_some_and(|b| (b & ABS_MASK) == 0)
    }

    fn is_bool(&self, ty: u32) -> bool {
        matches!(self.index.types.get(&ty), Some(SpvType::Bool))
    }
}

struct BlockRange {
    label: u32,
    start: usize,
    end: usize,
}

/// Cost model of the module's entry function with every helper inlined.
pub fn analyze<'a>(index: &ModuleIndex<'a>, want_detail: bool) -> Result<CostReport, String> {
    let started = std::time::Instant::now();
    let entry = index.entry_points.first().ok_or("module has no entry point")?.func_id;
    let bodies = function_bodies(index);
    let main = bodies.get(&entry).ok_or("entry function has no body")?;
    let helpers = detect_helpers(index, entry, &bodies);
    let mut memo = HashMap::new();
    let n = main.len();
    let w = Walker { index, main, pos: main.iter().enumerate().filter(|(_, i)| i.rid != 0).map(|(k, i)| (i.rid, k)).collect() };

    let mut users_start = vec![0u32; n + 1];
    for ins in main {
        for_each_value(ins, |x| {
            if let Some(&d) = w.pos.get(&x) {
                users_start[d + 1] += 1;
            }
        });
    }
    for i in 0..n {
        users_start[i + 1] += users_start[i];
    }
    let mut users = vec![0u32; users_start[n] as usize];
    let mut fill = users_start.clone();
    for (k, ins) in main.iter().enumerate() {
        for_each_value(ins, |x| {
            if let Some(&d) = w.pos.get(&x) {
                users[fill[d] as usize] = k as u32;
                fill[d] += 1;
            }
        });
    }
    let users_of = |d: usize| &users[users_start[d] as usize..users_start[d + 1] as usize];

    let mut blocks: Vec<BlockRange> = Vec::new();
    for (k, ins) in main.iter().enumerate() {
        if ins.op == op::LABEL {
            if let Some(last) = blocks.last_mut() {
                last.end = k;
            }
            blocks.push(BlockRange { label: ins.rid, start: k, end: n });
        }
    }
    let block_of: HashMap<u32, usize> = blocks.iter().enumerate().map(|(i, b)| (b.label, i)).collect();

    let mut owner: Vec<Option<Cat>> = vec![None; n];
    let claim = |owner: &mut Vec<Option<Cat>>, i: usize, c: Cat| {
        if owner[i].is_none() {
            owner[i] = Some(c);
        }
    };

    for b in &blocks {
        let ti = b.end - 1;
        let term = &main[ti];
        if term.op != op::BRANCH_CONDITIONAL || b.end - b.start < 2 || main[ti - 1].op != op::SELECTION_MERGE || term.args.len() < 3 {
            continue;
        }
        let merge = main[ti - 1].args[0];
        let (cond, t, f) = (term.args[0], term.args[1], term.args[2]);
        let arms: Vec<u32> = [t, f].into_iter().filter(|&x| x != merge).collect();
        let [arm_label] = arms[..] else { continue };
        let Some(&ai) = block_of.get(&arm_label) else { continue };
        let arm = &blocks[ai];
        if arm.end - arm.start < 2 {
            continue;
        }
        let inner = &main[arm.start + 1..arm.end - 1];
        let has = |o: u16| inner.iter().any(|i| i.op == o);
        let arm_ends_in_branch = main[arm.end - 1].op == op::BRANCH;
        let kind = if has(op::CONVERT_U_TO_PTR) && has(op::LOAD) && inner.len() <= 6 {
            Cat::GBda
        } else if has(op::ACCESS_CHAIN) && has(op::LOAD) && inner.len() <= 3 && arm_ends_in_branch {
            Cat::GSsbo
        } else if !arm_ends_in_branch && w.def(cond).is_some_and(|d| matches!(d.op, op::LOGICAL_AND | op::U_LESS_THAN | op::U_LESS_THAN_EQUAL)) {
            Cat::GGroup
        } else {
            continue;
        };
        claim(&mut owner, ti, kind);
        claim(&mut owner, ti - 1, kind);
        for j in arm.start..arm.end {
            let o = main[j].op;
            if o == op::LOAD {
                claim(&mut owner, j, Cat::MemPayload);
            } else if matches!(o, op::LABEL | op::BRANCH) {
                claim(&mut owner, j, kind);
            } else if matches!(kind, Cat::GBda | Cat::GSsbo) {
                claim(&mut owner, j, if kind == Cat::GBda { Cat::GBdaArm } else { Cat::GSsboArm });
            }
        }
        if let Some(&mi) = block_of.get(&merge) {
            let m = &blocks[mi];
            claim(&mut owner, m.start, kind);
            for j in m.start + 1..m.end {
                if main[j].op != op::PHI {
                    break;
                }
                claim(&mut owner, j, kind);
            }
        }
    }

    for (i, ins) in main.iter().enumerate() {
        match ins.op {
            op::FUNCTION_CALL => {
                let c = ins.args.first().copied().unwrap_or(0);
                let cat = if helpers.ftz.contains(&c) {
                    Cat::Ftz
                } else if helpers.lmul.contains(&c) {
                    Cat::Lmul
                } else if helpers.table.contains(&c) {
                    Cat::Table
                } else {
                    Cat::MathHelper
                };
                claim(&mut owner, i, cat);
            }
            _ if ins.rid == 0 => {}
            op::GROUP_NON_UNIFORM_BALLOT => claim(&mut owner, i, Cat::Lane),
            op::I_NOT_EQUAL => {
                let lane_test = ins.args.get(1).and_then(|&y| w.def(y)).filter(|y| y.op == op::BITWISE_AND).and_then(|y| y.args.first()).and_then(|&z| w.def(z));
                if lane_test.is_some_and(|z| z.op == op::SHIFT_RIGHT_LOGICAL) {
                    claim(&mut owner, i, Cat::Lane);
                }
            }
            op::ARRAY_LENGTH => claim(&mut owner, i, Cat::GLen),
            _ => {}
        }
    }

    let mut lane: HashSet<u32> = (0..n).filter(|&i| owner[i] == Some(Cat::Lane)).map(|i| main[i].rid).collect();
    let mut changed = true;
    while changed {
        changed = false;
        for (i, ins) in main.iter().enumerate() {
            if ins.rid == 0 || lane.contains(&ins.rid) {
                continue;
            }
            let lane_shaped = matches!(ins.op, op::LOGICAL_AND | op::LOGICAL_OR | op::LOGICAL_NOT | op::LOGICAL_EQUAL | op::COPY_OBJECT) || (ins.op == op::PHI && w.is_bool(ins.ty));
            if !lane_shaped {
                continue;
            }
            let mut any = false;
            for_each_value(ins, |x| any |= lane.contains(&x));
            if any {
                lane.insert(ins.rid);
                changed = true;
                claim(&mut owner, i, Cat::Lane);
            }
        }
    }

    for i in 0..n {
        let ins = &main[i];
        if ins.op != op::SELECT || owner[i].is_some() || ins.args.len() < 3 {
            continue;
        }
        let (c, t, f) = (ins.args[0], ins.args[1], ins.args[2]);
        let dc = w.def(c);
        if let Some(dc) = dc.filter(|d| d.op == op::I_EQUAL && d.args.len() >= 2) {
            let da = w.def(dc.args[0]).filter(|d| d.op == op::BITWISE_AND && d.args.len() >= 2 && w.const_is(d.args[1], EXP_MASK));
            let dt = w.def(t).filter(|d| d.op == op::BITWISE_AND && d.args.len() >= 2 && w.const_is(d.args[1], SIGN_MASK));
            if da.is_some() && dt.is_some() {
                owner[i] = Some(Cat::Ftz);
                for x in [c, dc.args[0], t] {
                    let d = w.pos[&x];
                    if users_of(d).len() <= 1 || x == c {
                        owner[d] = Some(Cat::Ftz);
                    }
                }
                continue;
            }
        }
        if let Some(dc) = dc.filter(|d| d.op == op::F_UNORD_GREATER_THAN_EQUAL && d.args.len() >= 2 && w.const_f32_is(d.args[1], F32_MIN_POSITIVE_BITS)) {
            let mag = dc.args[0];
            let fabs_id = if mag == t {
                Some(None)
            } else if w.def(mag).is_some_and(|d| d.op == op::EXT_INST && d.args.get(1) == Some(&glsl_op::F_ABS) && d.args.get(2) == Some(&t)) {
                Some(Some(mag))
            } else {
                None
            };
            let fmul_id = if w.const_f32_is(f, 0) {
                Some(None)
            } else if w.def(f).is_some_and(|d| {
                d.op == op::F_MUL
                    && d.args.len() >= 2
                    && ((d.args[0] == t && w.const_f32_is(d.args[1], 0)) || (d.args[1] == t && w.const_f32_is(d.args[0], 0)))
            }) {
                Some(Some(f))
            } else {
                None
            };
            if let (Some(fabs_id), Some(fmul_id)) = (fabs_id, fmul_id) {
                owner[i] = Some(Cat::Ftz);
                claim(&mut owner, w.pos[&c], Cat::Ftz);
                for opt in [fabs_id, fmul_id].into_iter().flatten() {
                    let d = w.pos[&opt];
                    if users_of(d).len() <= 1 {
                        claim(&mut owner, d, Cat::Ftz);
                    }
                }
                continue;
            }
        }
        if let Some(dc) = dc {
            if dc.op == op::U_GREATER_THAN && dc.args.len() >= 2 && w.const_is(dc.args[1], EXP_MASK) {
                let da = w.def(dc.args[0]).filter(|d| d.op == op::BITWISE_AND && d.args.len() >= 2 && w.const_is(d.args[1], ABS_MASK));
                if da.is_some() {
                    owner[i] = Some(Cat::NanChain);
                    continue;
                }
            }
            if dc.op == op::LOGICAL_AND
                && dc.args.iter().filter_map(|&y| w.def(y)).any(|d| d.op == op::U_GREATER_THAN && d.args.len() >= 2 && w.const_is(d.args[1], EXP_MASK))
            {
                owner[i] = Some(Cat::NanChain);
                continue;
            }
            let is_fma_op = |d: &Ins<'_>| d.op == op::F_MUL || (d.op == op::EXT_INST && d.args.get(1) == Some(&glsl_op::FMA));
            let is_zero_mul = |id: u32| {
                w.def(id).is_some_and(|d| {
                    d.op == op::F_MUL
                        && d.args.len() >= 2
                        && (w.const_f32_is_zero(d.args[0]) || w.const_f32_is_zero(d.args[1]))
                })
            };
            let is_fma_zero_add = |zero_id: u32, prod_id: u32| {
                let Some(p) = w.def(prod_id).filter(|p| p.op == op::EXT_INST && p.args.get(1) == Some(&glsl_op::FMA) && p.args.len() >= 5) else {
                    return false;
                };
                let c_arg = p.args[4];
                w.def(zero_id).is_some_and(|z| {
                    z.op == op::F_ADD
                        && z.args.len() >= 2
                        && ((w.const_f32_is_zero(z.args[0]) && z.args[1] == c_arg)
                            || (w.const_f32_is_zero(z.args[1]) && z.args[0] == c_arg))
                })
            };
            let is_zero_arm = |zero_id: u32, prod_id: u32| {
                w.const_f32_is_zero(zero_id) || is_zero_mul(zero_id) || is_fma_zero_add(zero_id, prod_id)
            };
            let fused_arms = if is_zero_arm(f, t) && !is_zero_mul(t) && w.def(t).is_some_and(is_fma_op) {
                Some((t, f))
            } else if is_zero_arm(t, f) && !is_zero_mul(f) && w.def(f).is_some_and(is_fma_op) {
                Some((f, t))
            } else {
                None
            };
            let fused_cmp = |id: u32| -> Option<(usize, Option<usize>)> {
                let &di = w.pos.get(&id)?;
                let d = &main[di];
                if d.op == op::F_UNORD_GREATER_THAN_EQUAL && d.args.len() >= 2 && w.const_f32_is(d.args[1], F32_MIN_POSITIVE_BITS) {
                    let fabs_d = w.pos.get(&d.args[0]).copied().filter(|&mi| {
                        let m = &main[mi];
                        m.op == op::EXT_INST && m.args.get(1) == Some(&glsl_op::F_ABS)
                    });
                    Some((di, fabs_d))
                } else if d.op == op::F_UNORD_NOT_EQUAL
                    && d.args.len() >= 2
                    && (w.const_f32_is_zero(d.args[0]) || w.const_f32_is_zero(d.args[1]))
                {
                    Some((di, None))
                } else {
                    None
                }
            };
            if let Some((prod_id, zero_id)) = fused_arms {
                let matched = if dc.op == op::LOGICAL_AND && dc.args.len() >= 2 {
                    match (fused_cmp(dc.args[0]), fused_cmp(dc.args[1])) {
                        (Some(c0), Some(c1)) => Some((Some(w.pos[&c]), [Some(c0), Some(c1)])),
                        _ => None,
                    }
                } else {
                    fused_cmp(c).map(|c0| (None, [Some(c0), None]))
                };
                if let Some((and_d, cmps)) = matched {
                    owner[i] = Some(Cat::LmulZero);
                    if let Some(ad) = and_d && users_of(ad).len() <= 1 {
                        claim(&mut owner, ad, Cat::LmulZero);
                    }
                    for (cmp_d, fabs_d) in cmps.into_iter().flatten() {
                        if users_of(cmp_d).len() <= 1 {
                            claim(&mut owner, cmp_d, Cat::LmulZero);
                        }
                        if let Some(fd) = fabs_d && users_of(fd).len() <= 1 {
                            claim(&mut owner, fd, Cat::LmulZero);
                        }
                    }
                    if let Some(&zd) = w.pos.get(&zero_id) && users_of(zd).len() <= 1 {
                        claim(&mut owner, zd, Cat::LmulZero);
                    }
                    if let Some(&pd) = w.pos.get(&prod_id) {
                        claim(&mut owner, pd, Cat::ComputeFp);
                    }
                    continue;
                }
            }
            if dc.op == op::LOGICAL_OR && w.def(f).is_some_and(is_fma_op) {
                owner[i] = Some(Cat::LmulZero);
            }
        }
    }

    for (i, ins) in main.iter().enumerate() {
        if ins.op == op::SELECT && ins.args.first().is_some_and(|c| lane.contains(c)) {
            claim(&mut owner, i, Cat::ExecSelect);
        }
    }

    for (i, ins) in main.iter().enumerate() {
        if ins.op != op::SELECT || ins.args.len() < 3 {
            continue;
        }
        let (dc, dt, df) = (w.def(ins.args[0]), w.def(ins.args[1]), w.def(ins.args[2]));
        let minmax = |d: &Ins<'_>| {
            d.op == op::EXT_INST && matches!(d.args.get(1), Some(&glsl_op::N_MAX | &glsl_op::N_MIN | &glsl_op::F_MAX | &glsl_op::F_MIN))
        };
        if dc.is_some_and(|d| d.op == op::F_ORD_EQUAL) && df.is_some_and(minmax) && dt.is_some_and(|d| d.op == op::BITCAST) {
            claim(&mut owner, i, Cat::SzeroMinmax);
        }
    }

    for _ in 0..3 {
        for i in (0..n).rev() {
            let ins = &main[i];
            if owner[i].is_some() || ins.rid == 0 || is_ownership_excluded(ins.op) {
                continue;
            }
            let us = users_of(i);
            if us.is_empty() {
                owner[i] = Some(Cat::DeadOrSide);
                continue;
            }
            let mut single = None;
            let mut uniform = true;
            for &u in us {
                match (owner[u as usize], single) {
                    (None, _) => {
                        uniform = false;
                        break;
                    }
                    (Some(c), None) => single = Some(c),
                    (Some(c), Some(s)) if c == s => {}
                    _ => {
                        uniform = false;
                        break;
                    }
                }
            }
            let (true, Some(c)) = (uniform, single) else { continue };
            owner[i] = match c {
                Cat::Ftz => Some(if is_boundary_op(ins.op) { Cat::FtzBoundary } else { family(ins.op) }),
                Cat::GSsbo | Cat::GSsboArm | Cat::GSsboAddr => Some(Cat::GSsboAddr),
                Cat::GBda | Cat::GBdaArm | Cat::GBdaAddr => Some(Cat::GBdaAddr),
                Cat::GGroup | Cat::GGroupAddr => Some(Cat::GGroupAddr),
                Cat::GLen | Cat::GLenAddr => Some(Cat::GLenAddr),
                Cat::Lane | Cat::ExecSelect => Some(Cat::Lane),
                Cat::SzeroMinmax | Cat::NanChain | Cat::LmulZero => Some(c),
                Cat::FtzBoundary | Cat::LmulBoundary => is_boundary_op(ins.op).then_some(c),
                Cat::Lmul => matches!(ins.op, op::BITCAST | op::COPY_OBJECT).then_some(Cat::LmulBoundary),
                Cat::Table => Some(Cat::TableArgs),
                _ => None,
            };
        }
    }

    for (i, ins) in main.iter().enumerate() {
        if owner[i].is_none() && ins.op == op::BITCAST {
            if let Some(&d) = ins.args.first().and_then(|s| w.pos.get(s)) {
                owner[i] = match owner[d] {
                    Some(Cat::Ftz) => Some(Cat::FtzBoundary),
                    Some(Cat::Lmul) => Some(Cat::LmulBoundary),
                    _ => None,
                };
            }
        }
    }
    let owner: Vec<Cat> = owner.into_iter().enumerate().map(|(i, o)| o.unwrap_or_else(|| family(main[i].op))).collect();

    let ncat = Cat::ALL.len();
    let mut cats = vec![CatCost::default(); ncat];
    let mut detail: Vec<Counter> = vec![Counter::new(); if want_detail { ncat } else { 0 }];
    let mut call_counts: BTreeMap<(usize, u32), u64> = BTreeMap::new();
    for (i, ins) in main.iter().enumerate() {
        if is_skipped(ins.op) {
            continue;
        }
        let c = owner[i] as usize;
        if ins.op == op::FUNCTION_CALL {
            *call_counts.entry((c, ins.args.first().copied().unwrap_or(0))).or_default() += 1;
            continue;
        }
        cats[c].ops += 1;
        cats[c].weighted += weight(ins.op);
        if ins.op == op::LABEL {
            cats[c].blocks += 1;
        }
        if want_detail {
            *detail[c].entry(ins.op).or_default() += 1;
        }
    }
    let mut helper_cost: HashMap<u32, HelperCost> = HashMap::new();
    for (&(c, callee), &times) in &call_counts {
        let h = helper_cost.entry(callee).or_insert_with(|| {
            let mut counts = inline_counts(callee, &bodies, &mut memo, 0);
            if let Some(labels) = counts.get_mut(&op::LABEL) {
                *labels = labels.saturating_sub(1);
            }
            let weighted = counts.iter().map(|(&o, &k)| weight(o) * k as f64).sum();
            HelperCost { ops: counts.values().sum(), weighted, blocks: counts.get(&op::LABEL).copied().unwrap_or(0), counts }
        });
        cats[c].ops += h.ops * times;
        cats[c].weighted += h.weighted * times as f64;
        cats[c].blocks += h.blocks * times;
        if want_detail {
            for (&o, &k) in &h.counts {
                *detail[c].entry(o).or_default() += k * times;
            }
        }
    }
    let top_ops = (0..ncat)
        .map(|c| {
            let mut v: Vec<(u16, u64)> = detail.get(c).map_or_else(Vec::new, |d| d.iter().map(|(&o, &k)| (o, k)).collect());
            v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
            v.truncate(TOP_OPS);
            v
        })
        .collect();
    let s1 = s1_census(&w, &helpers);
    Ok(CostReport { analysis_ms: started.elapsed().as_secs_f64() * 1e3, helpers, cats, top_ops, s1 })
}

/// Ops whose result depends only on their operands; helper calls count as pure when the caller says the callee is a module function.
fn is_pure(opcode: u16, callee_is_module_function: bool) -> bool {
    match opcode {
        op::FUNCTION_CALL => callee_is_module_function,
        op::ACCESS_CHAIN
        | op::IN_BOUNDS_ACCESS_CHAIN
        | op::ARRAY_LENGTH
        | op::CONVERT_U_TO_PTR
        | op::BITCAST
        | op::COPY_OBJECT
        | op::COMPOSITE_EXTRACT
        | op::COMPOSITE_CONSTRUCT
        | op::COMPOSITE_INSERT
        | op::VECTOR_SHUFFLE
        | op::EXT_INST
        | op::SELECT
        | op::IS_NAN
        | op::IS_INF
        | op::U_CONVERT
        | op::S_CONVERT
        | op::F_CONVERT
        | op::CONVERT_F_TO_U
        | op::CONVERT_F_TO_S
        | op::CONVERT_S_TO_F
        | op::CONVERT_U_TO_F => true,
        o => {
            (op::S_NEGATE..=op::F_MOD).contains(&o)
                || (op::LOGICAL_EQUAL..=op::LOGICAL_NOT).contains(&o)
                || (op::I_EQUAL..=op::F_UNORD_GREATER_THAN_EQUAL).contains(&o)
                || (op::SHIFT_RIGHT_LOGICAL..=op::BIT_COUNT).contains(&o)
        }
    }
}

fn commutative(opcode: u16) -> bool {
    matches!(
        opcode,
        op::I_ADD | op::I_MUL | op::BITWISE_AND | op::BITWISE_OR | op::BITWISE_XOR | op::LOGICAL_AND | op::LOGICAL_OR | op::I_EQUAL | op::I_NOT_EQUAL | op::F_ADD | op::F_MUL
    )
}

struct Numbering<'w, 'a, 'm> {
    w: &'w Walker<'a, 'm>,
    table: HashMap<Vec<u32>, u32>,
    memo: Vec<u32>,
    expanded: Vec<bool>,
    addk: HashMap<u32, (u32, u32)>,
    next: u32,
    table_fns: &'w [u32],
    fns: HashSet<u32>,
}

impl Numbering<'_, '_, '_> {
    fn fresh(&mut self) -> u32 {
        self.next += 1;
        self.next
    }

    fn intern(&mut self, key: Vec<u32>) -> u32 {
        if let Some(&v) = self.table.get(&key) {
            return v;
        }
        let v = self.fresh();
        self.table.insert(key, v);
        v
    }

    /// `Phi(Load p, k)` with a non-definition fallback: a bounds-guarded read keyed by its pointer, ignoring the guard.
    fn guarded_load(&self, ins: &Ins<'_>) -> Option<(u32, u32)> {
        let [v0, _, v1, _] = ins.args[..] else { return None };
        if ins.op != op::PHI {
            return None;
        }
        [(v0, v1), (v1, v0)].into_iter().find_map(|(loaded, fallback)| {
            let load = self.w.def(loaded).filter(|l| l.op == op::LOAD)?;
            self.w.def(fallback).is_none().then_some((*load.args.first()?, fallback))
        })
    }

    fn encoded(&self, id: u32) -> u32 {
        self.w.pos.get(&id).map_or(id << 1, |&p| self.memo[p] << 1 | 1)
    }

    /// Value number of `id`, encoded so definitions (odd) and foreign ids (even) never collide; a node whose operands loop back to an expanded ancestor is an opaque fresh key.
    fn number(&mut self, id: u32) -> u32 {
        let Some(&root) = self.w.pos.get(&id) else { return id << 1 };
        let mut stack = vec![root];
        while let Some(&d) = stack.last() {
            if self.memo[d] != 0 {
                stack.pop();
                continue;
            }
            let ins = &self.w.main[d];
            let guarded = self.guarded_load(ins);
            if guarded.is_none() && !is_pure(ins.op, ins.args.first().is_some_and(|c| self.fns.contains(c))) {
                self.memo[d] = self.fresh();
                stack.pop();
                continue;
            }
            let unresolved: Vec<usize> = match guarded {
                Some((ptr, _)) => self.w.pos.get(&ptr).copied().filter(|&p| self.memo[p] == 0).into_iter().collect(),
                None => ins.args.iter().filter_map(|a| self.w.pos.get(a).copied()).filter(|&p| self.memo[p] == 0).collect(),
            };
            if unresolved.iter().any(|&p| self.expanded[p]) {
                self.memo[d] = self.fresh();
                stack.pop();
                continue;
            }
            if !unresolved.is_empty() {
                self.expanded[d] = true;
                stack.extend(unresolved);
                continue;
            }
            if let Some((ptr, fallback)) = guarded {
                let key = vec![GUARDED_LOAD_KEY, ins.ty, self.encoded(ptr), self.encoded(fallback)];
                self.memo[d] = self.intern(key);
                stack.pop();
                continue;
            }
            let mut words: Vec<u32> = ins.args.iter().map(|&a| self.encoded(a)).collect();
            if commutative(ins.op) && words.len() == 2 && words[0] > words[1] {
                words.swap(0, 1);
            }
            let konst = (ins.op == op::I_ADD && ins.args.len() == 2).then(|| ins.args.iter().position(|&a| self.w.const_u32(a).is_some())).flatten();
            let vn = match konst {
                Some(k) => {
                    let c = self.w.const_u32(ins.args[k]).unwrap_or(0);
                    let other = self.encoded(ins.args[1 - k]);
                    let (base, off) = self.addk.get(&other).copied().unwrap_or((other, 0));
                    let off = off.wrapping_add(c);
                    let vn = self.intern(vec![u32::from(op::I_ADD) | 1 << 16, ins.ty, base, off]);
                    self.addk.insert(vn << 1 | 1, (base, off));
                    vn
                }
                None => self.intern([vec![u32::from(ins.op), ins.ty], words].concat()),
            };
            self.memo[d] = vn;
            stack.pop();
        }
        self.memo[root] << 1 | 1
    }
}

/// A descriptor-level pointer root: the variable plus its constant descriptor-array index, when it has one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Root {
    var: u32,
    descriptor: Option<u32>,
}

fn s1_census(w: &Walker<'_, '_>, helpers: &Helpers) -> S1Census {
    let main = w.main;
    let is_descriptor_array = |var: u32| {
        let pointee = w.index.variable(var).and_then(|v| match w.index.types.get(&v.result_type) {
            Some(SpvType::Pointer { pointee, .. }) => Some(*pointee),
            _ => None,
        });
        matches!(pointee.and_then(|t| w.index.types.get(&t)), Some(SpvType::Array { .. } | SpvType::RuntimeArray { .. }))
    };
    let root_of = |mut p: u32| -> Option<Root> {
        let mut first_index = None;
        for _ in 0..64 {
            match w.def(p) {
                Some(d) if matches!(d.op, op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN) => {
                    first_index = d.args.get(1).copied();
                    p = *d.args.first()?;
                }
                Some(_) => return None,
                None => {
                    let var = w.index.variable(p)?.id;
                    let descriptor = if is_descriptor_array(var) { first_index.and_then(|i| w.const_u32(i)) } else { None };
                    return Some(Root { var, descriptor });
                }
            }
        }
        None
    };
    let is_ssbo = |var: u32| w.index.variable(var).is_some_and(|v| v.storage_class == storage::STORAGE_BUFFER);
    let mut written: HashSet<Root> = HashSet::new();
    let mut s1 = S1Census::default();
    for ins in main {
        let ptr = match ins.op {
            op::STORE | op::ATOMIC_STORE | op::ATOMIC_EXCHANGE | op::ATOMIC_COMPARE_EXCHANGE | op::ATOMIC_I_INCREMENT | op::ATOMIC_I_DECREMENT => ins.args.first().copied(),
            o if (op::ATOMIC_I_ADD..=op::ATOMIC_XOR).contains(&o) => ins.args.first().copied(),
            _ => continue,
        };
        let Some(p) = ptr else { continue };
        match root_of(p) {
            Some(r) => {
                written.insert(r);
            }
            None if w.def(p).is_some_and(|d| d.op == op::CONVERT_U_TO_PTR) => s1.bda_stores += 1,
            None => {}
        }
    }
    s1.ssbo_vars_written = written.iter().map(|r| r.var).filter(|&v| is_ssbo(v)).collect::<HashSet<_>>().len() as u64;
    let is_written = |r: Root| written.iter().any(|x| x.var == r.var && (x.descriptor.is_none() || r.descriptor.is_none() || x.descriptor == r.descriptor));
    let fns: HashSet<u32> = w.index.functions.iter().map(|f| f.id).collect();
    let mut num = Numbering { w, table: HashMap::new(), memo: vec![0; main.len()], expanded: vec![false; main.len()], addk: HashMap::new(), next: 0, table_fns: &helpers.table, fns };
    let (mut ssbo, mut ssbo_ro, mut bda, mut tbl): (HashSet<u32>, HashSet<u32>, HashSet<u32>, HashSet<u32>) = Default::default();
    for ins in main {
        if ins.op == op::FUNCTION_CALL && ins.args.first().is_some_and(|c| num.table_fns.contains(c)) {
            s1.table_calls += 1;
            tbl.insert(num.number(ins.rid));
            continue;
        }
        if ins.op != op::LOAD {
            continue;
        }
        let Some(&p) = ins.args.first() else { continue };
        let root = root_of(p).filter(|r| is_ssbo(r.var));
        if let Some(r) = root {
            s1.ssbo_reads += 1;
            ssbo.insert(num.number(p));
            if !is_written(r) {
                s1.ssbo_ro_reads += 1;
                ssbo_ro.insert(num.number(p));
            }
        } else if w.def(p).is_some_and(|d| d.op == op::CONVERT_U_TO_PTR) {
            s1.bda_reads += 1;
            bda.insert(num.number(p));
        }
    }
    s1.ssbo_keys = ssbo.len() as u64;
    s1.ssbo_ro_keys = ssbo_ro.len() as u64;
    s1.bda_keys = bda.len() as u64;
    s1.table_keys = tbl.len() as u64;
    s1
}

/// What the corpus census keeps per module.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CostSummary {
    pub ops: u64,
    pub proxy_sass: f64,
    pub blocks: u64,
    pub float_sass: f64,
    pub memory_sass: f64,
    pub core_sass: f64,
    pub s1: S1Census,
}

#[derive(Debug, Clone, Copy)]
struct CensusRow {
    stage: HwStage,
    wave: u32,
    native_insns: u64,
    summary: CostSummary,
}

impl CensusRow {
    fn is_compute(&self) -> bool {
        self.stage == HwStage::Cs
    }

    fn est_seconds(&self) -> f64 {
        est_compile_seconds(self.summary.proxy_sass, self.summary.blocks)
    }

    fn native_floor(&self) -> bool {
        self.native_insns > NATIVE_FLOOR_INSNS
    }
}

/// Per-module cost rows of one parity run, keyed by canonical module key.
#[derive(Debug, Default)]
pub struct CostAudit {
    rows: Mutex<BTreeMap<String, CensusRow>>,
    failures: Mutex<BTreeMap<String, String>>,
}

#[derive(Default)]
struct Bucket {
    modules: u64,
    sass: f64,
    blocks: u64,
    float_sass: f64,
    memory_sass: f64,
    core_sass: f64,
    max_sass: f64,
}

impl Bucket {
    fn add(&mut self, s: &CostSummary) {
        self.modules += 1;
        self.sass += s.proxy_sass;
        self.blocks += s.blocks;
        self.float_sass += s.float_sass;
        self.memory_sass += s.memory_sass;
        self.core_sass += s.core_sass;
        self.max_sass = self.max_sass.max(s.proxy_sass);
    }
}

fn percentile(sorted: &[f64], pct: usize) -> f64 {
    sorted.get((sorted.len() * pct).div_ceil(100).saturating_sub(1)).copied().unwrap_or(0.0)
}

impl CostAudit {
    pub fn observe(&self, key: ModuleKey, stage: HwStage, native_insns: u64, summary: CostSummary) {
        self.rows.lock().unwrap_or_else(|e| e.into_inner()).insert(key.canonical_key(), CensusRow { stage, wave: key.wave, native_insns, summary });
    }

    /// Analyzes one translated module; a failure or panic is recorded and never reaches the gate verdict.
    pub fn observe_module(&self, key: ModuleKey, stage: HwStage, native_insns: u64, index: &ModuleIndex<'_>) {
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| analyze(index, false)));
        match outcome {
            Ok(Ok(report)) => self.observe(key, stage, native_insns, report.summary()),
            Ok(Err(e)) => self.fail(key, e),
            Err(_) => self.fail(key, "cost analysis panicked".to_string()),
        }
    }

    fn fail(&self, key: ModuleKey, why: String) {
        self.failures.lock().unwrap_or_else(|e| e.into_inner()).insert(key.canonical_key(), why);
    }

    pub fn len(&self) -> usize {
        self.rows.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    pub fn failure_count(&self) -> usize {
        self.failures.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn render(&self, top: usize) -> String {
        let rows = self.rows.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = String::new();
        let mut total = Bucket::default();
        let mut by_class: BTreeMap<(u32, &'static str), Bucket> = BTreeMap::new();
        for r in rows.values() {
            total.add(&r.summary);
            by_class.entry((r.wave, if r.is_compute() { "compute" } else { "graphics" })).or_default().add(&r.summary);
        }
        let _ = writeln!(
            out,
            "cost-report: {} modules ({} analysis failures), proxy SASS {:.0} ({:.0} float emulation, {:.0} memory/descriptor, {:.0} core), blocks {}",
            total.modules,
            self.failure_count(),
            total.sass,
            total.float_sass,
            total.memory_sass,
            total.core_sass,
            total.blocks
        );
        let _ = writeln!(out, "{:<5} {:<9} {:>8} {:>13} {:>11} {:>10} {:>10} {:>10}", "wave", "class", "modules", "proxy sass", "blocks", "max sass", "p95 sass", "p99 sass");
        for ((wave, class), b) in &by_class {
            let mut v: Vec<f64> = rows.values().filter(|r| r.wave == *wave && (if r.is_compute() { "compute" } else { "graphics" }) == *class).map(|r| r.summary.proxy_sass).collect();
            v.sort_by(f64::total_cmp);
            let _ = writeln!(out, "w{:<4} {:<9} {:>8} {:>13.0} {:>11} {:>10.0} {:>10.0} {:>10.0}", wave, class, b.modules, b.sass, b.blocks, b.max_sass, percentile(&v, 95), percentile(&v, 99));
        }
        let floor: Vec<&CensusRow> = rows.values().filter(|r| r.native_floor()).collect();
        let floor_sass: f64 = floor.iter().map(|r| r.summary.proxy_sass).sum();
        let over5 = |r: &&CensusRow| r.is_compute() && r.est_seconds() > COMPILE_BAR_SECONDS;
        let _ = writeln!(
            out,
            "native-floor class (> {NATIVE_FLOOR_INSNS} native insns, all decoded incl. waits/nops - not the spec 19.8k basis): {} modules ({} compute), proxy SASS {:.0}",
            floor.len(),
            floor.iter().filter(|r| r.is_compute()).count(),
            floor_sass
        );
        let compute_over5 = rows.values().filter(|r| over5(r)).count();
        let compute_total = rows.values().filter(|r| r.is_compute()).count();
        let _ = writeln!(out, "compute modules over {COMPILE_BAR_SECONDS:.0} s by the compile-time model (+-30%, over-predicts the largest): {compute_over5} of {compute_total}");
        let s1 = rows.values().fold(S1Census::default(), |mut a, r| {
            let s = &r.summary.s1;
            a.ssbo_reads += s.ssbo_reads;
            a.ssbo_keys += s.ssbo_keys;
            a.ssbo_ro_reads += s.ssbo_ro_reads;
            a.ssbo_ro_keys += s.ssbo_ro_keys;
            a.bda_reads += s.bda_reads;
            a.bda_keys += s.bda_keys;
            a.table_calls += s.table_calls;
            a.table_keys += s.table_keys;
            a
        });
        let _ = writeln!(
            out,
            "S-1 census (SPIR-V-level approximation of the IR census; per-module keys, summed): ssbo reads {} -> {} keys (never-written roots {} -> {}), bda reads {} -> {}, table calls {} -> {}",
            s1.ssbo_reads, s1.ssbo_keys, s1.ssbo_ro_reads, s1.ssbo_ro_keys, s1.bda_reads, s1.bda_keys, s1.table_calls, s1.table_keys
        );
        let mut ranked: Vec<(&String, &CensusRow)> = rows.iter().collect();
        ranked.sort_by(|a, b| b.1.summary.proxy_sass.total_cmp(&a.1.summary.proxy_sass).then_with(|| a.0.cmp(b.0)));
        let _ = writeln!(out, "top {top} by proxy SASS: key stage proxy_sass blocks native sass/native est_s");
        for (k, r) in ranked.into_iter().take(top) {
            let ratio = if r.native_insns > 0 { format!("{:.2}x", r.summary.proxy_sass / r.native_insns as f64) } else { "-".to_string() };
            let _ = writeln!(
                out,
                "  {k} {:?} {:.0} {} {} {ratio} {:.1}{}",
                r.stage,
                r.summary.proxy_sass,
                r.summary.blocks,
                r.native_insns,
                r.est_seconds(),
                if r.native_floor() { " native-floor" } else { "" }
            );
        }
        out
    }

    pub fn to_json(&self) -> Value {
        let rows = self.rows.lock().unwrap_or_else(|e| e.into_inner());
        let modules: Vec<Value> = rows
            .iter()
            .map(|(k, r)| {
                json!({
                    "key": k, "stage": format!("{:?}", r.stage), "wave": r.wave, "native_insns": r.native_insns, "native_floor": r.native_floor(),
                    "inlined_ops": r.summary.ops, "proxy_sass": r.summary.proxy_sass, "blocks": r.summary.blocks, "est_compile_seconds": r.est_seconds(),
                    "float_sass": r.summary.float_sass, "memory_sass": r.summary.memory_sass, "core_sass": r.summary.core_sass, "s1": r.summary.s1.to_json(),
                })
            })
            .collect();
        let failures = self.failures.lock().unwrap_or_else(|e| e.into_inner()).clone();
        json!({"schema": "vesuvite-corpus-cost/v1", "native_floor_insns": NATIVE_FLOOR_INSNS, "native_insns_basis": "all decoded RDNA2 instructions including waits and nops", "modules": modules, "failures": failures})
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inst(opcode: u16, operands: &[u32]) -> Vec<u32> {
        let mut v = vec![((operands.len() as u32 + 1) << 16) | u32::from(opcode)];
        v.extend_from_slice(operands);
        v
    }

    fn module(body: &[Vec<u32>]) -> Vec<u32> {
        module_caps(&[], body)
    }

    fn module_caps(caps: &[u32], body: &[Vec<u32>]) -> Vec<u32> {
        let mut words = vec![0x0723_0203, 0x0001_0600, 0, 400, 0];
        words.extend(inst(op::CAPABILITY, &[1]));
        caps.iter().for_each(|&c| words.extend(inst(op::CAPABILITY, &[c])));
        words.extend(inst(op::MEMORY_MODEL, &[0, 1]));
        words.extend(inst(op::ENTRY_POINT, &[5, 20, 0x6e69_616d, 0]));
        words.extend(inst(op::EXECUTION_MODE, &[20, 17, 1, 1, 1]));
        let types = [
            inst(op::TYPE_VOID, &[1]),
            inst(op::TYPE_FUNCTION, &[2, 1]),
            inst(op::TYPE_INT, &[3, 32, 0]),
            inst(op::TYPE_BOOL, &[4]),
            inst(op::CONSTANT, &[3, 5, EXP_MASK]),
            inst(op::CONSTANT, &[3, 6, SIGN_MASK]),
            inst(op::CONSTANT, &[3, 7, 0]),
            inst(op::CONSTANT, &[3, 8, 1]),
            inst(op::CONSTANT, &[3, 9, 2]),
            inst(op::TYPE_FUNCTION, &[10, 3, 3]),
            inst(op::TYPE_RUNTIME_ARRAY, &[11, 3]),
            inst(op::TYPE_STRUCT, &[12, 11]),
            inst(op::TYPE_POINTER, &[13, storage::STORAGE_BUFFER, 12]),
            inst(op::TYPE_POINTER, &[14, storage::STORAGE_BUFFER, 3]),
            inst(op::VARIABLE, &[13, 15, storage::STORAGE_BUFFER]),
            inst(op::TYPE_ARRAY, &[16, 12, 9]),
            inst(op::TYPE_POINTER, &[17, storage::STORAGE_BUFFER, 16]),
            inst(op::VARIABLE, &[17, 19, storage::STORAGE_BUFFER]),
            inst(op::TYPE_FLOAT, &[40, 32]),
            inst(op::TYPE_INT, &[41, 64, 0]),
            inst(op::TYPE_FUNCTION, &[42, 3, 41, 3, 3, 3, 3]),
            inst(op::TYPE_FUNCTION, &[43, 3, 41, 3, 3, 3, 3, 3]),
            inst(op::TYPE_FUNCTION, &[44, 40, 40, 40]),
            inst(op::TYPE_FUNCTION, &[45, 40, 40, 40, 40]),
            inst(op::CONSTANT, &[41, 46, 0, 0]),
        ];
        types.iter().chain(body).for_each(|i| words.extend(i));
        words
    }

    fn main_fn(body: Vec<Vec<u32>>) -> Vec<Vec<u32>> {
        let mut f = vec![inst(op::FUNCTION, &[1, 20, 0, 2]), inst(op::LABEL, &[30])];
        f.extend(body);
        f.push(inst(op::RETURN, &[]));
        f.push(inst(op::FUNCTION_END, &[]));
        f
    }

    fn report(words: &[u32]) -> CostReport {
        analyze(&ModuleIndex::build(words).expect("index"), true).expect("analyze")
    }

    fn cat(r: &CostReport, c: Cat) -> CatCost {
        r.cats[Cat::ALL.iter().position(|&x| x == c).expect("category")]
    }

    fn ftz_helper() -> Vec<Vec<u32>> {
        vec![
            inst(op::FUNCTION, &[3, 21, 0, 10]),
            inst(op::FUNCTION_PARAMETER, &[3, 22]),
            inst(op::LABEL, &[23]),
            inst(op::BITWISE_AND, &[3, 101, 22, 5]),
            inst(op::I_EQUAL, &[4, 102, 101, 7]),
            inst(op::BITWISE_AND, &[3, 103, 22, 6]),
            inst(op::SELECT, &[3, 104, 102, 103, 22]),
            inst(op::RETURN_VALUE, &[104]),
            inst(op::FUNCTION_END, &[]),
        ]
    }

    fn table_fn(fid: u32, ty: u32, branchy: bool, base: u32) -> Vec<Vec<u32>> {
        let arity = if ty == 43 { 6 } else { 5 };
        let mut f = vec![inst(op::FUNCTION, &[3, fid, 0, ty])];
        for i in 0..arity {
            f.push(inst(op::FUNCTION_PARAMETER, &[if i == 0 { 41 } else { 3 }, base + i]));
        }
        f.push(inst(op::LABEL, &[base + 10]));
        f.push(inst(op::CONVERT_U_TO_PTR, &[14, base + 11, base]));
        f.push(inst(op::LOAD, &[3, base + 12, base + 11]));
        if branchy {
            f.extend([
                inst(op::I_EQUAL, &[4, base + 15, base + 12, 7]),
                inst(op::SELECTION_MERGE, &[base + 13, 0]),
                inst(op::BRANCH_CONDITIONAL, &[base + 15, base + 14, base + 13]),
                inst(op::LABEL, &[base + 14]),
                inst(op::BRANCH, &[base + 13]),
                inst(op::LABEL, &[base + 13]),
                inst(op::PHI, &[3, base + 16, base + 12, base + 14, 5, base + 10]),
                inst(op::RETURN_VALUE, &[base + 16]),
            ]);
        } else {
            f.push(inst(op::RETURN_VALUE, &[base + 12]));
        }
        f.push(inst(op::FUNCTION_END, &[]));
        f
    }

    fn legacy_fn(fid: u32, ty: u32, flush_in: bool, mad: bool, fused: bool, base: u32) -> Vec<Vec<u32>> {
        let arity = if ty == 45 { 3 } else { 2 };
        let mut f = vec![inst(op::FUNCTION, &[40, fid, 0, ty])];
        for i in 0..arity {
            f.push(inst(op::FUNCTION_PARAMETER, &[40, base + i]));
        }
        f.push(inst(op::LABEL, &[base + 10]));
        let (a, b, c) = (base, base + 1, base + 2);
        let zero = if flush_in {
            f.extend([
                inst(op::EXT_INST, &[4, base + 11, 1, glsl_op::F_ABS, a]),
                inst(op::EXT_INST, &[4, base + 12, 1, glsl_op::F_ABS, b]),
                inst(op::F_ORD_LESS_THAN, &[4, base + 13, base + 11, base + 12]),
                inst(op::F_ORD_LESS_THAN, &[4, base + 14, base + 12, base + 11]),
            ]);
            base + 15
        } else {
            f.extend([
                inst(op::F_ORD_EQUAL, &[4, base + 13, a, a]),
                inst(op::F_ORD_EQUAL, &[4, base + 14, b, b]),
            ]);
            base + 15
        };
        f.push(inst(op::LOGICAL_OR, &[4, zero, base + 13, base + 14]));
        let prod = if mad {
            if fused {
                f.push(inst(op::EXT_INST, &[40, base + 16, 1, glsl_op::FMA, a, b, c]));
            } else {
                f.push(inst(op::F_MUL, &[40, base + 16, a, b]));
            }
            f.push(inst(op::F_ADD, &[40, base + 17, base + 16, c]));
            base + 17
        } else {
            f.push(inst(op::F_MUL, &[40, base + 16, a, b]));
            base + 16
        };
        f.extend([
            inst(op::SELECT, &[40, base + 18, zero, prod, prod]),
            inst(op::RETURN_VALUE, &[base + 18]),
            inst(op::FUNCTION_END, &[]),
        ]);
        f
    }

    #[test]
    fn branchy_and_branchless_table_helpers_are_tables_not_mathhelpers() {
        let fns = [
            table_fn(50, 42, true, 100),
            table_fn(51, 43, false, 200),
            main_fn(vec![
                inst(op::FUNCTION_CALL, &[3, 301, 50, 46, 5, 5, 5, 5]),
                inst(op::FUNCTION_CALL, &[3, 302, 51, 46, 5, 5, 5, 5, 5]),
            ]),
        ]
        .concat();
        let r = report(&module(&fns));
        assert_eq!(r.helpers.table, vec![50, 51]);
        assert!(r.helpers.lmul.is_empty());
        assert_eq!(cat(&r, Cat::MathHelper).ops, 0);
        assert_eq!(r.s1.table_calls, 2);
    }

    #[test]
    fn compact_nv_observation_legacy_mul_is_lmul_not_mathhelper() {
        for flush_in in [false, true] {
            let fns = [legacy_fn(52, 44, flush_in, false, false, 100), main_fn(vec![inst(op::FUNCTION_CALL, &[40, 301, 52, 5, 5])])].concat();
            let r = report(&module(&fns));
            assert_eq!(r.helpers.lmul, vec![52], "flush_in={flush_in}");
            assert_eq!(cat(&r, Cat::MathHelper).ops, 0, "flush_in={flush_in}");
            assert!(cat(&r, Cat::Lmul).ops > 0, "flush_in={flush_in}");
        }
    }

    #[test]
    fn legacy_mad_is_classified_and_plain_f32_helpers_stay_mathhelper() {
        for (ty, fused) in [(45, false), (45, true)] {
            let fns = [legacy_fn(53, ty, false, true, fused, 100), main_fn(vec![inst(op::FUNCTION_CALL, &[40, 301, 53, 5, 5, 5])])].concat();
            let r = report(&module(&fns));
            assert_eq!(r.helpers.lmul, vec![53], "fused={fused}");
            assert!(cat(&r, Cat::Lmul).ops > 0, "fused={fused}");
        }
        let plain = vec![
            inst(op::FUNCTION, &[40, 54, 0, 44]),
            inst(op::FUNCTION_PARAMETER, &[40, 100]),
            inst(op::FUNCTION_PARAMETER, &[40, 101]),
            inst(op::LABEL, &[110]),
            inst(op::F_DIV, &[40, 111, 100, 101]),
            inst(op::F_MUL, &[40, 112, 111, 100]),
            inst(op::RETURN_VALUE, &[112]),
            inst(op::FUNCTION_END, &[]),
        ];
        let fns = [plain, main_fn(vec![inst(op::FUNCTION_CALL, &[40, 301, 54, 5, 5])])].concat();
        let r = report(&module(&fns));
        assert!(r.helpers.lmul.is_empty());
        assert_eq!(r.helpers.table, Vec::<u32>::new());
        assert!(cat(&r, Cat::MathHelper).ops > 0);
    }

    #[test]
    fn weights_follow_the_calibrated_classes() {
        assert_eq!(weight(op::BITCAST), 0.0);
        assert_eq!(weight(op::ACCESS_CHAIN), 0.0);
        assert_eq!(weight(op::LOGICAL_AND), 0.5);
        assert_eq!(weight(op::BITWISE_AND), 0.5);
        assert_eq!(weight(op::BRANCH_CONDITIONAL), BRANCH_WEIGHT);
        assert_eq!(weight(op::F_ADD), 1.0);
        assert!((est_compile_seconds(ANCHOR_SASS, ANCHOR_BLOCKS as u64) - ANCHOR_SECONDS).abs() < 1e-9);
    }

    #[test]
    fn an_inlined_flush_helper_is_attributed_to_ftz_with_its_body_weight() {
        let mut fns = ftz_helper();
        fns.extend(main_fn(vec![
            inst(op::I_ADD, &[3, 201, 8, 9]),
            inst(op::FUNCTION_CALL, &[3, 202, 21, 201]),
            inst(op::I_ADD, &[3, 203, 202, 8]),
        ]));
        let r = report(&module(&fns));
        assert_eq!(r.helpers, Helpers { ftz: vec![21], lmul: vec![], table: vec![] });
        let ftz = cat(&r, Cat::Ftz);
        assert_eq!((ftz.ops, ftz.weighted, ftz.blocks), (4, 3.0, 0));
        assert_eq!((cat(&r, Cat::ComputeInt).ops, cat(&r, Cat::DeadOrSide).ops), (1, 1));
        assert_eq!((r.weighted_ops(), r.blocks(), r.total_ops()), (5.0, 1, 7));
        assert!((r.proxy_sass() - 5.0 * SASS_PER_WEIGHTED_OP).abs() < 1e-9);
        assert_eq!(r.top_ops[Cat::Ftz as usize][0], (op::BITWISE_AND, 2));
    }

    #[test]
    fn a_per_dword_bounds_diamond_is_a_ssbo_guard_with_weighted_branch() {
        let r = report(&module(&main_fn(vec![
            inst(op::U_LESS_THAN, &[4, 201, 8, 9]),
            inst(op::SELECTION_MERGE, &[33, 0]),
            inst(op::BRANCH_CONDITIONAL, &[201, 31, 33]),
            inst(op::LABEL, &[31]),
            inst(op::ACCESS_CHAIN, &[14, 202, 15, 7, 8]),
            inst(op::LOAD, &[3, 203, 202]),
            inst(op::BRANCH, &[33]),
            inst(op::LABEL, &[33]),
            inst(op::PHI, &[3, 204, 203, 31, 7, 30]),
        ])));
        let guard = cat(&r, Cat::GSsbo);
        assert_eq!((guard.ops, guard.weighted, guard.blocks), (6, BRANCH_WEIGHT + 1.0, 2));
        assert_eq!(cat(&r, Cat::GSsboArm).ops, 1);
        assert_eq!((cat(&r, Cat::MemPayload).ops, cat(&r, Cat::MemPayload).weighted), (1, 1.0));
        assert_eq!(cat(&r, Cat::GSsboAddr).ops, 1);
        assert_eq!(r.blocks(), 3);
        assert_eq!((r.s1.ssbo_reads, r.s1.ssbo_keys), (1, 1));
        assert_eq!(r.group_sass(Group::MemoryDescriptor) / SASS_PER_WEIGHTED_OP, BRANCH_WEIGHT + 3.0);
    }

    #[test]
    fn s1_numbering_terminates_on_a_loop_carried_load_whose_address_depends_on_its_own_phi() {
        let body = vec![
            inst(op::BRANCH, &[31]),
            inst(op::LABEL, &[31]),
            inst(op::PHI, &[3, 204, 206, 31, 7, 30]),
            inst(op::ACCESS_CHAIN, &[14, 205, 15, 7, 204]),
            inst(op::LOAD, &[3, 206, 205]),
            inst(op::U_LESS_THAN, &[4, 210, 206, 9]),
            inst(op::BRANCH_CONDITIONAL, &[210, 31, 32]),
            inst(op::LABEL, &[32]),
        ];
        let words = module(&main_fn(body));
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(report(&words).s1);
        });
        let s1 = rx.recv_timeout(std::time::Duration::from_secs(20)).expect("S-1 numbering must terminate on a cyclic address");
        assert_eq!((s1.ssbo_reads, s1.ssbo_keys), (1, 1));
    }

    #[test]
    fn s1_read_only_status_is_per_constant_descriptor_not_per_shared_binding() {
        let body = vec![
            inst(op::ACCESS_CHAIN, &[14, 201, 19, 7, 7, 7]),
            inst(op::LOAD, &[3, 202, 201]),
            inst(op::ACCESS_CHAIN, &[14, 203, 19, 8, 7, 7]),
            inst(op::STORE, &[203, 8]),
            inst(op::ACCESS_CHAIN, &[14, 205, 19, 7, 7, 8]),
            inst(op::LOAD, &[3, 206, 205]),
            inst(op::ACCESS_CHAIN, &[14, 207, 19, 8, 7, 7]),
            inst(op::LOAD, &[3, 208, 207]),
            inst(op::ACCESS_CHAIN, &[14, 209, 15, 7, 7]),
            inst(op::LOAD, &[3, 210, 209]),
        ];
        let s1 = report(&module(&main_fn(body))).s1;
        assert_eq!((s1.ssbo_reads, s1.ssbo_ro_reads, s1.ssbo_vars_written), (4, 3, 1));
    }

    fn census_body(with_store: bool) -> Vec<Vec<u32>> {
        let read = |chain: u32, index: u32| vec![inst(op::ACCESS_CHAIN, &[14, chain, 15, 7, index]), inst(op::LOAD, &[3, chain + 1, chain])];
        let mut body = vec![
            inst(op::ACCESS_CHAIN, &[14, 201, 15, 7, 7]),
            inst(op::LOAD, &[3, 202, 201]),
            inst(op::I_ADD, &[3, 203, 202, 8]),
            inst(op::I_ADD, &[3, 204, 8, 202]),
            inst(op::I_ADD, &[3, 205, 203, 8]),
            inst(op::I_ADD, &[3, 206, 202, 9]),
        ];
        for (chain, index) in [(211, 203), (213, 204), (215, 205), (217, 206)] {
            body.extend(read(chain, index));
        }
        if with_store {
            body.push(inst(op::ACCESS_CHAIN, &[14, 219, 15, 7, 9]));
            body.push(inst(op::STORE, &[219, 8]));
        }
        body
    }

    #[test]
    fn s1_census_merges_commutative_and_constant_chained_dword_indices() {
        let s1 = report(&module(&main_fn(census_body(false)))).s1;
        assert_eq!((s1.ssbo_reads, s1.ssbo_keys), (5, 3));
        assert_eq!((s1.ssbo_ro_reads, s1.ssbo_ro_keys, s1.ssbo_vars_written), (5, 3, 0));
    }

    #[test]
    fn s1_census_keys_a_bounds_guarded_read_by_its_pointer() {
        let diamond = |cond: u32, arm: u32, merge: u32, chain: u32, from: u32, next: u32| {
            vec![
                inst(op::U_LESS_THAN, &[4, cond, 8, 9]),
                inst(op::SELECTION_MERGE, &[merge, 0]),
                inst(op::BRANCH_CONDITIONAL, &[cond, arm, merge]),
                inst(op::LABEL, &[arm]),
                inst(op::ACCESS_CHAIN, &[14, chain, 15, 7, 8]),
                inst(op::LOAD, &[3, chain + 1, chain]),
                inst(op::BRANCH, &[merge]),
                inst(op::LABEL, &[merge]),
                inst(op::PHI, &[3, next, chain + 1, arm, 7, from]),
            ]
        };
        let mut body = diamond(201, 31, 33, 202, 30, 204);
        body.extend(diamond(205, 34, 36, 206, 33, 208));
        for (chain, phi) in [(209, 204), (211, 208)] {
            body.push(inst(op::ACCESS_CHAIN, &[14, chain, 15, 7, phi]));
            body.push(inst(op::LOAD, &[3, chain + 1, chain]));
        }
        let s1 = report(&module(&main_fn(body))).s1;
        assert_eq!((s1.ssbo_reads, s1.ssbo_keys), (4, 2));
    }

    #[test]
    fn s1_census_excludes_reads_of_a_written_variable_from_the_read_only_class() {
        let s1 = report(&module(&main_fn(census_body(true)))).s1;
        assert_eq!((s1.ssbo_reads, s1.ssbo_keys), (5, 3));
        assert_eq!((s1.ssbo_ro_reads, s1.ssbo_ro_keys, s1.ssbo_vars_written), (0, 0, 1));
    }

    #[test]
    fn json_and_text_agree_with_the_totals() {
        let r = report(&module(&main_fn(census_body(false))));
        let j = r.to_json();
        assert_eq!(j["blocks"], r.blocks());
        assert_eq!(j["inlined_ops"], r.total_ops());
        assert!(r.render("v2").contains("S-1 census"));
        assert_eq!(op_name(op::F_ORD_EQUAL), "OpFOrdEqual");
        assert_eq!(op_name(60_000), "op#60000");
    }

    #[test]
    fn a_module_without_an_entry_point_is_an_error_not_a_panic() {
        let words = vec![0x0723_0203, 0x0001_0600, 0, 10, 0];
        let index = ModuleIndex::build(&words).expect("empty module indexes");
        assert!(analyze(&index, false).is_err());
    }
    #[test]
    fn census_splits_compute_graphics_and_flags_the_native_floor_class() {
        let audit = CostAudit::default();
        let key = |title_be, wave| ModuleKey { id: crate::parity::ShaderId { title_be, digest_le: 0 }, wave };
        let row = |sass: f64, blocks| CostSummary {
            ops: 10,
            proxy_sass: sass,
            blocks,
            float_sass: sass / 2.0,
            memory_sass: sass / 4.0,
            core_sass: sass / 4.0,
            s1: S1Census { ssbo_reads: 4, ssbo_keys: 2, ..S1Census::default() },
        };
        audit.observe(key(1, 32), HwStage::Cs, 30_000, row(98_000.0, 900));
        audit.observe(key(2, 32), HwStage::Cs, 1_000, row(2_000.0, 40));
        audit.observe(key(3, 64), HwStage::Ps, 500, row(800.0, 12));
        let text = audit.render(2);
        assert!(text.contains("3 modules (0 analysis failures)"), "{text}");
        assert!(text.contains("native-floor class (> 25000 native insns, all decoded incl. waits/nops - not the spec 19.8k basis): 1 modules (1 compute), proxy SASS 98000"), "{text}");
        assert!(text.contains("w32   compute"), "{text}");
        assert!(text.contains("w64   graphics"), "{text}");
        assert!(text.contains("3.27x") && text.contains("native-floor"), "{text}");
        assert!(text.contains("ssbo reads 12 -> 6 keys"), "{text}");
        let json = audit.to_json();
        assert_eq!(json["modules"].as_array().map(Vec::len), Some(3));
        assert_eq!(json["modules"][0]["native_floor"], true);
    }

    fn census_types() -> Vec<Vec<u32>> {
        vec![
            inst(op::TYPE_FLOAT, &[60, 64]),
            inst(op::TYPE_VECTOR, &[62, 3, 4]),
            inst(op::TYPE_VECTOR, &[63, 40, 3]),
            inst(op::TYPE_FUNCTION, &[64, 3, 60]),
            inst(op::TYPE_FUNCTION, &[65, 40, 3]),
            inst(op::TYPE_FUNCTION, &[66, 3, 40]),
            inst(op::TYPE_FUNCTION, &[67, 40, 40]),
            inst(op::TYPE_FUNCTION, &[68, 3, 40, 40]),
            inst(op::TYPE_FUNCTION, &[69, 3, 40, 3, 3]),
            inst(op::TYPE_FUNCTION, &[70, 3, 3, 3, 3, 3, 3]),
            inst(op::TYPE_FUNCTION, &[71, 62, 41, 3, 41, 40, 63, 63, 63]),
            inst(op::TYPE_FUNCTION, &[72, 3, 3, 3]),
            inst(op::TYPE_FUNCTION, &[73, 3, 3, 3, 3]),
        ]
    }

    fn stub_fn(fid: u32, ret: u32, fty: u32, params: &[u32], base: u32, call: Option<(u32, u32)>) -> Vec<Vec<u32>> {
        let mut f = vec![inst(op::FUNCTION, &[ret, fid, 0, fty])];
        for (i, &p) in params.iter().enumerate() {
            f.push(inst(op::FUNCTION_PARAMETER, &[p, base + i as u32]));
        }
        f.push(inst(op::LABEL, &[base + 7]));
        if let Some((callee, cty)) = call {
            f.push(inst(op::FUNCTION_CALL, &[cty, base + 9, callee, 5]));
        }
        if ret == 1 {
            f.push(inst(op::RETURN, &[]));
        } else {
            f.push(inst(op::UNDEF, &[ret, base + 8]));
            f.push(inst(op::RETURN_VALUE, &[base + 8]));
        }
        f.push(inst(op::FUNCTION_END, &[]));
        f
    }

    fn bucket_array(pairs: &[(HelperBucket, u64)]) -> [u64; HelperBucket::COUNT] {
        let mut a = [0; HelperBucket::COUNT];
        pairs.iter().for_each(|&(b, n)| a[b.index()] += n);
        a
    }

    #[test]
    fn helper_bucket_table_is_in_declaration_order() {
        for (i, b) in HelperBucket::ALL.iter().enumerate() {
            assert_eq!(b.index(), i);
        }
        assert_eq!(HelperBucket::F64ToF32.name(), "f64_to_f32");
        assert_eq!(HelperBucket::Other.index(), HelperBucket::COUNT - 1);
    }

    #[test]
    fn helper_census_classifies_every_bucket_and_counts_only_entry_calls() {
        use HelperBucket as B;
        let stubs: [(u32, u32, u32, &[u32], Option<(u32, u32)>); 12] = [
            (80, 3, 64, &[60], None),
            (81, 40, 65, &[3], None),
            (82, 3, 66, &[40], None),
            (83, 40, 67, &[40], None),
            (84, 3, 68, &[40, 40], None),
            (85, 3, 69, &[40, 3, 3], None),
            (86, 3, 70, &[3, 3, 3, 3, 3], None),
            (87, 62, 71, &[41, 3, 41, 40, 63, 63, 63], None),
            (88, 3, 10, &[3], None),
            (89, 3, 72, &[3, 3], None),
            (90, 3, 73, &[3, 3, 3], Some((81, 40))),
            (91, 1, 2, &[], None),
        ];
        let mut fns = census_types();
        fns.extend(ftz_helper());
        fns.extend(legacy_fn(52, 44, false, false, false, 120));
        fns.extend(table_fn(50, 42, false, 260));
        let mut calls = vec![inst(op::FUNCTION_CALL, &[3, 300, 21, 5]), inst(op::FUNCTION_CALL, &[3, 301, 21, 5])];
        calls.push(inst(op::FUNCTION_CALL, &[40, 302, 52, 5, 5]));
        calls.push(inst(op::FUNCTION_CALL, &[3, 303, 50, 46, 5, 5, 5, 5]));
        for (k, &(fid, ret, fty, params, call)) in stubs.iter().enumerate() {
            fns.extend(stub_fn(fid, ret, fty, params, 140 + 10 * k as u32, call));
            calls.push(inst(op::FUNCTION_CALL, &[ret, 310 + k as u32, fid, 5]));
        }
        fns.extend(main_fn(calls));
        let words = module(&fns);
        let index = ModuleIndex::build(&words).expect("index");
        let m = scan_helper_census_index(&index).expect("census");
        assert_eq!(scan_helper_census(&words).expect("census"), m);
        let analyzed = analyze(&index, false).expect("analyze").helpers;
        assert_eq!(analyzed, Helpers { ftz: vec![21], lmul: vec![52], table: vec![50] });
        let all_one: Vec<(B, u64)> = B::ALL.iter().map(|&b| (b, 1)).collect();
        let mut defs = bucket_array(&all_one);
        defs[B::PackF32.index()] = 2;
        assert_eq!(m.bucket_defs, defs);
        let mut entry = bucket_array(&all_one);
        entry[B::Ftz.index()] = 2;
        entry[B::PackF32.index()] = 2;
        assert_eq!(m.bucket_entry_calls, entry);
        assert_eq!((m.entry_helper_calls, m.total_op_function_calls), (16, 17));
        assert_eq!((m.op_select, m.op_phi, m.op_control_barrier), (2, 0, 0));
        assert!(m.has_float64 && !m.has_float16);
        assert_eq!(m.spirv_words, words.len() as u64);
        assert_eq!(m.spirv_insns, index.instructions.len() as u64);
    }

    #[test]
    fn helper_census_counts_barriers_selects_phis_and_float_widths() {
        let body = || {
            main_fn(vec![
                inst(op::CONTROL_BARRIER, &[9, 9, 7]),
                inst(op::SELECT, &[3, 201, 7, 8, 9]),
                inst(op::SELECT, &[3, 202, 7, 9, 8]),
                inst(op::BRANCH, &[31]),
                inst(op::LABEL, &[31]),
                inst(op::PHI, &[3, 203, 201, 30]),
                inst(op::CONTROL_BARRIER, &[9, 9, 7]),
            ])
        };
        let m = scan_helper_census(&module(&body())).expect("census");
        assert_eq!((m.op_control_barrier, m.op_select, m.op_phi, m.total_op_function_calls), (2, 2, 1, 0));
        assert_eq!((m.has_float16, m.has_float64), (false, false));
        assert_eq!((m.entry_helper_calls, m.bucket_defs, m.bucket_entry_calls), (0, [0; HelperBucket::COUNT], [0; HelperBucket::COUNT]));
        let widths = |caps: &[u32], extra: Vec<Vec<u32>>| {
            let m = scan_helper_census(&module_caps(caps, &[extra, body()].concat())).expect("census");
            (m.has_float16, m.has_float64)
        };
        assert_eq!(widths(&[cap::FLOAT16], vec![]), (true, false));
        assert_eq!(widths(&[cap::FLOAT64], vec![]), (false, true));
        assert_eq!(widths(&[], vec![inst(op::TYPE_FLOAT, &[61, 16])]), (true, false));
        assert_eq!(widths(&[], vec![inst(op::TYPE_FLOAT, &[60, 64])]), (false, true));
        assert!(scan_helper_census(&[0x0723_0203, 0x0001_0600, 0, 10, 0]).is_err());
    }

    #[test]
    fn wave_helper_census_aggregates_and_renders_deterministically() {
        use HelperBucket as B;
        let m1 = ModuleHelperCensus {
            spirv_words: 100,
            spirv_insns: 20,
            op_select: 3,
            total_op_function_calls: 4,
            entry_helper_calls: 3,
            has_float64: true,
            bucket_entry_calls: bucket_array(&[(B::Ftz, 2), (B::H2f, 1)]),
            bucket_defs: bucket_array(&[(B::Ftz, 1), (B::H2f, 1), (B::Other, 1)]),
            ..ModuleHelperCensus::default()
        };
        let m2 = ModuleHelperCensus {
            spirv_words: 50,
            spirv_insns: 10,
            op_phi: 2,
            op_control_barrier: 1,
            total_op_function_calls: 1,
            entry_helper_calls: 1,
            has_float16: true,
            bucket_entry_calls: bucket_array(&[(B::Ftz, 1)]),
            bucket_defs: bucket_array(&[(B::Ftz, 1)]),
            ..ModuleHelperCensus::default()
        };
        let mut w32 = WaveHelperCensus::new(32);
        w32.observe_module("Uniform", "Ftz", &m1);
        w32.observe_module("Split", "Ftz", &m2);
        w32.refused = 1;
        let mut w64 = WaveHelperCensus::new(64);
        w64.observe_module("Uniform", "Preserve", &m1);
        w64.elapsed_ms = 7;
        assert_eq!((w32.translated, w32.spirv_words, w32.float16_modules, w32.float64_modules), (2, 150, 1, 1));
        assert_eq!(w32.bucket_modules, bucket_array(&[(B::Ftz, 2), (B::H2f, 1)]));
        let report = HelperCensusReport { waves: vec![w32, w64] };
        let total = report.total();
        assert_eq!((total.wave, total.translated, total.refused, total.elapsed_ms), (0, 3, 1, 7));
        assert_eq!((total.spirv_words, total.spirv_insns, total.op_select, total.op_phi, total.op_control_barrier), (250, 50, 6, 2, 1));
        assert_eq!((total.entry_helper_calls, total.total_op_function_calls, total.float16_modules, total.float64_modules), (7, 9, 1, 2));
        assert_eq!(total.wave_models, BTreeMap::from([("Split".to_string(), 1), ("Uniform".to_string(), 2)]));
        assert_eq!(total.fp32_modes, BTreeMap::from([("Ftz".to_string(), 2), ("Preserve".to_string(), 1)]));
        assert_eq!(total.bucket_entry_calls, bucket_array(&[(B::Ftz, 5), (B::H2f, 2)]));
        assert_eq!(total.bucket_modules, bucket_array(&[(B::Ftz, 3), (B::H2f, 2)]));
        assert_eq!(total.bucket_defs, bucket_array(&[(B::Ftz, 3), (B::H2f, 2), (B::Other, 2)]));
        let text = report.render("helper census");
        assert_eq!(text, report.render("helper census"));
        assert!(text.starts_with("helper census\n"), "{text}");
        assert!(text.contains("w32: translated 2, refused 1, faulted 0, panics 0, elapsed 0 ms"), "{text}");
        assert!(text.contains("w64: translated 1, refused 0"), "{text}");
        assert!(text.contains("total: translated 3, refused 1, faulted 0, panics 0, elapsed 7 ms"), "{text}");
        assert!(text.contains("WaveModel: Split=1, Uniform=1"), "{text}");
        assert!(text.contains("WaveModel: Uniform=2, Split=1"), "{text}");
        assert!(text.contains("EntryFp32Mode: Ftz=2, Preserve=1"), "{text}");
        assert!(text.contains("spirv words 250, insns 50, OpControlBarrier 1, OpSelect 6, OpPhi 2"), "{text}");
        assert!(text.contains("Float16 modules 1, Float64 modules 2, entry_helper_calls 7 of 9 total_op_function_calls"), "{text}");
        let total_part = &text[text.find("total:").expect("total section")..];
        let row = |name: &str, c: u64, m: u64, d: u64| format!("{name:<12} {c:>12} {m:>9} {d:>9}");
        let (ftz, h2f, other) = (row("ftz", 5, 3, 3), row("h2f", 2, 2, 2), row("other", 0, 0, 2));
        let at = |s: &str| total_part.find(s).unwrap_or_else(|| panic!("missing {s:?} in {total_part}"));
        assert!(at(&ftz) < at(&h2f) && at(&h2f) < at(&other), "{total_part}");
        let single = HelperCensusReport { waves: vec![WaveHelperCensus::new(32)] }.render("h");
        assert!(single.contains("helper buckets: (none)") && single.contains("WaveModel: (none)"), "{single}");
        assert!(!single.contains("total:"), "{single}");
    }

    #[test]
    fn float_domain_inline_ftz_and_atomic_and_or_are_attributed_cleanly() {
        let consts = vec![
            inst(op::CONSTANT, &[40, 47, 0]),
            inst(op::CONSTANT, &[40, 48, F32_MIN_POSITIVE_BITS]),
        ];
        // 2-op, 3-op (FAbs + pos_zero feeding LmulZero), 3-op (FMul), and 4-op float FTZ + unused AtomicAnd/AtomicOr.
        let body = vec![
            inst(op::F_ADD, &[40, 200, 47, 48]),
            inst(op::F_UNORD_GREATER_THAN_EQUAL, &[4, 201, 200, 48]),
            inst(op::SELECT, &[40, 202, 201, 200, 47]),
            inst(op::EXT_INST, &[40, 203, 1, glsl_op::F_ABS, 200]),
            inst(op::F_UNORD_GREATER_THAN_EQUAL, &[4, 204, 203, 48]),
            inst(op::SELECT, &[40, 205, 204, 200, 47]),
            inst(op::F_ORD_EQUAL, &[4, 206, 205, 47]),
            inst(op::LOGICAL_OR, &[4, 207, 206, 206]),
            inst(op::F_MUL, &[40, 208, 205, 202]),
            inst(op::SELECT, &[40, 209, 207, 47, 208]),
            inst(op::F_UNORD_GREATER_THAN_EQUAL, &[4, 210, 209, 48]),
            inst(op::F_MUL, &[40, 211, 209, 47]),
            inst(op::SELECT, &[40, 212, 210, 209, 211]),
            inst(op::EXT_INST, &[40, 213, 1, glsl_op::F_ABS, 212]),
            inst(op::F_UNORD_GREATER_THAN_EQUAL, &[4, 214, 213, 48]),
            inst(op::F_MUL, &[40, 215, 212, 47]),
            inst(op::SELECT, &[40, 216, 214, 212, 215]),
            inst(op::ACCESS_CHAIN, &[14, 220, 15, 7, 7]),
            inst(op::ATOMIC_AND, &[3, 221, 220, 8, 7, 9]),
            inst(op::ATOMIC_OR, &[3, 222, 220, 8, 7, 9]),
        ];
        let r = report(&module(&[consts, main_fn(body)].concat()));
        assert_eq!(cat(&r, Cat::Ftz).ops, 2 + 3 + 3 + 4);
        assert_eq!(cat(&r, Cat::LmulZero).ops, 4);
        assert_eq!(cat(&r, Cat::DeadOrSide).ops, 0);
        assert_eq!(cat(&r, Cat::MemOther).ops, 3);
        assert_eq!(op_name(op::F_UNORD_GREATER_THAN_EQUAL), "OpFUnordGreaterThanEqual");
        assert_eq!(op_name(op::ATOMIC_AND), "OpAtomicAnd");
        assert_eq!(op_name(op::ATOMIC_OR), "OpAtomicOr");
    }

    #[test]
    fn fused_legacy_mul_and_fma_attribute_zero_tests_to_lmul_zero_and_keep_math_in_compute_fp() {
        let consts = vec![
            inst(op::CONSTANT, &[40, 47, 0]),
            inst(op::CONSTANT, &[40, 48, F32_MIN_POSITIVE_BITS]),
            inst(op::CONSTANT, &[40, 49, SIGN_MASK]),
        ];
        let body = vec![
            inst(op::F_ADD, &[40, 200, 47, 48]),
            inst(op::F_ADD, &[40, 201, 48, 49]),
            inst(op::EXT_INST, &[40, 202, 1, glsl_op::F_ABS, 200]),
            inst(op::F_UNORD_GREATER_THAN_EQUAL, &[4, 203, 202, 48]),
            inst(op::F_UNORD_NOT_EQUAL, &[4, 204, 201, 47]),
            inst(op::LOGICAL_AND, &[4, 205, 203, 204]),
            inst(op::F_MUL, &[40, 206, 200, 201]),
            inst(op::SELECT, &[40, 207, 205, 206, 49]),
            inst(op::EXT_INST, &[40, 210, 1, glsl_op::F_ABS, 207]),
            inst(op::F_UNORD_GREATER_THAN_EQUAL, &[4, 211, 210, 48]),
            inst(op::F_MUL, &[40, 212, 210, 201]),
            inst(op::F_MUL, &[40, 213, 207, 47]),
            inst(op::SELECT, &[40, 214, 211, 212, 213]),
            inst(op::EXT_INST, &[40, 220, 1, glsl_op::F_ABS, 214]),
            inst(op::EXT_INST, &[40, 221, 1, glsl_op::F_ABS, 201]),
            inst(op::F_UNORD_GREATER_THAN_EQUAL, &[4, 222, 220, 48]),
            inst(op::F_UNORD_GREATER_THAN_EQUAL, &[4, 223, 221, 48]),
            inst(op::LOGICAL_AND, &[4, 224, 222, 223]),
            inst(op::EXT_INST, &[40, 225, 1, glsl_op::FMA, 214, 201, 200]),
            inst(op::F_ADD, &[40, 226, 47, 200]),
            inst(op::SELECT, &[40, 227, 224, 225, 226]),
        ];
        let r = report(&module(&[consts, main_fn(body)].concat()));
        assert_eq!(cat(&r, Cat::LmulZero).ops, 5 + 3 + 7);
        assert_eq!(cat(&r, Cat::ComputeFp).ops, 2 + 1 + 2 + 1);
        assert_eq!(cat(&r, Cat::BoolOther).ops, 0);
        assert_eq!(cat(&r, Cat::SelectOther).ops, 0);
        assert_eq!(cat(&r, Cat::DeadOrSide).ops, 0);
        assert_eq!(op_name(op::F_UNORD_NOT_EQUAL), "OpFUnordNotEqual");
    }
}
