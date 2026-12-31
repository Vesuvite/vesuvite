//! The oracle kernels: hand-encoded GFX10 wave64 compute programs, one per regression class.

use super::asm::{op::*, *};

pub const IN_WORDS: usize = 1024;
pub const STRIDE: usize = 128;
pub const SENTINEL: u32 = 0xDEAD_BEEF;
pub const OUT_BASE: u32 = (IN_WORDS * 4) as u32;
pub const VAL_MUL: u32 = 0x00fd_7a3b;
pub const VAL_ADD: u32 = 0x9e37_79b9;

const V_TID4: u32 = 14;
const V_STORE: u32 = 15;
const V_TMP: u32 = 7;
const V_LANE: u32 = 1;
const V_VAL: u32 = 8;
const V_SRC: u32 = 9;

pub const fn val(tid: u32) -> u32 {
    tid.wrapping_mul(VAL_MUL).wrapping_add(VAL_ADD)
}

pub const fn input_word(i: usize) -> u32 {
    (i as u32).wrapping_mul(0x9e37_79b1) ^ 0x0f0f_1234
}

#[derive(Clone, Debug)]
pub struct Variant {
    pub name: String,
    pub user: [u32; 4],
    pub patches: Vec<(usize, u32)>,
}

impl Variant {
    pub fn plain() -> Self {
        Variant { name: "default".into(), user: [0; 4], patches: Vec::new() }
    }
}

pub struct Kernel {
    pub name: &'static str,
    pub code: Vec<u32>,
    pub threads: u32,
    pub lds_bytes: u32,
    pub slots: Vec<String>,
    pub variants: Vec<Variant>,
    pub must_decode: Vec<&'static str>,
}

impl Kernel {
    pub fn memory(&self, v: &Variant) -> Vec<u8> {
        let mut words: Vec<u32> = (0..IN_WORDS).map(input_word).collect();
        words.resize(IN_WORDS + self.slots.len().max(1) * STRIDE, SENTINEL);
        for &(i, x) in &v.patches {
            words[i] = x;
        }
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    pub fn describe_word(&self, word: usize) -> String {
        if word < IN_WORDS {
            return format!("input word {word}");
        }
        let o = word - IN_WORDS;
        let slot = self.slots.get(o / STRIDE).map_or("?", String::as_str);
        format!("slot {} `{slot}` tid {}", o / STRIDE, o % STRIDE)
    }
}

pub struct K {
    pub a: Asm,
    pub slots: Vec<String>,
}

impl K {
    pub fn new() -> Self {
        let mut a = Asm::new();
        a.push(vop2(V_AND_B32, V_LANE, int(63), 0));
        a.push(vop2(V_LSHLREV_B32, V_TID4, int(2), 0));
        a.push(vop2(V_LSHRREV_B32, 24, int(6), 0));
        a.v_mov_lit(V_SRC, VAL_MUL);
        a.push2(vop3(V3_MAD_U32_U24, V_VAL, v(0), v(V_SRC), int(0)));
        a.lit(vop2(V_ADD_NC_U32, V_VAL, LITERAL, V_VAL), VAL_ADD);
        a.push(vop1(V_MOV_B32, V_SRC, v(V_VAL)));
        K { a, slots: Vec::new() }
    }

    pub fn store(&mut self, vreg: u32, name: impl Into<String>) {
        let at = OUT_BASE + (self.slots.len() * STRIDE * 4) as u32;
        self.a.lit(vop2(V_ADD_NC_U32, V_STORE, LITERAL, V_TID4), at);
        self.a.push2(global(GLOBAL_STORE_DWORD, vreg, V_STORE, UAV, 0));
        self.slots.push(name.into());
    }

    pub fn store_s(&mut self, sreg: u32, name: impl Into<String>) {
        self.a.push(vop1(V_MOV_B32, V_TMP, sreg));
        self.store(V_TMP, name);
    }

    pub fn full_exec(&mut self) {
        self.a.push(sop1(S_MOV_B64, EXEC_LO, neg(1)));
    }

    pub fn kernel(self, name: &'static str, threads: u32, lds_bytes: u32, variants: Vec<Variant>, must_decode: Vec<&'static str>) -> Kernel {
        let slots = self.slots;
        Kernel { name, code: self.a.finish(), threads, lds_bytes, slots, variants, must_decode }
    }
}

pub const UAV: u32 = 4;
pub const CBV: u32 = 6;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Scan {
    Add,
    MaxU,
}

fn scan_section(k: &mut K, src: u32, scan: Scan) -> (u32, Option<u32>, u32) {
    let (incl, orig, excl, total) = (40, 41, 42, 25);
    let alu = match scan {
        Scan::Add => V_ADD_NC_U32,
        Scan::MaxU => V_MAX_U32,
    };
    let a = &mut k.a;
    a.push(sop1(S_OR_SAVEEXEC_B64, 20, neg(1)));
    a.push2(vop3(V3_CNDMASK_B32, incl, int(0), v(src), 20));
    a.push(vop1(V_MOV_B32, orig, v(incl)));
    for n in [1, 2, 4, 8] {
        a.push(vop2(alu, incl, 0xfa, incl));
        a.push(dpp_word(incl, 0x110 + n, true, 0xf, 0xf));
    }
    a.push2(vop3(V3_READLANE_B32, 22, v(incl), int(15), 0));
    a.exec_split(0x0000_0000_ffff_0000);
    a.push(vop2(alu, incl, 22, incl));
    a.push2(vop3(V3_READLANE_B32, 23, v(incl), int(47), 0));
    a.exec_split(0xffff_0000_0000_0000);
    a.push(vop2(alu, incl, 23, incl));
    a.push2(vop3(V3_READLANE_B32, 24, v(incl), int(31), 0));
    a.exec_split(0xffff_ffff_0000_0000);
    a.push(vop2(alu, incl, 24, incl));
    a.push(sop1(S_MOV_B64, EXEC_LO, neg(1)));
    let excl = (scan == Scan::Add).then(|| {
        a.push(vop2(V_SUB_NC_U32, excl, v(incl), orig));
        excl
    });
    a.push2(vop3(V3_READLANE_B32, total, v(incl), int(63), 0));
    a.push(sop1(S_MOV_B64, EXEC_LO, 20));
    (incl, excl, total)
}

fn reduce_section(k: &mut K, src: u32, scan: Scan) -> u32 {
    let (acc, other, total) = (46, 47, 25);
    let (alu, salu) = match scan {
        Scan::Add => (V_ADD_NC_U32, S_ADD_U32),
        Scan::MaxU => (V_MAX_U32, S_MAX_U32),
    };
    let a = &mut k.a;
    a.push(sop1(S_OR_SAVEEXEC_B64, 20, neg(1)));
    a.push2(vop3(V3_CNDMASK_B32, acc, int(0), v(src), 20));
    for n in [1, 2, 4, 8] {
        a.push(vop2(alu, acc, 0xfa, acc));
        a.push(dpp_word(acc, 0x160 + n, false, 0xf, 0xf));
    }
    a.s_mov_lit(30, 0x7654_3210);
    a.s_mov_lit(31, 0xfedc_ba98);
    a.push2(vop3(V3_PERMLANEX16, other, v(acc), 30, 31));
    a.push(vop2(alu, acc, v(acc), other));
    a.push2(vop3(V3_READLANE_B32, 22, v(acc), int(0), 0));
    a.push2(vop3(V3_READLANE_B32, 23, v(acc), int(32), 0));
    a.push(sop2(salu, total, 22, 23));
    a.push(sop1(S_MOV_B64, EXEC_LO, 20));
    total
}

pub const SCAN_EXECS: [(&str, u64); 6] = [
    ("full", u64::MAX),
    ("odd", 0xaaaa_aaaa_aaaa_aaaa),
    ("even", 0x5555_5555_5555_5555),
    ("sparse", 0x8421_0001_8000_8d01),
    ("high_half", 0xffff_ffff_0000_0000),
    ("low_half", 0x0000_0000_ffff_ffff),
];

pub fn wave_scans() -> Kernel {
    let mut k = K::new();
    for (name, exec) in SCAN_EXECS {
        k.a.exec_split(exec);
        let (incl, excl, total) = scan_section(&mut k, V_VAL, Scan::Add);
        k.store(incl, format!("{name} Add inclusive"));
        k.store(excl.expect("a sum has an exclusive form"), format!("{name} Add exclusive"));
        k.store_s(total, format!("{name} Add wave total"));
        for scan in [Scan::Add, Scan::MaxU] {
            let total = reduce_section(&mut k, V_VAL, scan);
            k.store_s(total, format!("{name} {scan:?} butterfly reduction"));
        }
        k.a.lit(vop2(V_AND_B32, 43, LITERAL, V_VAL), 0x100);
        k.a.push(vopc(V_CMP_NE_U32, int(0), 43));
        k.a.push2(vop3(V3_MBCNT_LO, 44, VCC_LO, int(0), 0));
        k.a.push2(vop3(V3_MBCNT_HI, 44, VCC_HI, v(44), 0));
        k.store(44, format!("{name} ballot prefix count"));
        k.a.push(sop1(S_BCNT1_I32_B64, 26, VCC_LO));
        k.store_s(26, format!("{name} ballot count"));
        k.a.push(sop1(S_FF1_I32_B64, 27, VCC_LO));
        k.store_s(27, format!("{name} ballot first"));
        k.a.push(sop1(S_FLBIT_I32_B64, 28, VCC_LO));
        k.store_s(28, format!("{name} ballot leading zeros"));
        k.a.push2(vop3(V3_MBCNT_LO, 45, EXEC_LO, int(0), 0));
        k.a.push2(vop3(V3_MBCNT_HI, 45, EXEC_HI, v(45), 0));
        k.store(45, format!("{name} active rank"));
        k.a.push(sop1(S_BCNT1_I32_B64, 29, EXEC_LO));
        k.store_s(29, format!("{name} active count"));
        k.full_exec();
    }
    k.kernel(
        "wave_scans",
        128,
        0,
        vec![Variant::plain()],
        vec!["s_or_saveexec_b64", "v_cndmask_b32", "v_add_nc_u32", "v_max_u32", "v_readlane_b32", "v_mbcnt_lo_u32_b32", "v_mbcnt_hi_u32_b32", "s_bcnt1_i32_b64"],
    )
}

pub const SWIZZLES: [(&str, u32); 10] = [
    ("quad 1032", 0x8000 | quad_ctrl([1, 0, 3, 2])),
    ("quad 3210", 0x8000 | quad_ctrl([3, 2, 1, 0])),
    ("quad bcast0", 0x8000 | quad_ctrl([0, 0, 0, 0])),
    ("butterfly 1", (1 << 10) | 0x1f),
    ("butterfly 2", (2 << 10) | 0x1f),
    ("butterfly 4", (4 << 10) | 0x1f),
    ("butterfly 8", (8 << 10) | 0x1f),
    ("butterfly 16", (16 << 10) | 0x1f),
    ("bcast lane 3 of 8", 0x18 | (3 << 5)),
    ("reverse 32", (0x1f << 10) | 0x1f),
];

pub const DPPS: [(&str, u32, bool, u32, u32); 10] = [
    ("row_shr:1 bc", 0x111, true, 0xf, 0xf),
    ("row_shr:1 keep", 0x111, false, 0xf, 0xf),
    ("row_shl:3 bc", 0x103, true, 0xf, 0xf),
    ("row_ror:5", 0x125, false, 0xf, 0xf),
    ("row_mirror", 0x140, false, 0xf, 0xf),
    ("row_half_mirror", 0x141, false, 0xf, 0xf),
    ("row_share:7", 0x157, false, 0xf, 0xf),
    ("row_xmask:5", 0x165, false, 0xf, 0xf),
    ("quad_perm 2301 rows 0,2 banks 1,3", 0x4e, false, 0x5, 0xa),
    ("row_shr:4 rows 1,3", 0x114, false, 0xa, 0xf),
];

const READ_LANES: [u32; 6] = [0, 17, 31, 32, 50, 63];

fn bpermute(k: &mut K, addr_v: u32, offset: u32, name: &str) {
    k.a.push2(ds(DS_BPERMUTE_B32, 52, addr_v, V_SRC, offset));
    k.a.wait();
    k.store(52, name.to_string());
}

pub fn cross_lane_full() -> Kernel {
    let mut k = K::new();
    for (name, off) in SWIZZLES {
        k.a.push2(ds(DS_SWIZZLE_B32, 50, V_SRC, 0, off));
        k.a.wait();
        k.store(50, format!("ds_swizzle {name}"));
    }
    k.a.push(vop2(V_XOR_B32, 51, int(5), V_LANE));
    k.a.push(vop2(V_LSHLREV_B32, 51, int(2), 51));
    bpermute(&mut k, 51, 0, "ds_bpermute lane^5");
    k.a.push(vop2(V_ADD_NC_U32, 51, int(37), V_LANE));
    k.a.push(vop2(V_LSHLREV_B32, 51, int(2), 51));
    bpermute(&mut k, 51, 0, "ds_bpermute lane+37 (cross-half address)");
    bpermute(&mut k, V_TID4, 8, "ds_bpermute tid*4 offset:8");
    k.a.push(vop2(V_SUB_NC_U32, 51, int(63), V_LANE));
    k.a.push(vop2(V_LSHLREV_B32, 51, int(2), 51));
    bpermute(&mut k, 51, 0, "ds_bpermute 63-lane");
    for (name, opc, s30, s31) in [
        ("v_permlane16 row reverse", V3_PERMLANE16, 0x89ab_cdefu32, 0x0123_4567u32),
        ("v_permlane16 scattered", V3_PERMLANE16, 0xc3a5_1f08, 0x2b7e_d964),
        ("v_permlanex16 identity", V3_PERMLANEX16, 0x7654_3210, 0xfedc_ba98),
        ("v_permlanex16 scattered", V3_PERMLANEX16, 0xc3a5_1f08, 0x2b7e_d964),
    ] {
        k.a.s_mov_lit(30, s30);
        k.a.s_mov_lit(31, s31);
        k.a.push2(vop3(opc, 53, v(V_SRC), 30, 31));
        k.store(53, name.to_string());
    }
    for (name, ctrl, bc, rows, banks) in DPPS {
        k.a.push(vop1(V_MOV_B32, 54, v(V_TID4)));
        k.a.push(vop1(V_MOV_B32, 54, 0xfa));
        k.a.push(dpp_word(V_SRC, ctrl, bc, rows, banks));
        k.store(54, format!("dpp {name}"));
    }
    k.a.push(vop1(V_MOV_B32, 54, v(V_TID4)));
    k.a.push(vop1(V_MOV_B32, 54, 0xe9));
    let sels: u32 = (0..8).map(|i| (7 - i) << (3 * i)).sum();
    k.a.push(V_SRC | (sels << 8));
    k.store(54, "dpp8 reverse 8");
    for lane in READ_LANES {
        k.a.push2(vop3(V3_READLANE_B32, 40, v(V_SRC), int(lane), 0));
        k.store_s(40, format!("v_readlane {lane}"));
    }
    k.a.s_mov_lit(41, 45);
    k.a.push2(vop3(V3_READLANE_B32, 42, v(V_SRC), 41, 0));
    k.store_s(42, "v_readlane s41=45");
    k.a.push(vop1(V_READFIRSTLANE_B32, 43, v(V_SRC)));
    k.store_s(43, "v_readfirstlane");
    k.a.push(vop1(V_MOV_B32, 55, v(V_TID4)));
    k.a.push2(vop3(V3_WRITELANE_B32, 55, 43, int(40), 0));
    k.store(55, "v_writelane lane 40");
    k.kernel(
        "cross_lane_full",
        128,
        0,
        vec![Variant::plain()],
        vec!["ds_swizzle_b32", "ds_bpermute_b32", "v_permlane16_b32", "v_permlanex16_b32", "v_readlane_b32", "v_readfirstlane_b32", "v_writelane_b32"],
    )
}

pub const QUAD_EXEC: u64 = 0x0f0f_f0f0_00ff_ff00;
pub const HALF_ROWS_EXEC: u64 = 0xffff_0000_ffff_ffff;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Div {
    QuadDpp,
    QuadSwizzle,
    QuadBpermute,
    QuadReadFirstLane,
    QuadReadInactiveLane0,
    QuadReadInactiveLane63,
    QuadActiveRank,
    RowsBpermute,
    RowsReadFirstLane,
}

pub const DIV_PARTS: [Div; 9] = [
    Div::QuadDpp,
    Div::QuadSwizzle,
    Div::QuadBpermute,
    Div::QuadReadFirstLane,
    Div::QuadReadInactiveLane0,
    Div::QuadReadInactiveLane63,
    Div::QuadActiveRank,
    Div::RowsBpermute,
    Div::RowsReadFirstLane,
];

pub fn cross_lane_divergent(parts: &[Div]) -> Kernel {
    let mut k = K::new();
    for &part in parts {
        let rows = matches!(part, Div::RowsBpermute | Div::RowsReadFirstLane);
        k.a.exec_split(if rows { HALF_ROWS_EXEC } else { QUAD_EXEC });
        match part {
            Div::QuadDpp => {
                k.a.push(vop1(V_MOV_B32, 54, v(V_TID4)));
                k.a.push(vop1(V_MOV_B32, 54, 0xfa));
                k.a.push(dpp_word(V_SRC, quad_ctrl([1, 0, 3, 2]), false, 0xf, 0xf));
                k.store(54, "quad exec: dpp quad_perm 1032");
            }
            Div::QuadSwizzle => {
                k.a.push2(ds(DS_SWIZZLE_B32, 50, V_SRC, 0, 0x8000 | quad_ctrl([3, 2, 1, 0])));
                k.a.wait();
                k.store(50, "quad exec: ds_swizzle quad 3210");
            }
            Div::QuadBpermute => {
                k.a.push(vop2(V_XOR_B32, 51, int(4), V_LANE));
                k.a.push(vop2(V_LSHLREV_B32, 51, int(2), 51));
                bpermute(&mut k, 51, 0, "quad exec: ds_bpermute lane^4 (inactive sources read 0)");
            }
            Div::QuadReadFirstLane => {
                k.a.push(vop1(V_READFIRSTLANE_B32, 43, v(V_SRC)));
                k.store_s(43, "quad exec: v_readfirstlane");
            }
            Div::QuadReadInactiveLane0 => {
                k.a.push2(vop3(V3_READLANE_B32, 44, v(V_SRC), int(0), 0));
                k.store_s(44, "quad exec: v_readlane of inactive lane 0");
            }
            Div::QuadReadInactiveLane63 => {
                k.a.push2(vop3(V3_READLANE_B32, 45, v(V_SRC), int(63), 0));
                k.store_s(45, "quad exec: v_readlane of inactive lane 63");
            }
            Div::QuadActiveRank => {
                k.a.push2(vop3(V3_MBCNT_LO, 46, EXEC_LO, int(0), 0));
                k.a.push2(vop3(V3_MBCNT_HI, 46, EXEC_HI, v(46), 0));
                k.store(46, "quad exec: active rank");
            }
            Div::RowsBpermute => {
                k.a.push(vop2(V_ADD_NC_U32, 51, int(16), V_LANE));
                k.a.push(vop2(V_LSHLREV_B32, 51, int(2), 51));
                bpermute(&mut k, 51, 0, "rows exec: ds_bpermute lane+16");
            }
            Div::RowsReadFirstLane => {
                k.a.push(vop1(V_READFIRSTLANE_B32, 43, v(V_SRC)));
                k.store_s(43, "rows exec: v_readfirstlane");
            }
        }
        k.full_exec();
    }
    k.kernel("cross_lane_divergent", 128, 0, vec![Variant::plain()], vec![])
}

pub const ODD_OFF_EXEC: u64 = 0x5555_5555_5555_5555;

pub fn cross_lane_divergent_rows(which: &str) -> Kernel {
    let mut k = K::new();
    k.a.push(vop1(V_MOV_B32, 54, v(V_TID4)));
    k.a.exec_split(ODD_OFF_EXEC);
    match which {
        "row_shr" => {
            k.a.push(vop1(V_MOV_B32, 54, 0xfa));
            k.a.push(dpp_word(V_SRC, 0x111, true, 0xf, 0xf));
        }
        "permlane16" => {
            k.a.s_mov_lit(30, 0x89ab_cdef);
            k.a.s_mov_lit(31, 0x0123_4567);
            k.a.push2(vop3(V3_PERMLANE16, 54, v(V_SRC), 30, 31));
        }
        "swizzle" => {
            k.a.push2(ds(DS_SWIZZLE_B32, 54, V_SRC, 0, (2 << 10) | 0x1f));
            k.a.wait();
        }
        _ => unreachable!("unknown divergent row op {which}"),
    }
    k.full_exec();
    k.store(54, format!("even exec: {which}"));
    k.kernel("cross_lane_divergent_rows", 64, 0, vec![Variant::plain()], vec![])
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaskJoin {
    Phi,
    StraightMask,
}

pub fn mask_data_variants() -> Vec<Variant> {
    vec![
        Variant { name: "mask path, lanes > 10 (low word set)".into(), user: [0, 0x1234, 10, 0], patches: vec![] },
        Variant { name: "mask path, lanes > 40 (low word zero)".into(), user: [0, 0x1234, 40, 0], patches: vec![] },
        Variant { name: "mask path, no lanes".into(), user: [0, 0x1234, 63, 0], patches: vec![] },
        Variant { name: "data path, zero".into(), user: [1, 0, 10, 0], patches: vec![] },
        Variant { name: "data path, sign bit".into(), user: [1, 0x8000_0000, 10, 0], patches: vec![] },
        Variant { name: "data path, one".into(), user: [7, 1, 63, 0], patches: vec![] },
    ]
}

pub fn mask_data_phi(join_form: MaskJoin, variants: Vec<Variant>) -> Kernel {
    let mut k = K::new();
    for (cmp, branch, tag) in [(S_CMP_LG_U32, S_CBRANCH_SCC0, "s_cmp_lg_u32/scc0"), (S_CMP_EQ_U32, S_CBRANCH_SCC1, "s_cmp_eq_u32/scc1")] {
        let data = k.a.label();
        let join = k.a.label();
        let zero = k.a.label();
        let end = k.a.label();
        if join_form == MaskJoin::Phi {
            k.a.push(sopc(S_CMP_EQ_U32, 0, int(0)));
            k.a.branch(S_CBRANCH_SCC0, data);
        }
        k.a.push2(vop3(V_CMP_LT_U32, 8, 2, v(V_LANE), 0));
        k.a.branch(S_BRANCH, join);
        k.a.bind(data);
        k.a.push(sop1(S_MOV_B32, 8, 1));
        k.a.push(sop1(S_MOV_B32, 9, int(0)));
        k.a.bind(join);
        k.store_s(8, format!("{tag}: joined s8"));
        k.a.push(sopc(cmp, 8, int(0)));
        k.a.branch(branch, zero);
        k.a.v_mov_lit(V_TMP, 0x1111_0000 | 1);
        k.a.branch(S_BRANCH, end);
        k.a.bind(zero);
        k.a.v_mov_lit(V_TMP, 0x2222_0000 | 2);
        k.a.bind(end);
        k.store(V_TMP, format!("{tag}: taken path"));
        k.a.push(sop2(S_ADD_U32, 10, 8, int(3)));
        k.store_s(10, format!("{tag}: s8 + 3 as data"));
    }
    let name = match join_form {
        MaskJoin::Phi => "mask_data_phi",
        MaskJoin::StraightMask => "mask_as_data_without_phi",
    };
    k.kernel(name, 128, 0, variants, vec!["v_cmp_lt_u32", "s_cmp_lg_u32", "s_cmp_eq_u32", "s_cbranch_scc1"])
}

pub const COUNT_WORD: usize = 1000;
pub const COUNTED_THREADS: u32 = 128;

// by_hash::COUNTED_VIEWS is keyed by the blake3 of shipped containers, so a synthetic one gets this count==0 early-out shape through the generic lowering.
pub fn counted_reduction(from_memory: bool) -> Kernel {
    let mut k = K::new();
    let empty = k.a.label();
    let end = k.a.label();
    if from_memory {
        root_view(&mut k, 12, CBV);
        k.a.push2(smem(S_BUFFER_LOAD_DWORD, 10, 12, (COUNT_WORD * 4) as i32, NULL));
        k.a.wait();
    } else {
        k.a.push(sop1(S_MOV_B32, 10, 0));
    }
    k.a.push(sopc(S_CMP_EQ_U32, 10, int(0)));
    k.a.branch(S_CBRANCH_SCC1, empty);
    k.a.push(sop1(S_MOV_B32, 11, int(0)));
    k.a.push(vop1(V_MOV_B32, 20, int(0)));
    k.a.push(vop1(V_MOV_B32, 21, int(0)));
    let top = k.a.here();
    k.a.lit(sop2(S_MUL_I32, 12, 11, LITERAL), COUNTED_THREADS * 4);
    k.a.push(vop2(V_ADD_NC_U32, 22, 12, V_TID4));
    k.a.push2(global(GLOBAL_LOAD_DWORD, 23, 22, UAV, 0));
    k.a.wait();
    k.a.push(vop2(V_ADD_NC_U32, 20, v(20), 23));
    k.a.push(vop2(V_MAX_U32, 21, v(21), 23));
    k.a.push(sop2(S_ADD_U32, 11, 11, int(1)));
    k.a.push(sopc(S_CMP_LT_U32, 11, 10));
    k.a.branch(S_CBRANCH_SCC1, top);
    k.store(20, "per-lane sum over 0..count");
    k.store(21, "per-lane max over 0..count");
    let total = reduce_section(&mut k, 20, Scan::Add);
    k.store_s(total, "wave sum");
    let total = reduce_section(&mut k, 21, Scan::MaxU);
    k.store_s(total, "wave max");
    k.store_s(11, "iterations");
    k.a.branch(S_BRANCH, end);
    k.a.bind(empty);
    k.a.push(vop1(V_MOV_B32, V_TMP, int(0)));
    for name in ["per-lane sum over 0..count", "per-lane max over 0..count", "wave sum", "wave max", "iterations"] {
        let at = OUT_BASE + (k.slots.iter().position(|s| s == name).expect("slot") * STRIDE * 4) as u32;
        k.a.lit(vop2(V_ADD_NC_U32, V_STORE, LITERAL, V_TID4), at);
        k.a.push2(global(GLOBAL_STORE_DWORD, V_TMP, V_STORE, UAV, 0));
    }
    k.a.bind(end);
    let variants = [0u32, 1, 5, 8]
        .iter()
        .map(|&n| {
            if from_memory {
                Variant { name: format!("count {n} (memory)"), user: [0xffff_ffff, 0, 0, 0], patches: vec![(COUNT_WORD, n)] }
            } else {
                Variant { name: format!("count {n} (root constant)"), user: [n, 0, 0, 0], patches: vec![(COUNT_WORD, 0xffff_ffff)] }
            }
        })
        .collect();
    let name = if from_memory { "counted_reduction_memory" } else { "counted_reduction_constant" };
    k.kernel(name, COUNTED_THREADS, 0, variants, vec!["global_load_dword", "s_cbranch_scc1"])
}

pub const BIG_NEG: u32 = 0xf000_0000;

#[derive(Clone, Copy, Debug)]
pub enum S1 {
    Global { p: u32, voff: u32, inst: i32 },
    Buffer { p: u32, voff: u32, soff: u32, inst: u32 },
}

pub const S1_FORMS: [(&str, S1); 5] = [
    ("global: P=-0x10000000, voff=+0x10000050, inst=-16", S1::Global { p: BIG_NEG, voff: 0x1000_0050, inst: -16 }),
    ("global: P=+0x100, inst=-0x100", S1::Global { p: 0x100, voff: 0, inst: -0x100 }),
    ("global: P=-0x40, voff=+0x80, inst=-0x20", S1::Global { p: 0xffff_ffc0, voff: 0x80, inst: -0x20 }),
    ("buffer: P=+0x40", S1::Buffer { p: 0x40, voff: 0, soff: 0, inst: 0 }),
    ("buffer: P=+0x40, soffset=0x100, inst=0x6c0", S1::Buffer { p: 0x40, voff: 0, soff: 0x100, inst: 0x6c0 }),
];

pub const S1_NEGATIVE_VIEW_FORMS: [(&str, S1); 2] = [
    ("buffer: P=-0x200, voff=+0x100, soffset=0x80, inst=0x100", S1::Buffer { p: 0xffff_fe00, voff: 0x100, soff: 0x80, inst: 0x100 }),
    ("buffer: P=-0x80000000, voff=+0x80000000, soffset=0x20, inst=0x20", S1::Buffer { p: 0x8000_0000, voff: 0x8000_0000, soff: 0x20, inst: 0x20 }),
];

fn displaced(k: &mut K, dst: u32, root: u32, p: u32) {
    let hi = if (p as i32) < 0 { neg(1) } else { int(0) };
    k.a.lit(sop2(S_ADD_U32, dst, root, LITERAL), p);
    k.a.push(sop2(S_ADDC_U32, dst + 1, root + 1, hi));
}

pub fn s1_wrapping_offsets(forms: &[(&str, S1)]) -> Kernel {
    let mut k = K::new();
    for &(name, form) in forms {
        match form {
            S1::Global { p, voff, inst } => {
                displaced(&mut k, 8, UAV, p);
                k.a.lit(vop2(V_ADD_NC_U32, 31, LITERAL, V_TID4), voff);
                k.a.push2(global(GLOBAL_LOAD_DWORD, 30, 31, 8, inst));
            }
            S1::Buffer { p, voff, soff, inst } => {
                displaced(&mut k, 12, UAV, p);
                k.a.s_mov_lit(14, u32::MAX);
                k.a.s_mov_lit(15, 0x0002_7fac);
                k.a.s_mov_lit(16, soff);
                k.a.lit(vop2(V_ADD_NC_U32, 33, LITERAL, V_TID4), voff);
                k.a.push2(mubuf_load(30, 33, 12, 16, inst, true));
            }
        }
        k.a.wait();
        k.store(30, name.to_string());
    }
    k.kernel("s1_wrapping_offsets", 128, 0, vec![Variant::plain()], vec!["s_addc_u32"])
}

pub const VIEW_DWORD3: u32 = 0x0002_7fac;

fn root_view(k: &mut K, dst: u32, root: u32) {
    k.a.push(sop1(S_MOV_B32, dst, root));
    k.a.push(sop1(S_MOV_B32, dst + 1, root + 1));
    k.a.s_mov_lit(dst + 2, u32::MAX);
    k.a.s_mov_lit(dst + 3, VIEW_DWORD3);
}

#[derive(Clone, Copy, Debug)]
pub enum S3 {
    Load { byte: i32 },
    Load2 { byte: i32 },
    Based { base_bias: u32, byte: i32 },
    SOffset { byte: i32, soffset: u32 },
    Buffer { byte: i32 },
    Buffer2 { byte: i32 },
    BufferSOffset { byte: i32, soffset: u32 },
}

pub const S3_FORMS: [(&str, S3); 6] = [
    ("s_buffer_load_dword offset 4k+1", S3::Buffer { byte: 4 * 17 + 1 }),
    ("s_buffer_load_dword offset 4k+2", S3::Buffer { byte: 4 * 33 + 2 }),
    ("s_buffer_load_dword offset 4k+3", S3::Buffer { byte: 4 * 50 + 3 }),
    ("s_buffer_load_dwordx2 offset 4k+3", S3::Buffer2 { byte: 4 * 70 + 3 }),
    ("s_buffer_load_dword soffset 4k+2", S3::BufferSOffset { byte: 4 * 100, soffset: 4 * 7 + 2 }),
    ("s_buffer_load_dword offset 4k + soffset 4k+3", S3::BufferSOffset { byte: 4 * 120 + 1, soffset: 4 * 3 + 2 }),
];

pub const S3_ROOT_POINTER_FORMS: [(&str, S3); 4] = [
    ("s_load_dword offset 4k+1", S3::Load { byte: 4 * 17 + 1 }),
    ("s_load_dwordx2 offset 4k+3", S3::Load2 { byte: 4 * 70 + 3 }),
    ("s_load_dword base+5 offset 4k", S3::Based { base_bias: 5, byte: 4 * 90 }),
    ("s_load_dword soffset 4k+2", S3::SOffset { byte: 4 * 100, soffset: 4 * 7 + 2 }),
];

pub fn s3_unaligned_smem(root: u32, forms: &[(&str, S3)]) -> Kernel {
    let mut k = K::new();
    root_view(&mut k, 12, root);
    for &(name, form) in forms {
        match form {
            S3::Load { byte } => k.a.push2(smem(S_LOAD_DWORD, 20, root, byte, NULL)),
            S3::Load2 { byte } => k.a.push2(smem(S_LOAD_DWORDX2, 20, root, byte, NULL)),
            S3::Based { base_bias, byte } => {
                displaced(&mut k, 8, root, base_bias);
                k.a.push2(smem(S_LOAD_DWORD, 20, 8, byte, NULL))
            }
            S3::SOffset { byte, soffset } => {
                k.a.s_mov_lit(25, soffset);
                k.a.push2(smem(S_LOAD_DWORD, 20, root, byte, 25))
            }
            S3::Buffer { byte } => k.a.push2(smem(S_BUFFER_LOAD_DWORD, 20, 12, byte, NULL)),
            S3::Buffer2 { byte } => k.a.push2(smem(S_BUFFER_LOAD_DWORDX2, 20, 12, byte, NULL)),
            S3::BufferSOffset { byte, soffset } => {
                k.a.s_mov_lit(25, soffset);
                k.a.push2(smem(S_BUFFER_LOAD_DWORD, 20, 12, byte, 25))
            }
        };
        k.a.wait();
        k.store_s(20, name.to_string());
        if matches!(form, S3::Load2 { .. } | S3::Buffer2 { .. }) {
            k.store_s(21, format!("{name} [1]"));
        }
    }
    let name = if root == CBV { "s3_unaligned_smem_cbv" } else { "s3_unaligned_smem_uav" };
    k.kernel(name, 64, 0, vec![Variant::plain()], vec![])
}

pub const LDS_BYTES: u32 = 1024;
const COUNTERS: u32 = 512;

pub fn lds_exchange_atomics() -> Kernel {
    let mut k = K::new();
    k.a.push(vopc(V_CMP_GT_U32, int(9), 0));
    k.a.push(sop1(S_AND_SAVEEXEC_B64, 30, VCC_LO));
    k.a.push(vop1(V_MOV_B32, 60, int(0)));
    k.a.lit(vop2(V_ADD_NC_U32, 61, LITERAL, V_TID4), COUNTERS);
    k.a.push2(ds(DS_WRITE_B32, 0, 61, 60, 0));
    k.a.push(sop1(S_MOV_B64, EXEC_LO, 30));
    k.a.push2(ds(DS_WRITE_B32, 0, V_TID4, V_VAL, 0));
    k.a.wait();
    k.a.push(sopp(S_BARRIER, 0));
    k.a.push(vop2(V_XOR_B32, 62, int(32), 0));
    k.a.push(vop2(V_LSHLREV_B32, 62, int(2), 62));
    k.a.push2(ds(DS_READ_B32, 50, 62, 0, 0));
    k.a.wait();
    k.store(50, "ds_read tid^32 (other half)");
    k.a.push(vop2(V_XOR_B32, 62, int(64), 0));
    k.a.push(vop2(V_LSHLREV_B32, 62, int(2), 62));
    k.a.push2(ds(DS_READ_B32, 51, 62, 0, 0));
    k.a.wait();
    k.store(51, "ds_read tid^64 (other wave)");
    k.a.push(vop2(V_AND_B32, 63, int(7), 0));
    k.a.push(vop2(V_LSHLREV_B32, 63, int(2), 63));
    k.a.lit(vop2(V_ADD_NC_U32, 63, LITERAL, 63), COUNTERS);
    k.a.push2(ds(DS_ADD_U32, 0, 63, V_VAL, 0));
    k.a.exec_split(0xaaaa_aaaa_aaaa_aaaa);
    k.a.push(vop1(V_MOV_B32, 60, int(1)));
    k.a.lit(vop1(V_MOV_B32, 61, LITERAL), COUNTERS + 32);
    k.a.push2(ds(DS_ADD_U32, 0, 61, 60, 0));
    k.full_exec();
    k.a.wait();
    k.a.push(sopp(S_BARRIER, 0));
    k.a.push(vop1(V_MOV_B32, 60, int(0)));
    k.a.push2(ds(DS_ADD_RTN_U32, 52, 63, 60, 0));
    k.a.wait();
    k.store(52, "ds_add_rtn 0 after barrier: tid&7 counter sum");
    k.a.lit(vop1(V_MOV_B32, 61, LITERAL), COUNTERS);
    k.a.push2(ds(DS_READ_B32, 53, 61, 0, 32));
    k.a.wait();
    k.store(53, "ds_read odd-lane counter (offset:32)");
    k.kernel("lds_exchange_atomics", 128, LDS_BYTES, vec![Variant::plain()], vec!["ds_write_b32", "ds_read_b32", "ds_add_u32", "ds_add_rtn_u32", "s_barrier"])
}

pub const SCALAR_SCAN_BASE: usize = 900;

pub fn dead_latch_loops() -> Kernel {
    let mut k = K::new();
    k.a.push(sop1(S_MOV_B32, 11, int(1)));
    k.a.push(vop1(V_MOV_B32, 20, int(0)));
    let top = k.a.here();
    let exit = k.a.label();
    k.a.push2(global(GLOBAL_LOAD_DWORD, 21, V_TID4, UAV, 0));
    k.a.wait();
    k.a.push(vop2(V_ADD_NC_U32, 20, v(20), 21));
    k.a.push(sopc(S_CMP_EQ_U32, 11, int(1)));
    k.a.branch(S_CBRANCH_SCC1, exit);
    k.a.branch(S_BRANCH, top);
    k.a.bind(exit);
    k.store(20, "constant exit: acc after load");

    k.a.push(sop1(S_MOV_B32, 10, int(0)));
    k.a.push(vop1(V_MOV_B32, 22, v(V_VAL)));
    let top = k.a.here();
    let exit = k.a.label();
    k.a.push(vop2(V_ADD_NC_U32, 23, 10, V_TID4));
    k.a.push2(global(GLOBAL_LOAD_DWORD, 24, 23, UAV, 0x40));
    k.a.wait();
    k.a.push(vop2(V_XOR_B32, 22, v(22), 24));
    k.a.push(sop2(S_ADD_U32, 10, 10, int(4)));
    k.a.push(sopc(S_CMP_GT_U32, 10, int(0)));
    k.a.branch(S_CBRANCH_SCC1, exit);
    k.a.branch(S_BRANCH, top);
    k.a.bind(exit);
    k.store(22, "runtime exit on first trip: xor of loaded word");
    k.store_s(10, "runtime exit on first trip: counter");

    root_view(&mut k, 16, CBV);
    k.a.push(sop1(S_MOV_B32, 12, int(0)));
    k.a.push(vop1(V_MOV_B32, 25, int(0)));
    let top = k.a.here();
    let exit = k.a.label();
    k.a.lit(sop2(S_ADD_U32, 13, 12, LITERAL), (SCALAR_SCAN_BASE * 4) as u32);
    k.a.push2(smem(S_BUFFER_LOAD_DWORD, 14, 16, 0, 13));
    k.a.wait();
    k.a.push(vop2(V_ADD_NC_U32, 25, 14, 25));
    k.a.push(sop2(S_ADD_U32, 12, 12, int(4)));
    k.a.push(sopc(S_CMP_LG_U32, 14, int(0)));
    k.a.branch(S_CBRANCH_SCC1, exit);
    k.a.branch(S_BRANCH, top);
    k.a.bind(exit);
    k.store(25, "scan until nonzero: acc");
    k.store_s(12, "scan until nonzero: bytes walked");
    let variants = vec![
        Variant { name: "first scalar word nonzero".into(), user: [0; 4], patches: vec![(SCALAR_SCAN_BASE, 0x55)] },
        Variant {
            name: "fourth scalar word nonzero".into(),
            user: [0; 4],
            patches: vec![(SCALAR_SCAN_BASE, 0), (SCALAR_SCAN_BASE + 1, 0), (SCALAR_SCAN_BASE + 2, 0), (SCALAR_SCAN_BASE + 3, 0x1234_5678)],
        },
    ];
    k.kernel("dead_latch_loops", 128, 0, variants, vec!["global_load_dword", "s_buffer_load_dword", "s_branch"])
}
