//! Seeded edge-value fuzz families for the GFX10 oracle: carry chains, buffer OOB, float legality, bitfields, cross-lane and LDS atomics.

use std::sync::OnceLock;

use super::asm::{op::*, *};
use super::kernels::{IN_WORDS, K, Kernel, OUT_BASE, STRIDE, UAV, Variant};
use super::oracle::{
    AtomicCheck, AtomicKind, Float16Expect, Float32Expect, HalfExpect, SlotPolicy, assert_decodes, check_with_policy, check_with_refusals,
};

pub const DEFAULT_SEED: u64 = 0x5244_4E41_325F_4953;
const SEED_ENV: &str = "VSV_ORACLE_FUZZ_SEED";
const LANES: usize = 128;
const ARRAYS: usize = 8;
const ARRAY_BYTES: u32 = (LANES * 4) as u32;
const _: () = assert!(ARRAYS * LANES == IN_WORDS);

const V_LANE: u32 = 1;
const V_VAL: u32 = 8;
const V_SRC: u32 = 9;
const V_TID4: u32 = 14;
const V_ADDR: u32 = 31;
const V_A: u32 = 32;
const V_B: u32 = 33;
const V_C: u32 = 34;
const V_R: u32 = 35;
const V_CANARY: u32 = 60;
const S_MASK: u32 = 20;
const S_CSELECT_B32: u32 = 0x0a;
const CANARY_BASE: u32 = 0xCAFE_BABE;
const QNAN32: u32 = 0x7fc0_0000;

pub const EDGE_U32: [u32; 19] = [
    0,
    1,
    2,
    3,
    7,
    15,
    31,
    32,
    33,
    63,
    64,
    0x5555_5555,
    0xaaaa_aaaa,
    0x7fff_fffe,
    0x7fff_ffff,
    0x8000_0000,
    0x8000_0001,
    0xffff_fffe,
    0xffff_ffff,
];

pub const EDGE_F32: [u32; 22] = [
    0x0000_0000,
    0x8000_0000,
    0x0000_0001,
    0x8000_0001,
    0x007f_ffff,
    0x807f_ffff,
    0x0080_0000,
    0x8080_0000,
    0x3f00_0000,
    0xbf00_0000,
    0x3f80_0000,
    0xbf80_0000,
    0x3fc0_0000,
    0x4000_0000,
    0x7f7f_ffff,
    0xff7f_ffff,
    0x7f80_0000,
    0xff80_0000,
    0x7fc0_0000,
    0x7fc1_2345,
    0xffc0_0001,
    0x7f80_0001,
];

pub const EDGE_F16: [u16; 17] = [
    0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x0400, 0x3800, 0x3c00, 0xbc00, 0x4000, 0x7bff, 0xfbff, 0x7c00, 0xfc00, 0x7e00, 0x7e55, 0x7c01,
];

pub const EDGE_EXEC: [u64; 9] = [
    u64::MAX,
    0xffff_ffff_0000_0000,
    0x0000_0000_ffff_ffff,
    0xaaaa_aaaa_5555_5555,
    1u64 << 63,
    1,
    0x0f0f_f0f0_00ff_ff00,
    0x00f0_0f00_f000_0f0f,
    0x8421_0001_8000_8d01,
];

pub struct SplitMix64(u64);

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        SplitMix64(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    pub fn below(&mut self, n: u32) -> u32 {
        ((u64::from(self.next_u32()) * u64::from(n)) >> 32) as u32
    }

    pub fn chance(&mut self, pct: u32) -> bool {
        self.below(100) < pct
    }

    pub fn pick<T: Copy>(&mut self, xs: &[T]) -> T {
        xs[self.below(xs.len() as u32) as usize]
    }
}

fn parse_seed(s: &str) -> Option<u64> {
    let t = s.trim().replace('_', "");
    match t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        Some(h) => u64::from_str_radix(h, 16).ok(),
        None => t.parse().ok(),
    }
}

pub fn seed_from_env() -> u64 {
    match std::env::var(SEED_ENV) {
        Ok(s) => parse_seed(&s).unwrap_or_else(|| panic!("{SEED_ENV}={s:?} is neither 0x-hex nor a decimal u64")),
        Err(_) => DEFAULT_SEED,
    }
}

fn family_rng(seed: u64, tag: u64) -> SplitMix64 {
    SplitMix64::new(seed ^ tag.wrapping_mul(0x9E37_79B9_7F4A_7C15))
}

struct SeedGuard {
    seed: u64,
    family: &'static str,
}

impl SeedGuard {
    fn start(family: &'static str, tag: u64) -> (Self, SplitMix64) {
        let seed = seed_from_env();
        eprintln!("fuzz {family}: seed = 0x{seed:016x}");
        (SeedGuard { seed, family }, family_rng(seed, tag))
    }
}

impl Drop for SeedGuard {
    fn drop(&mut self) {
        if std::thread::panicking() {
            eprintln!("fuzz {} failed: seed = 0x{:016x}; reproduce with {SEED_ENV}=0x{:016x}", self.family, self.seed, self.seed);
        }
    }
}

#[test]
fn oracle_mtbuf_dst_sel_one_oob() {
    let mut k = K::new();
    for format in [20, 22, 75, 77] {
        for records in [0, 32] {
            buffer_view(&mut k.a, 0, 16, records, 0);
            k.a.s_mov_lit(15, (VIEW_DWORD3_OOB3 & !(3 << 28 | 7 << 9)) | (1 << 9));
            k.a.push2(mtbuf(format, 4, false)).wait();
            for i in 0..4 {
                k.store(V_A + i, format!("SEL_1 format={format} records={records} channel={i}"));
            }
        }
    }
    super::oracle::check(&k.kernel("mtbuf_dst_sel_one", 64, 0, vec![Variant::plain()], vec!["tbuffer_load_format_xyzw"]));
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum DescriptorSource {
    Vector,
    Table,
    ResourceHeap,
}

const TABLE_BASE: u32 = 8 * 32;

pub(super) fn loaded_buffer(source: DescriptorSource) -> Kernel {
    let vector = source == DescriptorSource::Vector;
    let mut k = K::new();
    let mut variant = Variant::plain();
    let base = if vector { super::oracle::FAKE_BASE } else { u64::from(TABLE_BASE) };
    for (entry, size) in [256, 128, 0, 0].into_iter().enumerate() {
        let va = base + 512 + 256 * entry as u64;
        let words = if entry == 3 { [0; 4] } else { [va as u32, (va >> 32) as u32, size, VIEW_DWORD3_OOB3] };
        variant.patches.extend(words.into_iter().enumerate().map(|(i, x)| (entry * 8 + i, x)));
    }
    k.a.push(vop2(V_AND_B32, 20, int(3), V_LANE));
    k.a.push(vop2(V_LSHLREV_B32, 21, int(5), 20));
    if vector {
        buffer_view(&mut k.a, 0, 0, 128, 3);
        k.a.push2(mubuf(0x0e, 24, 21, 12, int(0), 0, true, false)).wait();
    } else {
        k.a.push(sop1(S_MOV_B32, 1, int(0)));
    }
    k.a.v_mov_lit(V_A, 0xfeed_beef);
    for entry in 0..4 {
        k.a.push(vopc(V_CMP_EQ_U32, int(entry), 20));
        k.a.push(sop1(S_AND_SAVEEXEC_B64, S_MASK, VCC_LO));
        if vector {
            for i in 0..4 {
                k.a.push(vop1(V_READFIRSTLANE_B32, 16 + i, v(24 + i)));
            }
        } else {
            k.a.push(vop1(V_READFIRSTLANE_B32, 22, v(21)));
            // Direct heaps start at zero, while a table root already points at the first entry.
            let offset = if source == DescriptorSource::ResourceHeap { TABLE_BASE as i32 } else { 0 };
            k.a.push2(smem(2, 16, 0, offset, 22)).wait();
        }
        k.a.push2(mubuf_load(V_A, V_TID4, 16, int(0), 0, true)).wait();
        k.a.push(sop1(S_MOV_B64, EXEC_LO, S_MASK));
    }
    k.store(V_A, "loaded");
    let load = if vector { "buffer_load_dwordx4" } else { "s_load_dwordx4" };
    k.kernel("loaded_buffer", 64, 0, vec![variant], vec![load, "v_readfirstlane_b32", "buffer_load_dword"])
}

pub(super) fn table_reference(k: &Kernel, source: DescriptorSource) -> Vec<u8> {
    let mut mem = k.memory(&k.variants[0]);
    let root = if source == DescriptorSource::ResourceHeap { 0 } else { TABLE_BASE };
    let launch = super::ref_eval::Launch { threads: 64, user_sgprs: vec![root, 0, 0, 0, TABLE_BASE, 0], lds_bytes: 0, base: TABLE_BASE.into() };
    super::ref_eval::run(&k.code, &launch, &mut mem).unwrap();
    mem
}

#[test]
fn oracle_vector_descriptor_load() {
    let k = loaded_buffer(DescriptorSource::Vector);
    check_with_refusals(&k, &super::refused_on_both("a descriptor read from the first lane of a buffer load"));
}

#[test]
fn oracle_loaded_table_descriptors() {
    loaded_descriptors(DescriptorSource::Table);
}

#[test]
fn oracle_loaded_resource_heap() {
    loaded_descriptors(DescriptorSource::ResourceHeap);
}

fn loaded_descriptors(source: DescriptorSource) {
    use super::gpu::{CorpusJob, JobPtr, PUSH_BYTES, ROOT_DESCS, Set0Binding, Set0Desc, host};
    use super::oracle::{HeapLimits, assert_dual_gpu_if_required, spirv_val, translate_container_in_heap};
    let direct_heap = source == DescriptorSource::ResourceHeap;
    let k = loaded_buffer(source);
    assert_decodes(&k);
    let expected = table_reference(&k, source);
    let container = super::container::table_container(&k.code, direct_heap);
    let mut ran = Vec::new();
    let mut failures = Vec::new();
    let caps = host().spirv_caps();
    for gpu in &host().gpus {
        let mut gpu = gpu.lock().unwrap_or_else(|e| e.into_inner());
        let info = gpu.info.clone();
        let heap = HeapLimits { view: 12, title: if direct_heap { 12 } else { 1 } };
        let shader = translate_container_in_heap(k.name, &container, info.host_wave(), Some(heap), caps).unwrap();
        spirv_val(shader.spirv_bytes()).unwrap();
        let mut push = [0; PUSH_BYTES as usize];
        for u in &shader.user_data {
            let value = match u.root {
                vesuvite_shader::RootType::Table => TABLE_BASE,
                vesuvite_shader::RootType::ResourceHeap | vesuvite_shader::RootType::Other(_) => 0,
                _ => panic!("unexpected table data {u:?}"),
            };
            let at = 16 + u.index as usize * 4;
            push[at..at + 4].copy_from_slice(&value.to_le_bytes());
        }
        let memory = k.memory(&k.variants[0]);
        let mut table = vec![0u32; 12];
        table[0] = vesuvite_shader::TABLE_HEADER_TAG;
        table[7] = vesuvite_shader::TABLE_HEADER_TAG | 4;
        table[8..].copy_from_slice(&[5, 4, 6, 0]);
        let mut slots = vec![Set0Desc::Null; 13];
        slots[if direct_heap { 8 } else { 5 }] = Set0Desc::Buffer { buf: 2, offset: 512, range: 256 };
        slots[if direct_heap { 9 } else { 4 }] = Set0Desc::Buffer { buf: 2, offset: 768, range: 128 };
        let buffers = vec![vec![0; 128], vec![0; ROOT_DESCS + 16 * shader.root_bindings.len()], memory, table.into_iter().flat_map(u32::to_le_bytes).collect(), vec![0; 4096], vec![0; 4096]];
        let mut ptrs = Vec::new();
        for (at, target) in [(0, 3), (16, 4), (48, 4), (112, 4), (120, 5)] {
            ptrs.push(JobPtr { buf: 0, at, target, offset: 0, size: (at < 112).then_some(buffers[target].len() as u32) });
        }
        for i in 0..shader.root_bindings.len() {
            ptrs.push(JobPtr { buf: 1, at: ROOT_DESCS + 16 * i, target: 2, offset: 0, size: Some(buffers[2].len() as u32) });
        }
        let out = gpu.run_corpus(&CorpusJob {
            spirv: shader.spirv_bytes(), required_subgroup_size: shader.required_subgroup_size, groups: [1; 3], push, push_ptrs: vec![(0, 0, 0), (8, 1, 0)],
            buffers, ptrs, set0: vec![Set0Binding { binding: 2, ty: ash::vk::DescriptorType::STORAGE_BUFFER, slots }], images: vec![], samplers: vec![], records: None,
        }).unwrap();
        assert_eq!(out.buffers[2].len(), expected.len());
        if let Some(i) = out.buffers[2].iter().zip(&expected).position(|(a, b)| a != b) {
            let p = i & !3;
            failures.push(format!("{} {} got {:02x?} want {:02x?}", info.label(), k.describe_word(p / 4), &out.buffers[2][p..p + 4], &expected[p..p + 4]));
        }
        ran.push(info);
    }
    assert!(!ran.is_empty());
    assert_dual_gpu_if_required(&ran.iter().collect::<Vec<_>>(), k.name);
    assert!(failures.is_empty(), "{failures:?}");
}

fn buffer_view(a: &mut Asm, base: u32, stride: u32, records: u32, mode: u32) {
    a.lit(sop2(S_ADD_U32, 12, UAV, LITERAL), base);
    a.push(sop2(S_ADDC_U32, 13, UAV + 1, int(0)));
    if stride != 0 {
        a.lit(sop2(S_OR_B32, 13, 13, LITERAL), stride << 16);
    }
    a.s_mov_lit(14, records);
    a.s_mov_lit(15, (VIEW_DWORD3_OOB3 & !(3 << 28)) | (mode << 28));
}

fn indexed(op: u32, data: u32, addr: u32, offen: bool, imm: u32, glc: bool) -> [u32; 2] {
    let mut ins = mubuf(op, data, addr, 12, int(0), imm, offen, glc);
    ins[0] |= 1 << 13;
    ins
}

pub(super) fn mtbuf(format: u32, count: u32, store: bool) -> [u32; 2] {
    let mut ins = indexed(0, V_A, 0, false, 0, false);
    ins[0] = (0x3a << 26) | (format << 19) | ((count - 1 + 4 * u32::from(store)) << 16) | (1 << 13);
    ins
}

#[test]
fn oracle_indexed_strided_buffers() {
    let (_guard, mut rng) = SeedGuard::start("indexed_strided", 8);
    for mode in 0..4 {
        let mut k = K::new();
        load_array(&mut k, 20, 0, 0);
        load_array(&mut k, 21, 1, 0);
        k.a.wait();
        let mut variants = Vec::new();
        for offset in [0, 12, 16, 20, 28, 32, u32::MAX - 3] {
            if offset > 32 && matches!(mode, 1 | 2) {
                continue;
            }
            let mut v = Variant { name: format!("mode={mode} voffset={offset:#x}"), ..Variant::plain() };
            for lane in 0..64 {
                let idx = if lane == 63 && mode < 2 { u32::MAX } else { lane as u32 };
                v.patches.extend([(lane, idx), (128 + lane, offset)]);
            }
            variants.push(v);
        }
        for (op, count) in [(0x0c, 1), (0x0d, 2), (0x0e, 4), (0x08, 1)] {
            for (records, offen) in [(32, false), (32, true), (0, true)] {
                let byte = op == 0x08;
                let imm = if byte { 3 } else { 0 };
                let label = format!("mode={mode} records={records} offen={offen} op={op:#x}");
                let base = OUT_BASE + k.slots.len() as u32 * ARRAY_BYTES;
                for i in 0..3 {
                    k.slots.push(format!("guarded stores {label} region {i}"));
                }
                buffer_view(&mut k.a, base + 16, 16, records, mode);
                for i in 0..count {
                    k.a.lit(vop2(V_XOR_B32, V_A + i, LITERAL, V_VAL), rng.next_u32());
                }
                k.a.push2(indexed(op + 16, V_A, 20, offen, imm, false));
                buffer_view(&mut k.a, 1024, 16, records, mode);
                k.a.push2(indexed(op, V_A, 20, offen, imm, false)).wait();
                for i in 0..count {
                    k.store(V_A + i, format!("{label} component {i}"));
                }
            }
        }
        let must = vec!["buffer_load_dwordx2", "buffer_load_dwordx4", "buffer_store_dwordx2", "buffer_store_dwordx4", "buffer_load_ubyte", "buffer_store_byte"];
        super::oracle::check(&k.kernel("indexed_strided_buffers", 64, 0, variants, must));
    }
}

const ATOMICS: [(u32, &str); 11] = [
    (0x30, "buffer_atomic_swap"), (0x31, "buffer_atomic_cmpswap"), (0x32, "buffer_atomic_add"), (0x33, "buffer_atomic_sub"),
    (0x35, "buffer_atomic_smin"), (0x36, "buffer_atomic_umin"), (0x37, "buffer_atomic_smax"), (0x38, "buffer_atomic_umax"),
    (0x39, "buffer_atomic_and"), (0x3a, "buffer_atomic_or"), (0x3b, "buffer_atomic_xor"),
];

#[test]
fn oracle_buffer_atomics_partial_and_divergent() {
    let (_guard, mut rng) = SeedGuard::start("buffer_atomics", 9);
    for threads in [1, 17, 31, 32, 33, 40, 63, 64] {
        let mut k = K::new();
        let mut variants = Vec::new();
        for mask in [u64::MAX, 0xffff_ffff, 0xffff_ffff_0000_0000, 0x8081_4444_8aaa_1111] {
            variants.push(Variant { name: format!("threads={threads} mask={mask:#018x}"), user: [mask as u32, (mask >> 32) as u32, 0, 0], patches: vec![] });
        }
        for (op, name) in ATOMICS {
            for glc in [false, true] {
                let base = OUT_BASE + k.slots.len() as u32 * ARRAY_BYTES;
                k.slots.push(format!("{name} glc={glc} memory"));
                let seed = rng.next_u32();
                for lane in 0..64 {
                    let init = seed.wrapping_add((lane as u32).wrapping_mul(0x8912_3457));
                    for v in &mut variants {
                        v.patches.push((base as usize / 4 + 1 + lane, init));
                    }
                }
                buffer_view(&mut k.a, base + 4, 4, 51, 0);
                k.a.lit(vop2(V_XOR_B32, V_A, LITERAL, V_VAL), rng.next_u32());
                if op == 0x31 {
                    k.a.lit(vop2(V_ADD_NC_U32, V_ADDR, LITERAL, V_TID4), base + 4);
                    k.a.push2(global(GLOBAL_LOAD_DWORD, V_B, V_ADDR, UAV, 0)).wait();
                    k.a.push(vop2(V_AND_B32, V_C, int(1), 0));
                    k.a.push(vop2(V_XOR_B32, V_B, v(V_C), V_B));
                }
                k.a.push(sop1(S_AND_SAVEEXEC_B64, S_MASK, 0));
                k.a.push2(indexed(op, V_A, 0, false, 0, glc)).wait();
                k.a.push(sop1(S_MOV_B64, EXEC_LO, S_MASK));
                k.store(V_A, format!("{name} glc={glc} vdata"));
                if op == 0x31 {
                    k.store(V_B, "cmpswap compare unchanged");
                }
            }
        }
        super::oracle::check(&k.kernel("buffer_atomics", threads, 0, variants, ATOMICS.map(|(_, name)| name).to_vec()));
    }
}

const FORMATS: [(u32, u32); 13] = [
    (50, 4), (56, 4), (57, 4), (71, 4),
    (20, 1), (21, 1), (22, 1), (62, 2), (63, 2), (64, 2), (75, 4), (76, 4), (77, 4),
];

fn mtbuf_half_expect(h: u16) -> Float32Expect {
    if !is_nan16(h) {
        return Float32Expect::exact((f16_to_f64(h) as f32).to_bits());
    }
    let bits = (u32::from(h & 0x8000) << 16) | 0x7f80_0000 | (u32::from(h & 0x03ff) << 13);
    let mut expect = Float32Expect::exact(bits);
    if h & 0x0200 == 0 {
        expect.allowed_bits.push(bits | 0x0040_0000);
    }
    expect
}

#[test]
fn oracle_mtbuf_formats() {
    const RECORDS: usize = 47;
    let mut k = K::new();
    let mut v = Variant::plain();
    let mut policies = Vec::new();
    let edge = [
        0x0000_0000, 0x8000_0000, 0xff80_0000, 0x7f80_0000, 0x7fc0_0000, 0x7e00_fc00, 0x7c00_0001,
        0x8081_7fff, 0x3c00_bc00, 0x3fff_ffff, 0x4000_0000, 0xffff_ffff, 0xfc01_7c01,
    ];
    let input = |lane: usize, word: usize| edge[(lane + word) % edge.len()];
    for lane in 0..STRIDE {
        for i in 0..4 {
            v.patches.push((lane * 4 + i, input(lane, i)));
        }
    }
    for (format, channels) in FORMATS {
        for count in [channels, 4].into_iter().take(if channels == 4 { 1 } else { 2 }) {
            buffer_view(&mut k.a, 0, 16, RECORDS as u32, 0);
            k.a.push2(mtbuf(format, count, false)).wait();
            for i in 0..count {
                k.store(V_A + i, format!("format={format} count={count} channel={i}"));
                policies.push(if format == 71 {
                    let mut lanes: Vec<_> = (0..RECORDS)
                        .map(|lane| mtbuf_half_expect(half_of(input(lane, i as usize / 2), i % 2 == 1)))
                        .collect();
                    lanes.resize(STRIDE, Float32Expect::exact(0));
                    SlotPolicy::Float32(lanes)
                } else {
                    SlotPolicy::Exact
                });
            }
        }
    }
    let must = vec!["tbuffer_load_format_x", "tbuffer_load_format_xy", "tbuffer_load_format_xyzw"];
    check_with_policy(&k.kernel("mtbuf_formats", STRIDE as u32, 0, vec![v], must), &[policies]);
}

#[test]
fn oracle_mtbuf_stores_are_refused() {
    for (format, count) in FORMATS {
        let mut k = K::new();
        buffer_view(&mut k.a, 0, 16, 47, 0);
        for i in 0..count {
            k.a.push(vop1(V_MOV_B32, V_A + i, v(V_VAL)));
        }
        k.a.push2(mtbuf(format, count, true));
        let why = match count { 1 => "tbuffer_store_format_x", 2 => "tbuffer_store_format_xy", _ => "tbuffer_store_format_xyzw" };
        let kernel = k.kernel("mtbuf_store", 64, 0, vec![Variant::plain()], vec![why]);
        check_with_refusals(&kernel, &super::refused_on_both(why));
    }
}

type Arrays = [[u32; LANES]; ARRAYS];

struct Plan {
    kernel: Kernel,
    policies: Vec<Vec<SlotPolicy>>,
}

fn exact_plan(kernel: Kernel) -> Plan {
    let policies = kernel.variants.iter().map(|_| vec![SlotPolicy::Exact; kernel.slots.len()]).collect();
    Plan { kernel, policies }
}

fn variant(name: &str, user: [u32; 4], arrays: &Arrays) -> Variant {
    let patches = arrays.iter().enumerate().flat_map(|(a, words)| words.iter().enumerate().map(move |(i, &x)| (a * LANES + i, x))).collect();
    Variant { name: name.into(), user, patches }
}

fn fill(rng: &mut SplitMix64, edge_pct: u32, edges: &[u32], mut other: impl FnMut(&mut SplitMix64) -> u32) -> [u32; LANES] {
    let mut out = [0u32; LANES];
    for slot in out.iter_mut() {
        *slot = if rng.chance(edge_pct) { rng.pick(edges) } else { other(rng) };
    }
    out
}

fn canary(tid: usize) -> u32 {
    CANARY_BASE ^ (tid as u32).wrapping_mul(0x0101_0101)
}

fn active(exec: Option<u64>, tid: usize) -> bool {
    exec.is_none_or(|m| m >> (tid & 63) & 1 == 1)
}

fn quad_mask(rng: &mut SplitMix64) -> u64 {
    (0..16u32).fold(0, |m, q| if rng.chance(45) { m | (0xfu64 << (q * 4)) } else { m })
}

fn rand_exec(rng: &mut SplitMix64) -> u64 {
    let m = match rng.below(6) {
        0 => rng.pick(&EDGE_EXEC),
        1 => rng.next_u64() & 0xffff_ffff_0000_0000,
        2 => rng.next_u64() & 0x0000_0000_ffff_ffff,
        3 => quad_mask(rng),
        _ => rng.next_u64(),
    };
    if m == 0 { 1u64 << rng.below(64) } else { m }
}

fn partial_or_full(rng: &mut SplitMix64) -> Option<u64> {
    rng.chance(50).then(|| rand_exec(rng))
}

fn kernel_start() -> K {
    let mut k = K::new();
    k.a.v_mov_lit(61, 0x0001_0101);
    k.a.push(vop2(V_LSHLREV_B32, 62, int(24), 0));
    k.a.push2(vop3(V3_MAD_U32_U24, 63, v(0), v(61), v(62)));
    k.a.lit(vop2(V_XOR_B32, V_CANARY, LITERAL, 63), CANARY_BASE);
    k
}

fn load_array(k: &mut K, dst: u32, array: usize, rot: u32) {
    k.a.lit(vop2(V_ADD_NC_U32, V_ADDR, LITERAL, 0), rot);
    k.a.lit(vop2(V_AND_B32, V_ADDR, LITERAL, V_ADDR), (LANES - 1) as u32);
    k.a.push(vop2(V_LSHLREV_B32, V_ADDR, int(2), V_ADDR));
    if array != 0 {
        k.a.lit(vop2(V_ADD_NC_U32, V_ADDR, LITERAL, V_ADDR), array as u32 * ARRAY_BYTES);
    }
    k.a.push2(global(GLOBAL_LOAD_DWORD, dst, V_ADDR, UAV, 0));
}

fn enter(k: &mut K, exec: Option<u64>) {
    if let Some(m) = exec {
        k.a.exec_split(m);
    }
}

fn leave(k: &mut K, exec: Option<u64>) {
    if exec.is_some() {
        k.full_exec();
    }
}

fn preload(k: &mut K, dst: u32) {
    k.a.push(vop1(V_MOV_B32, dst, v(V_CANARY)));
}

fn mask_bit(k: &mut K, dst: u32, mask_sgpr: u32) {
    k.a.push2(vop3(V3_CNDMASK_B32, dst, int(0), int(1), mask_sgpr));
}

fn exec_tag(exec: Option<u64>) -> String {
    exec.map_or_else(|| "full".into(), |m| format!("exec {m:#018x}"))
}

fn u32_word(rng: &mut SplitMix64) -> u32 {
    match rng.below(6) {
        0 => u32::MAX - rng.below(4),
        1 => rng.below(4),
        _ => rng.next_u32(),
    }
}

fn near32(x: u32, rng: &mut SplitMix64) -> u32 {
    match rng.below(4) {
        0 => x ^ 0x8000_0000,
        1 => x.wrapping_add(1),
        2 => x.wrapping_sub(1),
        _ => x ^ (1 << rng.below(23)),
    }
}

fn f32_word(rng: &mut SplitMix64) -> u32 {
    let sign = rng.next_u32() & 0x8000_0000;
    match rng.below(8) {
        0 => rng.next_u32(),
        1 => sign | (rng.next_u32() & 0x007f_ffff),
        _ => sign | ((100 + rng.below(56)) << 23) | (rng.next_u32() & 0x007f_ffff),
    }
}

fn class_mask_word(rng: &mut SplitMix64) -> u32 {
    match rng.below(4) {
        0 => 0x3ff,
        1 => 1 << rng.below(10),
        2 => (1 << rng.below(10)) | (1 << rng.below(10)),
        _ => rng.next_u32() & 0x3ff,
    }
}

fn f16_half(rng: &mut SplitMix64, edge_pct: u32) -> u16 {
    if rng.chance(edge_pct) {
        return rng.pick(&EDGE_F16);
    }
    match rng.below(4) {
        0 => rng.next_u32() as u16,
        _ => {
            let sign = (rng.next_u32() & 0x8000) as u16;
            sign | (((8 + rng.below(16)) << 10) as u16) | ((rng.next_u32() & 0x3ff) as u16)
        }
    }
}

fn f16_pack(lo: u16, hi: u16) -> u32 {
    u32::from(lo) | (u32::from(hi) << 16)
}

fn f32_arrays(rng: &mut SplitMix64, edge_pct: u32) -> Arrays {
    let mut arrays = [[0u32; LANES]; ARRAYS];
    arrays[0] = fill(rng, edge_pct, &EDGE_F32, f32_word);
    let base = arrays[0];
    for i in 0..LANES {
        arrays[1][i] = if rng.chance(edge_pct) {
            rng.pick(&EDGE_F32)
        } else if rng.chance(30) {
            near32(base[i], rng)
        } else {
            f32_word(rng)
        };
    }
    arrays[2] = fill(rng, edge_pct, &EDGE_F32, f32_word);
    arrays[3] = fill(rng, 0, &[], class_mask_word);
    arrays[4] = fill(rng, edge_pct, &EDGE_F32, f32_word);
    arrays
}

fn u32_arrays(rng: &mut SplitMix64, edge_pct: u32) -> Arrays {
    let mut arrays = [[0u32; LANES]; ARRAYS];
    for a in arrays.iter_mut() {
        *a = fill(rng, edge_pct, &EDGE_U32, u32_word);
    }
    arrays
}

fn is_nan32(x: u32) -> bool {
    x & 0x7f80_0000 == 0x7f80_0000 && x & 0x007f_ffff != 0
}

fn is_sub32(x: u32) -> bool {
    x & 0x7f80_0000 == 0 && x & 0x007f_ffff != 0
}

#[derive(Default)]
struct Bits32 {
    bits: Vec<u32>,
    nan: bool,
}

impl Bits32 {
    fn float(&mut self, x: u32) {
        if is_nan32(x) {
            self.nan = true;
        } else {
            self.raw(x);
        }
    }

    fn raw(&mut self, x: u32) {
        if !self.bits.contains(&x) {
            self.bits.push(x);
        }
    }

    fn expect(self) -> Float32Expect {
        Float32Expect { allowed_bits: self.bits, allow_nan: self.nan }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum F32Op {
    Add,
    Sub,
    Mul,
    Fma,
    Min,
    Max,
    Med3,
    Trunc,
    Floor,
    Ceil,
    RndNe,
    CvtI32,
    CvtU32,
    Class,
    CmpLt,
    CmpEq,
    CmpLe,
    CmpGt,
    CmpO,
    CmpU,
}

const F32_OPS: [F32Op; 20] = [
    F32Op::Add,
    F32Op::Sub,
    F32Op::Mul,
    F32Op::Fma,
    F32Op::Min,
    F32Op::Max,
    F32Op::Med3,
    F32Op::Trunc,
    F32Op::Floor,
    F32Op::Ceil,
    F32Op::RndNe,
    F32Op::CvtI32,
    F32Op::CvtU32,
    F32Op::Class,
    F32Op::CmpLt,
    F32Op::CmpEq,
    F32Op::CmpLe,
    F32Op::CmpGt,
    F32Op::CmpO,
    F32Op::CmpU,
];

impl F32Op {
    fn arity(self) -> usize {
        match self {
            F32Op::Trunc | F32Op::Floor | F32Op::Ceil | F32Op::RndNe | F32Op::CvtI32 | F32Op::CvtU32 => 1,
            F32Op::Fma | F32Op::Med3 => 3,
            _ => 2,
        }
    }

    fn float_result(self) -> bool {
        matches!(self, F32Op::Add | F32Op::Sub | F32Op::Mul | F32Op::Fma | F32Op::Min | F32Op::Max | F32Op::Med3 | F32Op::Trunc | F32Op::Floor | F32Op::Ceil | F32Op::RndNe)
    }

    fn mod_sources(self) -> u32 {
        if self == F32Op::Class { 1 } else { (1 << self.arity()) - 1 }
    }

    fn source_array(self, operand: usize) -> usize {
        if self == F32Op::Class && operand == 1 { 3 } else { operand }
    }
}

fn class_bit(x: u32) -> u32 {
    let neg_sign = x >> 31 == 1;
    let (e, f) = ((x >> 23) & 0xff, x & 0x007f_ffff);
    let bit = match (e, f) {
        (0xff, 0) => if neg_sign { 2 } else { 9 },
        (0xff, _) => if f >> 22 & 1 == 1 { 1 } else { 0 },
        (0, 0) => if neg_sign { 5 } else { 6 },
        (0, _) => if neg_sign { 4 } else { 7 },
        _ => if neg_sign { 3 } else { 8 },
    };
    1 << bit
}

fn minmax32(x: u32, y: u32, max: bool) -> Vec<u32> {
    match (is_nan32(x), is_nan32(y)) {
        (true, true) => vec![QNAN32],
        (true, false) => vec![y, QNAN32],
        (false, true) => vec![x, QNAN32],
        _ => {
            let (fx, fy) = (f32::from_bits(x), f32::from_bits(y));
            if fx == fy {
                if x == y { vec![x] } else { vec![x, y] }
            } else if (fx < fy) == max {
                vec![y]
            } else {
                vec![x]
            }
        }
    }
}

fn med3_32(x: u32, y: u32, z: u32) -> Vec<u32> {
    let all = [x, y, z];
    if all.iter().any(|&b| is_nan32(b)) {
        let mut out: Vec<u32> = minmax32(x, y, false).into_iter().flat_map(|m| minmax32(m, z, false)).collect();
        out.sort_unstable();
        out.dedup();
        return out;
    }
    let mut sorted = all.map(f32::from_bits);
    sorted.sort_by(|p, q| p.partial_cmp(q).expect("non-NaN"));
    if sorted[1] == 0.0 { vec![0, 0x8000_0000] } else { vec![sorted[1].to_bits()] }
}

fn f32_core(op: F32Op, x: u32, y: u32, z: u32) -> Vec<u32> {
    let (fx, fy, fz) = (f32::from_bits(x), f32::from_bits(y), f32::from_bits(z));
    let one = |r: f32| vec![r.to_bits()];
    let flag = |b: bool| vec![u32::from(b)];
    match op {
        F32Op::Add => one(fx + fy),
        F32Op::Sub => one(fx - fy),
        F32Op::Mul => one(fx * fy),
        F32Op::Fma => one(fx.mul_add(fy, fz)),
        F32Op::Min => minmax32(x, y, false),
        F32Op::Max => minmax32(x, y, true),
        F32Op::Med3 => med3_32(x, y, z),
        F32Op::Trunc => one(fx.trunc()),
        F32Op::Floor => one(fx.floor()),
        F32Op::Ceil => one(fx.ceil()),
        F32Op::RndNe => one(fx.round_ties_even()),
        F32Op::CvtI32 => vec![(fx as i32) as u32],
        F32Op::CvtU32 => vec![fx as u32],
        F32Op::Class => flag(class_bit(x) & y != 0),
        F32Op::CmpLt => flag(fx < fy),
        F32Op::CmpEq => flag(fx == fy),
        F32Op::CmpLe => flag(fx <= fy),
        F32Op::CmpGt => flag(fx > fy),
        F32Op::CmpO => flag(!fx.is_nan() && !fy.is_nan()),
        F32Op::CmpU => flag(fx.is_nan() || fy.is_nan()),
    }
}

fn flush32(vals: Vec<u32>) -> Vec<u32> {
    vals.into_iter().flat_map(|x| if is_sub32(x) { vec![x & 0x8000_0000, 0] } else { vec![x] }).collect()
}

fn omod32(vals: Vec<u32>, omod: u32) -> Vec<u32> {
    let scale = [1.0f64, 2.0, 4.0, 0.5][(omod & 3) as usize];
    if scale == 1.0 {
        return vals;
    }
    vals.into_iter()
        .flat_map(|x| {
            if is_nan32(x) || x & 0x7fff_ffff == 0x7f80_0000 {
                return vec![x];
            }
            let exact = f64::from(f32::from_bits(x)) * scale;
            let near = exact as f32;
            let mut out = vec![near.to_bits()];
            if f64::from(near) != exact {
                out.push(if f64::from(near).abs() > exact.abs() { near.to_bits() - 1 } else { near.to_bits() });
            }
            if out.iter().any(|&b| b & 0x7fff_ffff == 0) {
                out.retain(|&b| b & 0x7fff_ffff != 0);
                out.extend([0x0000_0000, 0x8000_0000]);
            }
            out
        })
        .collect()
}

fn clamp32(vals: Vec<u32>) -> Vec<u32> {
    vals.into_iter()
        .flat_map(|x| {
            if is_nan32(x) {
                return vec![0];
            }
            let f = f32::from_bits(x);
            if x == 0x8000_0000 {
                vec![0, 0x8000_0000]
            } else if f < 0.0 {
                vec![0]
            } else if f > 1.0 {
                vec![0x3f80_0000]
            } else {
                vec![x]
            }
        })
        .collect()
}

fn f32_finish(raw: Vec<u32>, flush_out: bool, omod: u32, clamp: bool) -> Vec<u32> {
    let chain = |vals: Vec<u32>, early: bool| {
        let vals = if early { flush32(vals) } else { vals };
        let vals = omod32(vals, omod);
        let vals = if clamp { clamp32(vals) } else { vals };
        if flush_out { flush32(vals) } else { vals }
    };
    let mut out = chain(raw.clone(), false);
    if flush_out && omod != 0 {
        out.extend(chain(raw, true));
    }
    out
}

fn apply_src_mods(x: u32, abs: bool, negate: bool) -> u32 {
    let x = if abs { x & 0x7fff_ffff } else { x };
    if negate { x ^ 0x8000_0000 } else { x }
}

#[allow(clippy::too_many_arguments)]
pub fn f32_legal_expect(op: F32Op, a: u32, b: u32, c: u32, absm: u32, negm: u32, omod: u32, clamp: bool) -> Float32Expect {
    let mut set = Bits32::default();
    for flush_in in [false, true] {
        for flush_out in [false, true] {
            let sources: Vec<Vec<u32>> = [a, b, c]
                .iter()
                .enumerate()
                .map(|(i, &x)| {
                    if op == F32Op::Class && i == 1 {
                        return vec![x];
                    }
                    let x = apply_src_mods(x, absm >> i & 1 == 1, negm >> i & 1 == 1);
                    if flush_in && is_sub32(x) { vec![x & 0x8000_0000, 0] } else { vec![x] }
                })
                .collect();
            for &x in &sources[0] {
                for &y in &sources[1] {
                    for &z in &sources[2] {
                        let raw = f32_core(op, x, y, z);
                        if op.float_result() {
                            f32_finish(raw, flush_out, omod, clamp).into_iter().for_each(|r| set.float(r));
                        } else {
                            raw.into_iter().for_each(|r| set.raw(r));
                        }
                    }
                }
            }
        }
    }
    set.expect()
}

pub fn f16_to_f64(h: u16) -> f64 {
    let sign = if h >> 15 == 1 { -1.0 } else { 1.0 };
    let e = i32::from((h >> 10) & 0x1f);
    let f = f64::from(h & 0x3ff);
    match e {
        0 => sign * f * 2f64.powi(-24),
        31 if h & 0x3ff == 0 => sign * f64::INFINITY,
        31 => f64::NAN,
        _ => sign * (1024.0 + f) * 2f64.powi(e - 25),
    }
}

fn round_to_f16(sign_neg: bool, mant: u128, exp: i32) -> u16 {
    let sign = u16::from(sign_neg) << 15;
    if mant == 0 {
        return sign;
    }
    let top = 127 - mant.leading_zeros() as i32;
    let unit = (top + exp - 10).max(-24);
    let shift = unit - exp;
    let mut q = if shift <= 0 {
        mant << (-shift)
    } else if shift >= 128 {
        0
    } else {
        let (q, rem) = (mant >> shift, mant & ((1u128 << shift) - 1));
        let half = 1u128 << (shift - 1);
        q + u128::from(rem > half || (rem == half && q & 1 == 1))
    };
    if q == 0 {
        return sign;
    }
    let mut unit = unit;
    if q >= 2048 {
        q >>= 1;
        unit += 1;
    }
    if q < 1024 {
        return sign | q as u16;
    }
    let biased = unit + 25;
    if biased >= 31 {
        return sign | 0x7c00;
    }
    sign | ((biased as u16) << 10) | (q as u16 & 0x3ff)
}

pub fn f64_to_f16_rne(x: f64) -> u16 {
    let bits = x.to_bits();
    let sign_neg = bits >> 63 == 1;
    let e = ((bits >> 52) & 0x7ff) as i32;
    let f = bits & ((1u64 << 52) - 1);
    if e == 0x7ff {
        return (u16::from(sign_neg) << 15) | if f == 0 { 0x7c00 } else { 0x7e00 };
    }
    let (mant, exp) = if e == 0 { (f, -1074) } else { (f | (1u64 << 52), e - 1075) };
    round_to_f16(sign_neg, u128::from(mant), exp)
}

fn f16_parts(h: u16) -> (bool, u128, i32) {
    let e = i32::from((h >> 10) & 0x1f);
    let f = u128::from(h & 0x3ff);
    if e == 0 { (h >> 15 == 1, f, -24) } else { (h >> 15 == 1, 1024 | f, e - 25) }
}

fn f16_fma_exact(a: u16, b: u16, c: u16) -> u16 {
    let special = |h: u16| h & 0x7c00 == 0x7c00;
    if special(a) || special(b) || special(c) {
        return f64_to_f16_rne(f16_to_f64(a) * f16_to_f64(b) + f16_to_f64(c));
    }
    let ((na, ma, ea), (nb, mb, eb), (nc, mc, ec)) = (f16_parts(a), f16_parts(b), f16_parts(c));
    let (pn, pm, pe) = (na != nb, ma * mb, ea + eb);
    match (pm == 0, mc == 0) {
        (true, true) => u16::from(pn && nc) << 15,
        (true, false) => round_to_f16(nc, mc, ec),
        (false, true) => round_to_f16(pn, pm, pe),
        (false, false) => {
            let e = pe.min(ec);
            let sp = (pm << (pe - e)) as i128 * if pn { -1 } else { 1 };
            let sc = (mc << (ec - e)) as i128 * if nc { -1 } else { 1 };
            let sum = sp + sc;
            if sum == 0 { 0 } else { round_to_f16(sum < 0, sum.unsigned_abs(), e) }
        }
    }
}

fn is_nan16(h: u16) -> bool {
    h & 0x7c00 == 0x7c00 && h & 0x03ff != 0
}

fn is_inf16(h: u16) -> bool {
    h & 0x7fff == 0x7c00
}

fn is_zero16(h: u16) -> bool {
    h & 0x7fff == 0
}

fn is_sub16(h: u16) -> bool {
    h & 0x7c00 == 0 && h & 0x03ff != 0
}

fn is_snan16(h: u16) -> bool {
    is_nan16(h) && h & 0x0200 == 0
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RdnaF16Mode {
    pub ieee: bool,
    pub dx10_clamp: bool,
}

pub const RDNA2_DX10_MODES: [RdnaF16Mode; 2] = [
    RdnaF16Mode { ieee: false, dx10_clamp: true },
    RdnaF16Mode { ieee: true, dx10_clamp: true },
];

fn f16_nan_in_mode(h: u16, mode: RdnaF16Mode, clamp: bool) -> u16 {
    let q = if mode.ieee { h | 0x0200 } else { h };
    if clamp && mode.dx10_clamp { 0x0000 } else { q }
}

fn f16_arith_nan_or_invalid(op: F16Op, x: u16, y: u16, z: u16, clamp: bool, mode: RdnaF16Mode) -> Option<u16> {
    let pick_nan = |h: u16| Some(f16_nan_in_mode(h, mode, clamp));
    let invalid_nan = || Some(if clamp && mode.dx10_clamp { 0x0000 } else { 0xfe00 });
    match op {
        F16Op::Add => {
            if is_nan16(x) {
                pick_nan(x)
            } else if is_nan16(y) {
                pick_nan(y)
            } else if is_inf16(x) && is_inf16(y) && ((x ^ y) & 0x8000) != 0 {
                invalid_nan()
            } else {
                None
            }
        }
        F16Op::Sub => {
            let ny = y ^ 0x8000;
            if is_nan16(x) {
                pick_nan(x)
            } else if is_nan16(ny) {
                pick_nan(ny)
            } else if is_inf16(x) && is_inf16(ny) && ((x ^ ny) & 0x8000) != 0 {
                invalid_nan()
            } else {
                None
            }
        }
        F16Op::Mul => {
            if is_nan16(x) {
                pick_nan(x)
            } else if is_nan16(y) {
                pick_nan(y)
            } else if (is_zero16(x) && is_inf16(y)) || (is_inf16(x) && is_zero16(y)) {
                invalid_nan()
            } else {
                None
            }
        }
        F16Op::Fma => {
            let mul_inv = (is_zero16(x) && is_inf16(y)) || (is_inf16(x) && is_zero16(y));
            let prod_inf = (is_inf16(x) || is_inf16(y)) && !is_zero16(x) && !is_zero16(y);
            let prod_neg = ((x ^ y) & 0x8000) != 0;
            let add_inv = prod_inf && is_inf16(z) && (prod_neg != (z & 0x8000 != 0));
            if is_nan16(x) {
                pick_nan(x)
            } else if is_nan16(y) {
                pick_nan(y)
            } else if mul_inv {
                invalid_nan()
            } else if is_nan16(z) {
                pick_nan(z)
            } else if add_inv {
                invalid_nan()
            } else {
                None
            }
        }
        F16Op::Min | F16Op::Max | F16Op::CvtF16F32 | F16Op::CvtF32F16 => None,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum F16Op {
    CvtF16F32,
    CvtF32F16,
    Add,
    Sub,
    Mul,
    Fma,
    Min,
    Max,
}

const F16_OPS: [F16Op; 8] = [F16Op::CvtF16F32, F16Op::CvtF32F16, F16Op::Add, F16Op::Sub, F16Op::Mul, F16Op::Fma, F16Op::Min, F16Op::Max];

impl F16Op {
    fn arity(self) -> usize {
        match self {
            F16Op::CvtF16F32 | F16Op::CvtF32F16 => 1,
            F16Op::Fma => 3,
            _ => 2,
        }
    }

    fn opcode(self) -> u32 {
        match self {
            F16Op::CvtF16F32 => V3_CVT_F16_F32,
            F16Op::CvtF32F16 => V3_CVT_F32_F16,
            F16Op::Add => V3_ADD_F16,
            F16Op::Sub => V3_SUB_F16,
            F16Op::Mul => V3_MUL_F16,
            F16Op::Fma => V3_FMA_F16,
            F16Op::Min => V3_MIN_F16,
            F16Op::Max => V3_MAX_F16,
        }
    }

    fn source_array(self) -> usize {
        if self == F16Op::CvtF16F32 { 3 } else { 0 }
    }
}

fn f16_core(op: F16Op, x: u16, y: u16, z: u16) -> Vec<u16> {
    match op {
        F16Op::Add => vec![f16_fma_exact(x, 0x3c00, y)],
        F16Op::Sub => vec![f16_fma_exact(x, 0x3c00, y ^ 0x8000)],
        F16Op::Mul => vec![f16_fma_exact(x, y, 0x8000)],
        F16Op::Fma => vec![f16_fma_exact(x, y, z)],
        F16Op::Min | F16Op::Max => {
            debug_assert!(!is_nan16(x) && !is_nan16(y), "NaN min/max must be resolved before f16_core");
            let (fx, fy) = (f16_to_f64(x), f16_to_f64(y));
            if fx == fy {
                if x == y { vec![x] } else { vec![x, y] }
            } else if (fx < fy) == (op == F16Op::Max) {
                vec![y]
            } else {
                vec![x]
            }
        }
        F16Op::CvtF16F32 | F16Op::CvtF32F16 => unreachable!("converts are expanded by their callers"),
    }
}

fn flush16(vals: Vec<u16>) -> Vec<u16> {
    vals.into_iter().flat_map(|x| if is_sub16(x) { vec![x & 0x8000, 0] } else { vec![x] }).collect()
}

fn clamp16(vals: Vec<u16>, dx10_clamp: bool) -> Vec<u16> {
    vals.into_iter()
        .flat_map(|x| {
            if is_nan16(x) {
                return vec![if dx10_clamp { 0 } else { x }];
            }
            if x == 0x8000 {
                vec![0, 0x8000]
            } else if x >> 15 == 1 {
                vec![0]
            } else if f16_to_f64(x) > 1.0 {
                vec![0x3c00]
            } else {
                vec![x]
            }
        })
        .collect()
}

/// RDNA2 ignores OMOD while the result's output denormals are on, and MODE keeps them on for f16 at entry, so no f16 result is scaled.
fn f16_finish(raw: Vec<u16>, flush_out: bool, clamp: bool, dx10_clamp: bool) -> Vec<u16> {
    let vals = if clamp { clamp16(raw, dx10_clamp) } else { raw };
    if flush_out { flush16(vals) } else { vals }
}

fn f16_exact_f64(op: F16Op, x: u16, y: u16, z: u16) -> Option<f64> {
    match op {
        F16Op::Add => Some(f16_to_f64(x) + f16_to_f64(y)),
        F16Op::Sub => Some(f16_to_f64(x) - f16_to_f64(y)),
        F16Op::Mul => Some(f16_to_f64(x) * f16_to_f64(y)),
        F16Op::Fma => Some(f16_to_f64(x).mul_add(f16_to_f64(y), f16_to_f64(z))),
        F16Op::Min | F16Op::Max | F16Op::CvtF16F32 | F16Op::CvtF32F16 => None,
    }
}

fn half_of(word: u32, hi: bool) -> u16 {
    if hi { (word >> 16) as u16 } else { word as u16 }
}

fn apply_half_mods(x: u16, abs: bool, negate: bool) -> u16 {
    let x = if abs { x & 0x7fff } else { x };
    if negate { x ^ 0x8000 } else { x }
}

#[allow(clippy::too_many_arguments)]
pub fn f16_legal_expect_modes(op: F16Op, a32: u32, b32: u32, c32: u32, prior32: u32, absm: u32, negm: u32, opsel: u32, clamp: bool, modes: &[RdnaF16Mode]) -> Float16Expect {
    assert!(!matches!(op, F16Op::CvtF32F16), "v_cvt_f32_f16 writes a full f32; use cvt_f32_f16_expect");
    assert!(!modes.is_empty(), "f16_legal_expect_modes requires at least one RDNA2 mode");
    let hi_dst = (opsel >> 3) & 1 != 0;
    let prior_untouched = half_of(prior32, !hi_dst);
    let mut bits: Vec<u16> = Vec::new();
    let mut take = |h: u16| {
        if !bits.contains(&h) {
            bits.push(h);
        }
    };
    for &mode in modes {
        for flush_in in [false, true] {
            for flush_out in [false, true] {
                if op == F16Op::CvtF16F32 {
                    let x = apply_src_mods(a32, absm & 1 == 1, negm & 1 == 1);
                    if is_nan32(x) {
                        let trunc = (((x >> 16) & 0x8000) | 0x7e00 | ((x >> 13) & 0x01ff)) as u16;
                        take(if clamp && mode.dx10_clamp { 0x0000 } else { trunc });
                        continue;
                    }
                    let xs = if flush_in && is_sub32(x) { vec![x & 0x8000_0000, 0] } else { vec![x] };
                    for x in xs {
                        let exact = f64::from(f32::from_bits(x));
                        for h in f16_finish(vec![f64_to_f16_rne(exact)], flush_out, clamp, mode.dx10_clamp) {
                            debug_assert!(!is_nan16(h), "non-NaN cvt_f16_f32 produced NaN {h:#06x}");
                            take(h);
                        }
                    }
                    continue;
                }
                let sources: Vec<Vec<u16>> = [a32, b32, c32]
                    .iter()
                    .enumerate()
                    .map(|(i, &w)| {
                        let x = apply_half_mods(half_of(w, opsel >> i & 1 == 1), absm >> i & 1 == 1, negm >> i & 1 == 1);
                        if flush_in && is_sub16(x) { vec![x & 0x8000, 0] } else { vec![x] }
                    })
                    .collect();
                for &x in &sources[0] {
                    for &y in &sources[1] {
                        for &z in &sources[2] {
                            if matches!(op, F16Op::Min | F16Op::Max) {
                                if mode.ieee && (is_snan16(x) || is_snan16(y)) {
                                    let snan = if is_snan16(x) { x } else { y };
                                    take(f16_nan_in_mode(snan, mode, clamp));
                                    continue;
                                }
                                match (is_nan16(x), is_nan16(y)) {
                                    (true, true) => take(f16_nan_in_mode(x, mode, clamp)),
                                    (true, false) | (false, true) => {
                                        let num_h = if is_nan16(x) { y } else { x };
                                        for h in f16_finish(vec![num_h], flush_out, clamp, mode.dx10_clamp) {
                                            debug_assert!(!is_nan16(h), "non-NaN min/max selection produced NaN {h:#06x}");
                                            take(h);
                                        }
                                    }
                                    (false, false) => {
                                        for h in f16_finish(f16_core(op, x, y, z), flush_out, clamp, mode.dx10_clamp) {
                                            debug_assert!(!is_nan16(h), "non-NaN min/max produced NaN {h:#06x}");
                                            take(h);
                                        }
                                    }
                                }
                                continue;
                            }
                            if let Some(nan_or_inv) = f16_arith_nan_or_invalid(op, x, y, z, clamp, mode) {
                                take(nan_or_inv);
                                continue;
                            }
                            if let Some(exact) = f16_exact_f64(op, x, y, z) {
                                for h in f16_finish(vec![f64_to_f16_rne(exact)], flush_out, clamp, mode.dx10_clamp) {
                                    debug_assert!(!is_nan16(h), "non-NaN f16 op produced NaN {h:#06x}");
                                    take(h);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Float16Expect { hi_dst, prior_untouched, written: HalfExpect { allowed_bits: bits, alu_result: true } }
}

#[allow(clippy::too_many_arguments)]
pub fn f16_legal_expect_mode(op: F16Op, a32: u32, b32: u32, c32: u32, prior32: u32, absm: u32, negm: u32, opsel: u32, clamp: bool, mode: RdnaF16Mode) -> Float16Expect {
    f16_legal_expect_modes(op, a32, b32, c32, prior32, absm, negm, opsel, clamp, &[mode])
}

#[allow(clippy::too_many_arguments)]
pub fn f16_legal_expect(op: F16Op, a32: u32, b32: u32, c32: u32, prior32: u32, absm: u32, negm: u32, opsel: u32, clamp: bool) -> Float16Expect {
    f16_legal_expect_modes(op, a32, b32, c32, prior32, absm, negm, opsel, clamp, &RDNA2_DX10_MODES)
}

pub fn cvt_f32_f16_expect(a32: u32, absm: u32, negm: u32, opsel: u32) -> Float32Expect {
    let mut set = Bits32::default();
    for flush_in in [false, true] {
        let x = apply_half_mods(half_of(a32, opsel & 1 == 1), absm & 1 == 1, negm & 1 == 1);
        let xs = if flush_in && is_sub16(x) { vec![x & 0x8000, 0] } else { vec![x] };
        for x in xs {
            set.float((f16_to_f64(x) as f32).to_bits());
            if is_nan16(x) {
                set.nan = true;
            }
        }
    }
    set.expect()
}

fn double_rounding_triples() -> &'static [(u16, u16, u16)] {
    static TRIPLES: OnceLock<Vec<(u16, u16, u16)>> = OnceLock::new();
    TRIPLES.get_or_init(|| {
        let mut out = vec![(0x3e00, 0x3c01, 0x8001)];
        let mut values = Vec::new();
        for e in [0u16, 1, 2, 8, 13, 14, 15, 16, 17, 22, 30] {
            for m in [0u16, 1, 2, 0x155, 0x200, 0x2aa, 0x3fe, 0x3ff] {
                values.push((e << 10) | m);
            }
        }
        let tiny = [0x0001u16, 0x0002, 0x0003, 0x0004, 0x0008, 0x8001, 0x8002, 0x8003, 0x8004, 0x8008];
        'search: for &a in &values {
            for &b in &values {
                let product = f16_to_f64(a) as f32 * f16_to_f64(b) as f32;
                for &c in &tiny {
                    let naive = f64_to_f16_rne(f64::from(product + f16_to_f64(c) as f32));
                    if naive != f16_fma_exact(a, b, c) && !out.contains(&(a, b, c)) {
                        out.push((a, b, c));
                        if out.len() >= 24 {
                            break 'search;
                        }
                    }
                }
            }
        }
        out
    })
}

fn f16_arrays(rng: &mut SplitMix64, edge_pct: u32) -> Arrays {
    let mut arrays = [[0u32; LANES]; ARRAYS];
    for a in 0..3 {
        for i in 0..LANES {
            arrays[a][i] = f16_pack(f16_half(rng, edge_pct), f16_half(rng, edge_pct));
        }
    }
    for (i, &(a, b, c)) in double_rounding_triples().iter().enumerate() {
        arrays[0][i] = f16_pack(a, a);
        arrays[1][i] = f16_pack(b, b);
        arrays[2][i] = f16_pack(c, c);
    }
    arrays[3] = fill(rng, edge_pct, &EDGE_F32, f32_word);
    arrays
}

#[derive(Clone, Debug)]
struct Slot32 {
    op: F32Op,
    vop3: bool,
    rot: [u32; 3],
    absm: u32,
    negm: u32,
    omod: u32,
    clamp: bool,
    exec: Option<u64>,
}

enum Enc {
    Vop2(u32),
    Vop1(u32),
    Vopc(u32),
    Vop3(u32),
}

fn f32_enc(op: F32Op) -> Enc {
    match op {
        F32Op::Add => Enc::Vop2(V_ADD_F32),
        F32Op::Sub => Enc::Vop2(V_SUB_F32),
        F32Op::Mul => Enc::Vop2(V_MUL_F32),
        F32Op::Min => Enc::Vop2(V_MIN_F32),
        F32Op::Max => Enc::Vop2(V_MAX_F32),
        F32Op::Fma => Enc::Vop3(V3_FMA_F32),
        F32Op::Med3 => Enc::Vop3(V3_MED3_F32),
        F32Op::Trunc => Enc::Vop1(V_TRUNC_F32),
        F32Op::Floor => Enc::Vop1(V_FLOOR_F32),
        F32Op::Ceil => Enc::Vop1(V_CEIL_F32),
        F32Op::RndNe => Enc::Vop1(V_RNDNE_F32),
        F32Op::CvtI32 => Enc::Vop1(V_CVT_I32_F32),
        F32Op::CvtU32 => Enc::Vop1(V_CVT_U32_F32),
        F32Op::Class => Enc::Vopc(V_CMP_CLASS_F32),
        F32Op::CmpLt => Enc::Vopc(V_CMP_LT_F32),
        F32Op::CmpEq => Enc::Vopc(V_CMP_EQ_F32),
        F32Op::CmpLe => Enc::Vopc(V_CMP_LE_F32),
        F32Op::CmpGt => Enc::Vopc(V_CMP_GT_F32),
        F32Op::CmpO => Enc::Vopc(V_CMP_O_F32),
        F32Op::CmpU => Enc::Vopc(V_CMP_U_F32),
    }
}

fn f32_slots(rng: &mut SplitMix64) -> Vec<Slot32> {
    let mut out = Vec::new();
    for op in F32_OPS {
        let e32_only_vop3 = matches!(op, F32Op::Fma | F32Op::Med3);
        for form in 0..4 {
            let vop3 = e32_only_vop3 || form == 1 || form == 3;
            let used = op.mod_sources();
            let (mut absm, mut negm, mut omod, mut clamp) = (0, 0, 0, false);
            if vop3 {
                absm = if rng.chance(50) { rng.next_u32() & used } else { 0 };
                negm = if rng.chance(50) { rng.next_u32() & used } else { 0 };
                if op.float_result() && form >= 2 {
                    omod = rng.below(4);
                    clamp = rng.chance(60);
                }
            }
            let rot0 = rng.below(LANES as u32);
            let rot1 = if rng.chance(25) { rot0 } else { rng.below(LANES as u32) };
            let exec = if form >= 2 { partial_or_full(rng) } else { None };
            out.push(Slot32 { op, vop3, rot: [rot0, rot1, rng.below(LANES as u32)], absm, negm, omod, clamp, exec });
        }
    }
    out
}

fn f32_slot_name(s: &Slot32) -> String {
    let enc = if s.vop3 { "vop3" } else { "e32" };
    format!("f32 {:?} {enc} abs{:x} neg{:x} omod{} clamp{} rot{:?} {}", s.op, s.absm, s.negm, s.omod, u8::from(s.clamp), s.rot, exec_tag(s.exec))
}

fn emit_f32(k: &mut K, s: &Slot32) {
    let arity = s.op.arity();
    for i in 0..arity {
        load_array(k, V_A + i as u32, s.op.source_array(i), s.rot[i]);
    }
    k.a.wait();
    preload(k, V_R);
    enter(k, s.exec);
    let src = |i: usize| if i < arity { v(V_A + i as u32) } else { int(0) };
    match (f32_enc(s.op), s.vop3) {
        (Enc::Vop2(o), false) => {
            k.a.push(vop2(o, V_R, v(V_A), V_B));
        }
        (Enc::Vop2(o), true) => {
            k.a.push2(vop3_mod(0x100 + o, V_R, src(0), src(1), int(0), s.absm, s.negm, 0, s.omod, s.clamp));
        }
        (Enc::Vop1(o), false) => {
            k.a.push(vop1(o, V_R, v(V_A)));
        }
        (Enc::Vop1(o), true) => {
            k.a.push2(vop3_mod(0x180 + o, V_R, src(0), int(0), int(0), s.absm, s.negm, 0, s.omod, s.clamp));
        }
        (Enc::Vop3(o), _) => {
            k.a.push2(vop3_mod(o, V_R, src(0), src(1), src(2), s.absm, s.negm, 0, s.omod, s.clamp));
        }
        (Enc::Vopc(o), false) => {
            k.a.push(vopc(o, v(V_A), V_B));
            mask_bit(k, V_R, VCC_LO);
        }
        (Enc::Vopc(o), true) => {
            k.a.push2(vop3_mod(o, S_MASK, src(0), src(1), int(0), s.absm, s.negm, 0, 0, false));
            mask_bit(k, V_R, S_MASK);
        }
    }
    leave(k, s.exec);
    k.store(V_R, f32_slot_name(s));
}

fn expect_f32_slot(s: &Slot32, arrays: &Arrays) -> SlotPolicy {
    let exps = (0..LANES)
        .map(|t| {
            if !active(s.exec, t) {
                return Float32Expect::exact(canary(t));
            }
            let operand = |i: usize| if i < s.op.arity() { arrays[s.op.source_array(i)][(t + s.rot[i] as usize) & (LANES - 1)] } else { 0 };
            f32_legal_expect(s.op, operand(0), operand(1), operand(2), s.absm, s.negm, s.omod, s.clamp)
        })
        .collect();
    SlotPolicy::Float32(exps)
}

#[derive(Clone, Debug)]
struct Slot16 {
    op: F16Op,
    rot: [u32; 3],
    absm: u32,
    negm: u32,
    opsel: u32,
    omod: u32,
    clamp: bool,
    exec: Option<u64>,
}

fn f16_slots(rng: &mut SplitMix64) -> Vec<Slot16> {
    let mut out = Vec::new();
    for op in F16_OPS {
        let used = if op == F16Op::CvtF16F32 || op == F16Op::CvtF32F16 { 1 } else { (1 << op.arity()) - 1 };
        for form in 0..6 {
            let absm = if form >= 1 && rng.chance(50) { rng.next_u32() & used } else { 0 };
            let negm = if form >= 1 && rng.chance(50) { rng.next_u32() & used } else { 0 };
            let src_sel = if op == F16Op::CvtF16F32 { 0 } else { rng.next_u32() & used };
            let dst_sel = if op == F16Op::CvtF32F16 { 0 } else { (rng.next_u32() & 1) << 3 };
            let opsel = if form == 0 { 0 } else { src_sel | dst_sel };
            let float_out = op != F16Op::CvtF32F16;
            let omod = if float_out && form >= 4 { rng.below(4) } else { 0 };
            let clamp = float_out && form >= 4 && rng.chance(60);
            let exec = if form % 2 == 1 { partial_or_full(rng) } else { None };
            let rot0 = rng.below(LANES as u32);
            let rot = if form < 2 && op == F16Op::Fma { [0, 0, 0] } else { [rot0, if rng.chance(25) { rot0 } else { rng.below(LANES as u32) }, rng.below(LANES as u32)] };
            out.push(Slot16 { op, rot, absm, negm, opsel, omod, clamp, exec });
        }
    }
    out
}

fn f16_slot_name(s: &Slot16) -> String {
    format!(
        "f16 {:?} abs{:x} neg{:x} opsel{:x} omod{} clamp{} rot{:?} {}",
        s.op,
        s.absm,
        s.negm,
        s.opsel,
        s.omod,
        u8::from(s.clamp),
        s.rot,
        exec_tag(s.exec)
    )
}

fn emit_f16(k: &mut K, s: &Slot16) {
    let arity = s.op.arity();
    for i in 0..arity {
        let array = if i == 0 { s.op.source_array() } else { i };
        load_array(k, V_A + i as u32, array, s.rot[i]);
    }
    k.a.wait();
    preload(k, V_R);
    enter(k, s.exec);
    let src = |i: usize| if i < arity { v(V_A + i as u32) } else { int(0) };
    k.a.push2(vop3_mod(s.op.opcode(), V_R, src(0), src(1), src(2), s.absm, s.negm, s.opsel, s.omod, s.clamp));
    leave(k, s.exec);
    k.store(V_R, f16_slot_name(s));
}

fn expect_f16_slot(s: &Slot16, arrays: &Arrays) -> SlotPolicy {
    let operand = |t: usize, i: usize| {
        let array = if i == 0 { s.op.source_array() } else { i };
        if i < s.op.arity() { arrays[array][(t + s.rot[i] as usize) & (LANES - 1)] } else { 0 }
    };
    if s.op == F16Op::CvtF32F16 {
        let exps = (0..LANES)
            .map(|t| if active(s.exec, t) { cvt_f32_f16_expect(operand(t, 0), s.absm, s.negm, s.opsel) } else { Float32Expect::exact(canary(t)) })
            .collect();
        return SlotPolicy::Float32(exps);
    }
    let exps = (0..LANES)
        .map(|t| {
            let prior = canary(t);
            if active(s.exec, t) {
                f16_legal_expect(s.op, operand(t, 0), operand(t, 1), operand(t, 2), prior, s.absm, s.negm, s.opsel, s.clamp)
            } else {
                let hi_dst = (s.opsel >> 3) & 1 != 0;
                Float16Expect { hi_dst, prior_untouched: half_of(prior, !hi_dst), written: HalfExpect::exact(half_of(prior, hi_dst)) }
            }
        })
        .collect();
    SlotPolicy::Float16(exps)
}

fn float_plans(rng: &mut SplitMix64) -> Vec<Plan> {
    let slots32 = f32_slots(rng);
    let mut k = kernel_start();
    slots32.iter().for_each(|s| emit_f32(&mut k, s));
    let arrays32 = [f32_arrays(rng, 70), f32_arrays(rng, 25)];
    let variants = vec![variant("f32 edge-heavy", [0; 4], &arrays32[0]), variant("f32 random-heavy", [0; 4], &arrays32[1])];
    let kernel = k.kernel("fuzz_float_f32", LANES as u32, 0, variants, vec!["v_add_f32", "v_fma_f32", "v_med3_f32", "v_trunc_f32", "v_cmp_class_f32"]);
    let policies = arrays32.iter().map(|arrays| slots32.iter().map(|s| expect_f32_slot(s, arrays)).collect()).collect();
    let f32_plan = Plan { kernel, policies };

    let slots16 = f16_slots(rng);
    let mut k = kernel_start();
    slots16.iter().for_each(|s| emit_f16(&mut k, s));
    let arrays16 = [f16_arrays(rng, 70), f16_arrays(rng, 25)];
    let variants = vec![variant("f16 edge-heavy", [0; 4], &arrays16[0]), variant("f16 random-heavy", [0; 4], &arrays16[1])];
    let kernel = k.kernel("fuzz_float_f16", LANES as u32, 0, variants, vec!["v_add_f16", "v_fma_f16", "v_cvt_f16_f32", "v_cvt_f32_f16"]);
    let policies = arrays16.iter().map(|arrays| slots16.iter().map(|s| expect_f16_slot(s, arrays)).collect()).collect();
    vec![f32_plan, Plan { kernel, policies }]
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Carry {
    Add,
    Sub,
    SubRev,
}

const CARRIES: [Carry; 3] = [Carry::Add, Carry::Sub, Carry::SubRev];

impl Carry {
    fn co(self) -> u32 {
        match self {
            Carry::Add => V3_ADD_CO_U32,
            Carry::Sub => V3_SUB_CO_U32,
            Carry::SubRev => V3_SUBREV_CO_U32,
        }
    }

    fn ci2(self) -> u32 {
        match self {
            Carry::Add => V_ADD_CO_CI_U32,
            Carry::Sub => V_SUB_CO_CI_U32,
            Carry::SubRev => V_SUBREV_CO_CI_U32,
        }
    }

    fn ci3(self) -> u32 {
        match self {
            Carry::Add => V3_ADD_CO_CI_U32,
            Carry::Sub => V3_SUB_CO_CI_U32,
            Carry::SubRev => V3_SUBREV_CO_CI_U32,
        }
    }
}

fn load_limbs(k: &mut K, rng: &mut SplitMix64, limbs: usize) {
    for i in 0..limbs {
        load_array(k, 40 + i as u32, i, rng.below(LANES as u32));
        load_array(k, 43 + i as u32, 3 + i, rng.below(LANES as u32));
    }
    k.a.wait();
}

fn carry_chain(k: &mut K, rng: &mut SplitMix64, kind: Carry, limbs: usize, vop3b_form: bool, exec: Option<u64>) {
    load_limbs(k, rng, limbs);
    (46..=51).for_each(|r| preload(k, r));
    enter(k, exec);
    if vop3b_form {
        k.a.push2(vop3b(kind.co(), 46, S_MASK, v(40), v(43), int(0), false));
        mask_bit(k, 51, S_MASK);
        for i in 1..limbs as u32 {
            k.a.push2(vop3b(kind.ci3(), 46 + i, S_MASK + 2 * i, v(40 + i), v(43 + i), S_MASK + 2 * (i - 1), false));
        }
        mask_bit(k, 50, S_MASK + 2 * (limbs as u32 - 1));
    } else {
        k.a.push2(vop3b(kind.co(), 46, VCC_LO, v(40), v(43), int(0), false));
        mask_bit(k, 51, VCC_LO);
        for i in 1..limbs as u32 {
            k.a.push(vop2(kind.ci2(), 46 + i, v(40 + i), 43 + i));
        }
        mask_bit(k, 50, VCC_LO);
    }
    leave(k, exec);
    let form = if vop3b_form { "vop3b" } else { "vop2" };
    for i in 0..limbs {
        k.store(46 + i as u32, format!("{kind:?} {limbs}-limb {form} {} limb{i}", exec_tag(exec)));
    }
    k.store(51, format!("{kind:?} {limbs}-limb {form} {} carry after limb0", exec_tag(exec)));
    k.store(50, format!("{kind:?} {limbs}-limb {form} {} carry out", exec_tag(exec)));
}

fn carry_in_single(k: &mut K, rng: &mut SplitMix64, kind: Carry, vop3b_form: bool, literal: Option<u32>, exec: Option<u64>) {
    load_array(k, 40, 0, rng.below(LANES as u32));
    load_array(k, 43, 3, rng.below(LANES as u32));
    load_array(k, 44, 6, rng.below(LANES as u32));
    k.a.wait();
    preload(k, 46);
    preload(k, 50);
    k.a.push(vop2(V_AND_B32, 52, int(1), 44));
    enter(k, exec);
    if vop3b_form {
        k.a.push2(vop3(V_CMP_NE_U32, 22, int(0), v(52), int(0)));
        k.a.push2(vop3b(kind.ci3(), 46, 24, v(40), v(43), 22, false));
        mask_bit(k, 50, 24);
    } else {
        k.a.push(vopc(V_CMP_NE_U32, int(0), 52));
        match literal {
            Some(l) => k.a.lit(vop2(kind.ci2(), 46, LITERAL, 43), l),
            None => k.a.push(vop2(kind.ci2(), 46, v(40), 43)),
        };
        mask_bit(k, 50, VCC_LO);
    }
    leave(k, exec);
    let form = if vop3b_form { "vop3b" } else if literal.is_some() { "vop2 literal" } else { "vop2" };
    k.store(46, format!("{kind:?} lane carry-in {form} {} sum", exec_tag(exec)));
    k.store(50, format!("{kind:?} lane carry-in {form} {} carry out", exec_tag(exec)));
}

fn scalar_carry(k: &mut K, rng: &mut SplitMix64, sub: bool, limbs: usize, scc_in: Option<bool>) {
    load_limbs(k, rng, limbs);
    for i in 0..limbs as u32 {
        k.a.push2(vop3(V3_READLANE_B32, 52 + i, v(40 + i), int(rng.below(64)), 0));
        k.a.push2(vop3(V3_READLANE_B32, 56 + i, v(43 + i), int(rng.below(64)), 0));
    }
    match scc_in {
        Some(true) => k.a.push(sopc(S_CMP_EQ_U32, int(0), int(0))),
        Some(false) => k.a.push(sopc(S_CMP_LG_U32, int(0), int(0))),
        None => &mut k.a,
    };
    let (first, rest) = match (sub, scc_in.is_some()) {
        (false, false) => (S_ADD_U32, S_ADDC_U32),
        (false, true) => (S_ADDC_U32, S_ADDC_U32),
        (true, false) => (S_SUB_U32, S_SUBB_U32),
        (true, true) => (S_SUBB_U32, S_SUBB_U32),
    };
    for i in 0..limbs as u32 {
        k.a.push(sop2(if i == 0 { first } else { rest }, 60 + i, 52 + i, 56 + i));
    }
    k.a.push(sop2(S_CSELECT_B32, 63, int(1), int(0)));
    let tag = format!("scalar {} {limbs}-limb scc_in {scc_in:?}", if sub { "sub" } else { "add" });
    for i in 0..limbs as u32 {
        k.store_s(60 + i, format!("{tag} limb{i}"));
    }
    k.store_s(63, format!("{tag} scc out"));
}

fn carry_plans(rng: &mut SplitMix64) -> Vec<Plan> {
    let mut k = kernel_start();
    let mut n = 0;
    for kind in CARRIES {
        for limbs in [2, 3] {
            for vop3b_form in [false, true] {
                let exec = if n % 2 == 1 { Some(rand_exec(rng)) } else { None };
                carry_chain(&mut k, rng, kind, limbs, vop3b_form, exec);
                n += 1;
            }
        }
    }
    let chains = k.kernel(
        "fuzz_carry_chains",
        LANES as u32,
        0,
        vec![variant("edge-heavy", [0; 4], &u32_arrays(rng, 70)), variant("random-heavy", [0; 4], &u32_arrays(rng, 25))],
        vec!["v_add_co_u32", "v_add_co_ci_u32", "v_sub_co_u32", "v_sub_co_ci_u32", "v_subrev_co_u32", "v_subrev_co_ci_u32"],
    );

    let mut k = kernel_start();
    for kind in CARRIES {
        for vop3b_form in [false, true] {
            carry_in_single(&mut k, rng, kind, vop3b_form, None, None);
            let exec = Some(rand_exec(rng));
            carry_in_single(&mut k, rng, kind, vop3b_form, None, exec);
            if !vop3b_form {
                let (literal, exec) = (rng.pick(&EDGE_U32), partial_or_full(rng));
                carry_in_single(&mut k, rng, kind, false, Some(literal), exec);
            }
        }
    }
    for sub in [false, true] {
        for limbs in [1, 2, 3] {
            for scc_in in [None, Some(true), Some(false)] {
                if limbs == 1 && scc_in.is_none() {
                    continue;
                }
                scalar_carry(&mut k, rng, sub, limbs, scc_in);
            }
        }
    }
    let scalar = k.kernel(
        "fuzz_carry_in_scalar",
        LANES as u32,
        0,
        vec![variant("edge-heavy", [0; 4], &u32_arrays(rng, 70)), variant("random-heavy", [0; 4], &u32_arrays(rng, 25))],
        vec!["v_add_co_ci_u32", "s_addc_u32", "s_subb_u32", "s_add_u32", "s_sub_u32", "s_cselect_b32"],
    );
    vec![exact_plan(chains), exact_plan(scalar)]
}

#[derive(Clone, Copy, Debug)]
enum BitOp {
    LshlRev,
    LshrRev,
    AshrRev,
    Lshl64,
    Lshr64,
    Ashr64,
    BfeU,
    BfeI,
    Bfi,
    Bfm,
    Bfrev,
    Bcnt,
    AlignBit,
    AlignByte,
    FfbhU,
    FfbhI,
    Ffbl,
    MinI,
    MaxI,
    MinU,
    MaxU,
}

const BIT_OPS: [BitOp; 21] = [
    BitOp::LshlRev,
    BitOp::LshrRev,
    BitOp::AshrRev,
    BitOp::Lshl64,
    BitOp::Lshr64,
    BitOp::Ashr64,
    BitOp::BfeU,
    BitOp::BfeI,
    BitOp::Bfi,
    BitOp::Bfm,
    BitOp::Bfrev,
    BitOp::Bcnt,
    BitOp::AlignBit,
    BitOp::AlignByte,
    BitOp::FfbhU,
    BitOp::FfbhI,
    BitOp::Ffbl,
    BitOp::MinI,
    BitOp::MaxI,
    BitOp::MinU,
    BitOp::MaxU,
];

fn emit_bit(k: &mut K, rng: &mut SplitMix64, op: BitOp, exec: Option<u64>) {
    for i in 0..3 {
        load_array(k, V_A + i, i as usize, rng.below(LANES as u32));
    }
    k.a.wait();
    let wide = matches!(op, BitOp::Lshl64 | BitOp::Lshr64 | BitOp::Ashr64);
    preload(k, V_R);
    if wide {
        preload(k, V_R + 1);
    }
    enter(k, exec);
    let (a, b, c) = (v(V_A), v(V_B), v(V_C));
    match op {
        BitOp::LshlRev => k.a.push(vop2(V_LSHLREV_B32, V_R, a, V_B)),
        BitOp::LshrRev => k.a.push(vop2(V_LSHRREV_B32, V_R, a, V_B)),
        BitOp::AshrRev => k.a.push(vop2(V_ASHRREV_I32, V_R, a, V_B)),
        BitOp::MinI => k.a.push(vop2(V_MIN_I32, V_R, a, V_B)),
        BitOp::MaxI => k.a.push(vop2(V_MAX_I32, V_R, a, V_B)),
        BitOp::MinU => k.a.push(vop2(V_MIN_U32, V_R, a, V_B)),
        BitOp::MaxU => k.a.push(vop2(V_MAX_U32, V_R, a, V_B)),
        BitOp::Lshl64 => k.a.push2(vop3(V3_LSHLREV_B64, V_R, a, b, int(0))),
        BitOp::Lshr64 => k.a.push2(vop3(V3_LSHRREV_B64, V_R, a, b, int(0))),
        BitOp::Ashr64 => k.a.push2(vop3(V3_ASHRREV_I64, V_R, a, b, int(0))),
        BitOp::BfeU => k.a.push2(vop3(V3_BFE_U32, V_R, a, b, c)),
        BitOp::BfeI => k.a.push2(vop3(V3_BFE_I32, V_R, a, b, c)),
        BitOp::Bfi => k.a.push2(vop3(V3_BFI_B32, V_R, a, b, c)),
        BitOp::AlignBit => k.a.push2(vop3(V3_ALIGNBIT_B32, V_R, a, b, c)),
        BitOp::AlignByte => k.a.push2(vop3(V3_ALIGNBYTE_B32, V_R, a, b, c)),
        BitOp::Bfm => k.a.push2(vop3(V3_BFM_B32, V_R, a, b, int(0))),
        BitOp::Bcnt => k.a.push2(vop3(V3_BCNT_U32_B32, V_R, a, b, int(0))),
        BitOp::Bfrev => k.a.push(vop1(V_BFREV_B32, V_R, a)),
        BitOp::FfbhU => k.a.push(vop1(V_FFBH_U32, V_R, a)),
        BitOp::FfbhI => k.a.push(vop1(V_FFBH_I32, V_R, a)),
        BitOp::Ffbl => k.a.push(vop1(V_FFBL_B32, V_R, a)),
    };
    leave(k, exec);
    k.store(V_R, format!("{op:?} {}", exec_tag(exec)));
    if wide {
        k.store(V_R + 1, format!("{op:?} {} hi", exec_tag(exec)));
    }
}

fn emit_scalar_bit(k: &mut K, rng: &mut SplitMix64, kind: usize) {
    load_array(k, V_A, 0, rng.below(LANES as u32));
    load_array(k, V_B, 1, rng.below(LANES as u32));
    k.a.wait();
    k.a.push2(vop3(V3_READLANE_B32, 52, v(V_A), int(rng.below(64)), 0));
    k.a.push2(vop3(V3_READLANE_B32, 53, v(V_B), int(rng.below(64)), 0));
    let (opcode, name) = [(S_ASHR_I32, "s_ashr_i32"), (S_BFE_U32, "s_bfe_u32"), (S_BFE_I32, "s_bfe_i32"), (S_BFM_B32, "s_bfm_b32")][kind];
    k.a.push(sop2(opcode, 60, 52, 53));
    k.store_s(60, name);
}

fn emit_shift_forms(k: &mut K, rng: &mut SplitMix64) {
    load_array(k, V_A, 0, rng.below(LANES as u32));
    load_array(k, V_B, 1, rng.below(LANES as u32));
    k.a.wait();
    k.a.push2(vop3(V3_READLANE_B32, 52, v(V_A), int(rng.below(64)), 0));
    for (opcode, name) in [(V_LSHLREV_B32, "v_lshlrev_b32"), (V_LSHRREV_B32, "v_lshrrev_b32"), (V_ASHRREV_I32, "v_ashrrev_i32")] {
        k.a.push(vop2(opcode, V_R, 52, V_B));
        k.store(V_R, format!("{name} sgpr count"));
        let literal = rng.pick(&EDGE_U32);
        k.a.lit(vop2(opcode, V_R, LITERAL, V_B), literal);
        k.store(V_R, format!("{name} literal count {literal:#x}"));
    }
}

fn bitfield_plans(rng: &mut SplitMix64) -> Vec<Plan> {
    let mut k = kernel_start();
    for op in BIT_OPS {
        emit_bit(&mut k, rng, op, None);
        let exec = Some(rand_exec(rng));
        emit_bit(&mut k, rng, op, exec);
    }
    let vector = k.kernel(
        "fuzz_bitfield_vector",
        LANES as u32,
        0,
        vec![variant("edge-heavy", [0; 4], &u32_arrays(rng, 70)), variant("random-heavy", [0; 4], &u32_arrays(rng, 25))],
        vec!["v_lshlrev_b32", "v_lshlrev_b64", "v_ashrrev_i64", "v_bfe_u32", "v_bfi_b32", "v_bfm_b32", "v_bfrev_b32", "v_bcnt_u32_b32", "v_alignbit_b32", "v_ffbh_u32", "v_ffbl_b32", "v_min_i32"],
    );
    let mut k = kernel_start();
    for kind in 0..4 {
        for _ in 0..4 {
            emit_scalar_bit(&mut k, rng, kind);
        }
    }
    for _ in 0..2 {
        emit_shift_forms(&mut k, rng);
    }
    let scalar = k.kernel(
        "fuzz_bitfield_scalar",
        LANES as u32,
        0,
        vec![variant("edge-heavy", [0; 4], &u32_arrays(rng, 70)), variant("random-heavy", [0; 4], &u32_arrays(rng, 25))],
        vec!["s_ashr_i32", "s_bfe_u32", "s_bfe_i32", "s_bfm_b32", "v_lshlrev_b32"],
    );
    vec![exact_plan(vector), exact_plan(scalar)]
}

#[derive(Clone, Copy, Debug)]
enum Disp {
    Add(u32),
    Sub(u32),
}

#[derive(Clone, Debug)]
struct OobCase {
    name: String,
    disp: Disp,
    d2: u32,
    voff: u32,
    inst: u32,
    soff: u32,
    exec: Option<u64>,
}

impl OobCase {
    fn new(name: &str, disp: Disp, d2: u32, voff: u32, inst: u32, soff: u32) -> Self {
        assert!(d2.is_multiple_of(4) && voff.is_multiple_of(4) && inst.is_multiple_of(4) && soff.is_multiple_of(4),"{name}: OOB_SELECT=3 cases must be dword aligned");
        assert!(inst < 0x1000, "{name}: the MUBUF immediate offset is 12 bits");
        OobCase { name: name.into(), disp, d2, voff, inst, soff, exec: None }
    }
}

fn set_view(k: &mut K, c: &OobCase) {
    match c.disp {
        Disp::Add(p) => {
            k.a.lit(sop2(S_ADD_U32, 12, UAV, LITERAL), p);
            k.a.push(sop2(S_ADDC_U32, 13, UAV + 1, int(0)));
        }
        Disp::Sub(p) => {
            k.a.lit(sop2(S_SUB_U32, 12, UAV, LITERAL), p);
            k.a.push(sop2(S_SUBB_U32, 13, UAV + 1, int(0)));
        }
    }
    k.a.s_mov_lit(14, c.d2);
    k.a.s_mov_lit(15, VIEW_DWORD3_OOB3);
    k.a.s_mov_lit(16, c.soff);
    k.a.lit(vop2(V_ADD_NC_U32, 33, LITERAL, V_TID4), c.voff);
}

fn emit_oob_load(k: &mut K, c: &OobCase) {
    set_view(k, c);
    preload(k, 34);
    enter(k, c.exec);
    k.a.push2(mubuf_load(34, 33, 12, 16, c.inst, true));
    k.a.wait();
    leave(k, c.exec);
    k.store(34, format!("load {} d2={:#x} voff={:#x} inst={:#x} soff={:#x} {}", c.name, c.d2, c.voff, c.inst, c.soff, exec_tag(c.exec)));
}

fn emit_oob_store(k: &mut K, c: &OobCase, salt: u32) {
    set_view(k, c);
    k.a.lit(vop2(V_XOR_B32, 36, LITERAL, V_VAL), salt);
    preload(k, 34);
    enter(k, c.exec);
    k.a.push2(mubuf(BUFFER_STORE_DWORD, 36, 33, 12, 16, c.inst, true, false));
    k.a.wait();
    k.a.push2(mubuf_load(34, 33, 12, 16, c.inst, true));
    k.a.wait();
    leave(k, c.exec);
    k.store(34, format!("store+readback {} d2={:#x} voff={:#x} inst={:#x} soff={:#x} {}", c.name, c.d2, c.voff, c.inst, c.soff, exec_tag(c.exec)));
}

fn oob_load_cases(rng: &mut SplitMix64) -> Vec<OobCase> {
    let aligned = |rng: &mut SplitMix64, lo: u32, span: u32| 4 * (lo / 4 + rng.below(span / 4));
    let d = aligned(rng, 256, 1024);
    let d_b = aligned(rng, 256, 1024);
    let d_s = d.max(0x1a0);
    let mut cases = vec![
        OobCase::new("in-bounds", Disp::Add(0), 1024, 0, 0, 0),
        OobCase::new("in-bounds inst", Disp::Add(0), 1024, 0, 0x40, 0),
        OobCase::new("boundary d2-4/d2", Disp::Add(0), d, d.wrapping_sub(160), 0, 0),
        OobCase::new("boundary inst", Disp::Add(0), d_b, d_b.wrapping_sub(160 + 0x20), 0x20, 0),
        OobCase::new("boundary soff", Disp::Add(0), d_s, d_s - (160 + 0x100), 0, 0x100),
        OobCase::new("past end d2+4", Disp::Add(0), d, d + 4, 0, 0),
        OobCase::new("past end 0x80000000", Disp::Add(0), d, 0x8000_0000, 0, 0),
        OobCase::new("contract_wrap voff+inst 0xfffffffc+4", Disp::Add(0), 1024, 0xffff_fffc, 4, 0),
        OobCase::new("contract_wrap voff+inst 0xfffffff0+0x20", Disp::Add(0), 1024, 0xffff_fff0, 0x20, 0),
        OobCase::new("contract_soff_gt_num_records wrap voff+soff 0x80000000+0x80000000", Disp::Add(0), 1024, 0x8000_0000, 0, 0x8000_0000),
        OobCase::new("contract_wrap voff+soff 0xffffffe0+0x20", Disp::Add(0), 1024, 0xffff_ffe0, 0, 0x20),
        OobCase::new("contract_wrap 3-term", Disp::Add(0), 1024, 0xffff_ff80, 0x40, 0x40),
        OobCase::new("contract_wrap 3-term small", Disp::Add(0), 1024, 0xffff_fff0, 8, 8),
        OobCase::new("displaced +0x40", Disp::Add(0x40), 1024, 0, 0, 0),
        OobCase::new("displaced +0x40 boundary", Disp::Add(0x40), d, d.wrapping_sub(160), 0, 0),
    ];
    for i in 0..6 {
        let voff = rng.pick(&EDGE_U32) & !3;
        let (inst, soff) = (4 * rng.below(0x400), 4 * rng.below(0x100) + if rng.chance(30) { 0x8000_0000 } else { 0 });
        let disp = Disp::Add(4 * rng.below(32));
        let d2 = aligned(rng, 64, 1984);
        let tag = if soff > d2 { " contract_soff_gt_num_records" } else { "" };
        cases.push(OobCase::new(&format!("random {i}{tag}"), disp, d2, voff, inst, soff));
    }
    let mut out = Vec::new();
    for (i, mut c) in cases.into_iter().enumerate() {
        c.exec = if i % 2 == 1 { Some(rand_exec(rng)) } else { None };
        out.push(c.clone());
        if i % 4 == 0 {
            c.exec = Some(rand_exec(rng));
            c.name.push_str(" (partial repeat)");
            out.push(c);
        }
    }
    out
}

const NEGATIVE_VIEW_REFUSAL: &str = "an address not from a root parameter";

fn oob_negative_view_kernel(rng: &mut SplitMix64) -> Kernel {
    let d = 4 * (64 + rng.below(448));
    let mut k = kernel_start();
    for c in [
        OobCase::new("displaced -0x10", Disp::Sub(0x10), 1024, 0x10, 0, 0),
        OobCase::new("displaced -0x10 boundary", Disp::Sub(0x10), d, d.wrapping_sub(160), 0, 0),
    ] {
        emit_oob_load(&mut k, &c);
    }
    let arrays = u32_arrays(rng, 50);
    k.kernel("fuzz_oob_select3_negative_view", LANES as u32, 0, vec![variant("edge-heavy", [0; 4], &arrays)], vec!["buffer_load_dword", "s_subb_u32"])
}

fn oob_store_cases(k: &mut K, rng: &mut SplitMix64) -> Vec<OobCase> {
    let mut window = |i: u32| {
        let base = OUT_BASE + (k.slots.len() * STRIDE * 4) as u32;
        k.slots.push(format!("store window {i}"));
        Disp::Add(base)
    };
    let mut cases = vec![
        OobCase::new("window0 boundary", window(0), 256, 256 - 160, 0, 0),
        OobCase::new("window1 contract_wrap voff+inst", window(1), 512, 0xffff_fffc, 4, 0),
        OobCase::new("window2 contract_soff_gt_num_records wrap voff+soff", window(2), 128, 0x8000_0000, 0, 0x8000_0000),
        OobCase::new("window3 past end", window(3), 512, 516, 0, 0),
    ];
    cases[1].exec = Some(rand_exec(rng));
    cases[2].exec = Some(rand_exec(rng));
    cases
}

fn oob_plans(rng: &mut SplitMix64) -> Vec<Plan> {
    let mut k = kernel_start();
    for c in oob_load_cases(rng) {
        emit_oob_load(&mut k, &c);
    }
    let words = |rng: &mut SplitMix64, edge_pct: u32| {
        let mut arrays = [[0u32; LANES]; ARRAYS];
        for a in arrays.iter_mut() {
            *a = fill(rng, edge_pct, &EDGE_U32, u32_word);
        }
        arrays
    };
    let loads = k.kernel(
        "fuzz_oob_select3_load",
        LANES as u32,
        0,
        vec![variant("edge-heavy", [0; 4], &words(rng, 50)), variant("random-heavy", [0; 4], &words(rng, 10))],
        vec!["buffer_load_dword", "s_addc_u32"],
    );
    let mut k = kernel_start();
    for (i, c) in oob_store_cases(&mut k, rng).iter().enumerate() {
        emit_oob_store(&mut k, c, 0x5eed_0000 + i as u32 * 0x1111);
    }
    let stores = k.kernel(
        "fuzz_oob_select3_store",
        LANES as u32,
        0,
        vec![variant("edge-heavy", [0; 4], &words(rng, 50)), variant("random-heavy", [0; 4], &words(rng, 10))],
        vec!["buffer_store_dword", "buffer_load_dword"],
    );
    vec![exact_plan(loads), exact_plan(stores)]
}

fn swizzle_source(lane: usize, off: u32) -> usize {
    if off & 0x8000 != 0 {
        (lane & !3) | ((off as usize >> (2 * (lane & 3))) & 3)
    } else {
        let (and, or, xor) = (off & 0x1f, (off >> 5) & 0x1f, (off >> 10) & 0x1f);
        (lane & !31) | ((((lane as u32 & 31) & and) | or) ^ xor) as usize
    }
}

fn swizzle_reads_only_active(mask: u64, off: u32) -> bool {
    (0..64).filter(|&l| mask >> l & 1 == 1).all(|l| mask >> swizzle_source(l, off) & 1 == 1)
}

fn swizzle_candidate(rng: &mut SplitMix64) -> u32 {
    match rng.below(4) {
        0 => 0x8000 | quad_ctrl([rng.below(4), rng.below(4), rng.below(4), rng.below(4)]),
        1 => (rng.pick(&[1u32, 2, 4, 8, 16]) << 10) | 0x1f,
        2 => 0x18 | (rng.below(8) << 5),
        _ => (rng.below(32) << 10) | (rng.below(32) << 5) | rng.below(32),
    }
}

fn cross_lane_masks(rng: &mut SplitMix64, extra: usize) -> Vec<u64> {
    let mut out = vec![u64::MAX, 0xffff_ffff_0000_0000, 0x0000_0000_ffff_ffff, (rng.next_u64() | (1 << 63)) & 0xffff_ffff_0000_0000];
    out.extend((0..extra).map(|_| rand_exec(rng)));
    out
}

fn scan_section(k: &mut K, src: u32) -> (u32, u32, u32) {
    let (incl, orig, excl, total) = (40, 41, 42, 25);
    let a = &mut k.a;
    a.push(sop1(S_OR_SAVEEXEC_B64, 20, neg(1)));
    a.push2(vop3(V3_CNDMASK_B32, incl, int(0), v(src), 20));
    a.push(vop1(V_MOV_B32, orig, v(incl)));
    for n in [1, 2, 4, 8] {
        a.push(vop2(V_ADD_NC_U32, incl, 0xfa, incl));
        a.push(dpp_word(incl, 0x110 + n, true, 0xf, 0xf));
    }
    a.push2(vop3(V3_READLANE_B32, 22, v(incl), int(15), 0));
    a.exec_split(0x0000_0000_ffff_0000);
    a.push(vop2(V_ADD_NC_U32, incl, 22, incl));
    a.push2(vop3(V3_READLANE_B32, 23, v(incl), int(47), 0));
    a.exec_split(0xffff_0000_0000_0000);
    a.push(vop2(V_ADD_NC_U32, incl, 23, incl));
    a.push2(vop3(V3_READLANE_B32, 24, v(incl), int(31), 0));
    a.exec_split(0xffff_ffff_0000_0000);
    a.push(vop2(V_ADD_NC_U32, incl, 24, incl));
    a.push(sop1(S_MOV_B64, EXEC_LO, neg(1)));
    a.push(vop2(V_SUB_NC_U32, excl, v(incl), orig));
    a.push2(vop3(V3_READLANE_B32, total, v(incl), int(63), 0));
    a.push(sop1(S_MOV_B64, EXEC_LO, 20));
    (incl, excl, total)
}

fn reduce_section(k: &mut K, src: u32, max: bool) -> u32 {
    let (acc, other, total) = (46, 47, 25);
    let (alu, salu) = if max { (V_MAX_U32, S_MAX_U32) } else { (V_ADD_NC_U32, S_ADD_U32) };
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

fn lane_ops_kernel(rng: &mut SplitMix64, masks: &[u64]) -> Kernel {
    let mut k = kernel_start();
    for &m in masks {
        let tag = format!("exec {m:#018x}");
        k.a.exec_split(m);
        k.a.push(vop1(V_READFIRSTLANE_B32, 43, v(V_SRC)));
        k.full_exec();
        k.store_s(43, format!("{tag} v_readfirstlane"));
        let lane = rng.below(64);
        k.a.exec_split(m);
        k.a.push2(vop3(V3_READLANE_B32, 44, v(V_SRC), int(lane), 0));
        k.a.push2(vop3(V3_READLANE_B32, 45, v(V_SRC), 0, 0));
        let wide = rng.next_u32();
        k.a.s_mov_lit(46, wide);
        k.a.push2(vop3(V3_READLANE_B32, 47, v(V_SRC), 46, 0));
        k.full_exec();
        k.store_s(44, format!("{tag} v_readlane const {lane}"));
        k.store_s(45, format!("{tag} v_readlane s0 dynamic"));
        k.store_s(47, format!("{tag} v_readlane sgpr {wide:#x}"));
        preload(&mut k, 53);
        k.a.exec_split(m);
        k.a.push2(vop3(V3_MBCNT_LO, 53, EXEC_LO, int(0), 0));
        k.a.push2(vop3(V3_MBCNT_HI, 53, EXEC_HI, v(53), 0));
        k.full_exec();
        k.store(53, format!("{tag} mbcnt exec"));
        let bits = rng.next_u32() | 1;
        preload(&mut k, 53);
        k.a.exec_split(m);
        k.a.lit(vop2(V_AND_B32, 54, LITERAL, V_VAL), bits);
        k.a.push(vopc(V_CMP_NE_U32, int(0), 54));
        k.a.push2(vop3(V3_MBCNT_LO, 53, VCC_LO, int(0), 0));
        k.a.push2(vop3(V3_MBCNT_HI, 53, VCC_HI, v(53), 0));
        k.full_exec();
        k.store(53, format!("{tag} mbcnt vcc ballot {bits:#x}"));
        preload(&mut k, 53);
        k.a.exec_split(m);
        k.a.push2(vop3(V3_MBCNT_LO, 53, neg(1), int(0), 0));
        k.a.push2(vop3(V3_MBCNT_HI, 53, neg(1), v(53), 0));
        k.full_exec();
        k.store(53, format!("{tag} mbcnt -1"));
    }
    let user_lanes = [rng.below(64), rng.below(64)];
    let variants = user_lanes.iter().map(|&l| Variant { name: format!("dynamic lane {l}"), user: [l, 0, 0, 0], patches: Vec::new() }).collect();
    k.kernel("fuzz_cross_lane_ops", LANES as u32, 0, variants, vec!["v_readfirstlane_b32", "v_readlane_b32", "v_mbcnt_lo_u32_b32", "v_mbcnt_hi_u32_b32"])
}

fn writelane_kernel(rng: &mut SplitMix64) -> Kernel {
    let mut k = kernel_start();
    for _ in 0..6 {
        let lane = rng.below(64);
        k.a.push(vop1(V_READFIRSTLANE_B32, 43, v(V_SRC)));
        k.a.push(vop1(V_MOV_B32, 55, v(V_TID4)));
        k.a.push2(vop3(V3_WRITELANE_B32, 55, 43, int(lane), 0));
        k.store(55, format!("v_writelane lane {lane}"));
    }
    k.kernel("fuzz_cross_lane_writelane", LANES as u32, 0, vec![Variant::plain()], vec!["v_writelane_b32", "v_readfirstlane_b32"])
}

fn row_ops_kernel(rng: &mut SplitMix64, masks: &[u64]) -> Kernel {
    let mut k = kernel_start();
    for &m in masks {
        let tag = format!("exec {m:#018x}");
        for (opcode, name) in [(V3_PERMLANE16, "v_permlane16"), (V3_PERMLANEX16, "v_permlanex16")] {
            let (lo, hi, opsel) = (rng.next_u32(), rng.next_u32(), rng.below(4));
            k.a.s_mov_lit(30, lo);
            k.a.s_mov_lit(31, hi);
            preload(&mut k, 53);
            k.a.exec_split(m);
            k.a.push2(vop3_mod(opcode, 53, v(V_SRC), 30, 31, 0, 0, opsel, 0, false));
            k.full_exec();
            k.store(53, format!("{tag} {name} sel {hi:08x}{lo:08x} fi/bc {opsel}"));
        }
        let offsets: Vec<u32> = (0..8).map(|_| swizzle_candidate(rng)).filter(|&o| swizzle_reads_only_active(m, o)).take(3).collect();
        for off in offsets {
            preload(&mut k, 50);
            k.a.exec_split(m);
            k.a.push2(ds(DS_SWIZZLE_B32, 50, V_SRC, 0, off));
            k.a.wait();
            k.full_exec();
            k.store(50, format!("{tag} ds_swizzle {off:#06x}"));
        }
        for _ in 0..2 {
            let (x, add) = (rng.below(32), rng.below(64));
            preload(&mut k, 52);
            k.a.exec_split(m);
            k.a.push(vop2(V_XOR_B32, 51, int(x), V_LANE));
            k.a.push(vop2(V_ADD_NC_U32, 51, int(add), 51));
            k.a.push(vop2(V_LSHLREV_B32, 51, int(2), 51));
            k.a.push2(ds(DS_BPERMUTE_B32, 52, 51, V_SRC, 0));
            k.a.wait();
            k.full_exec();
            k.store(52, format!("{tag} ds_bpermute (lane^{x})+{add}"));
        }
        k.a.exec_split(m);
        let (incl, excl, total) = scan_section(&mut k, V_VAL);
        k.full_exec();
        k.store(incl, format!("{tag} scan add inclusive"));
        k.store(excl, format!("{tag} scan add exclusive"));
        k.store_s(total, format!("{tag} scan add total"));
        k.a.exec_split(m);
        let sum = reduce_section(&mut k, V_VAL, false);
        k.full_exec();
        k.store_s(sum, format!("{tag} butterfly add reduction"));
        k.a.exec_split(m);
        let top = reduce_section(&mut k, V_VAL, true);
        k.full_exec();
        k.store_s(top, format!("{tag} butterfly max reduction"));
    }
    let variants = vec![Variant::plain()];
    k.kernel("fuzz_cross_lane_rows", LANES as u32, 0, variants, vec!["v_permlane16_b32", "v_permlanex16_b32", "ds_bpermute_b32", "s_or_saveexec_b64", "v_readlane_b32"])
}

fn cross_lane_plans(rng: &mut SplitMix64) -> Vec<Plan> {
    let masks = cross_lane_masks(rng, 4);
    let lanes = lane_ops_kernel(rng, &masks);
    let masks = cross_lane_masks(rng, 4);
    let rows = row_ops_kernel(rng, &masks);
    vec![exact_plan(lanes), exact_plan(writelane_kernel(rng)), exact_plan(rows)]
}

const LDS_BYTES: u32 = 2048;
const LDS_ARG0: usize = 0;
const LDS_ARG1: usize = 1;
const LDS_INIT: usize = 7;

fn lds_kind(kind: AtomicKind) -> (u32, &'static str) {
    match kind {
        AtomicKind::Add => (DS_ADD_RTN_U32, "ds_add_rtn_u32"),
        AtomicKind::Sub => (DS_SUB_RTN_U32, "ds_sub_rtn_u32"),
        AtomicKind::WrXchg => (DS_WRXCHG_RTN_B32, "ds_wrxchg_rtn_b32"),
        AtomicKind::CmpSt => (DS_CMPST_RTN_B32, "ds_cmpst_rtn_b32"),
        AtomicKind::Or => (DS_OR_RTN_B32, "ds_or_rtn_b32"),
        AtomicKind::And => (DS_AND_RTN_B32, "ds_and_rtn_b32"),
        AtomicKind::Xor => (DS_XOR_RTN_B32, "ds_xor_rtn_b32"),
        AtomicKind::MinU => (DS_MIN_RTN_U32, "ds_min_rtn_u32"),
        AtomicKind::MaxU => (DS_MAX_RTN_U32, "ds_max_rtn_u32"),
        AtomicKind::MinI => (DS_MIN_RTN_I32, "ds_min_rtn_i32"),
        AtomicKind::MaxI => (DS_MAX_RTN_I32, "ds_max_rtn_i32"),
    }
}

#[derive(Clone, Debug)]
struct LdsSlot {
    kind: AtomicKind,
    exec: u64,
    rot: [u32; 2],
    olds: usize,
}

fn emit_lds_atomic(k: &mut K, idx: usize, kind: AtomicKind, exec: u64, rot: [u32; 2]) {
    let (opcode, name) = lds_kind(kind);
    load_array(k, 56, LDS_INIT, 0);
    k.a.wait();
    k.a.v_mov_lit(57, idx as u32 * 16);
    k.a.push(vopc(V_CMP_EQ_U32, int(0), 0));
    k.a.push(sop1(S_AND_SAVEEXEC_B64, 30, VCC_LO));
    k.a.push2(ds(DS_WRITE_B32, 0, 57, 56, 0));
    k.a.push(sop1(S_MOV_B64, EXEC_LO, 30));
    k.a.wait();
    k.a.push(sopp(S_BARRIER, 0));
    load_array(k, V_A, LDS_ARG0, rot[0]);
    load_array(k, V_B, LDS_ARG1, rot[1]);
    k.a.wait();
    preload(k, V_R);
    k.a.exec_split(exec);
    k.a.push2(if kind == AtomicKind::CmpSt { ds2(opcode, V_R, 57, V_A, V_B, 0) } else { ds(opcode, V_R, 57, V_A, 0) });
    k.a.wait();
    k.full_exec();
    k.a.push(sopp(S_BARRIER, 0));
    k.a.push2(ds(DS_READ_B32, 61, 57, 0, 0));
    k.a.wait();
    k.store(V_R, format!("{name} olds {exec:#018x}"));
    k.store(61, format!("{name} final {exec:#018x}"));
}

fn emit_lds_oob(k: &mut K, rng: &mut SplitMix64) {
    k.a.v_mov_lit(58, 2040);
    k.a.lit(vop1(V_MOV_B32, 56, LITERAL), 0x600d_f00d);
    k.a.push(vopc(V_CMP_EQ_U32, int(0), 0));
    k.a.push(sop1(S_AND_SAVEEXEC_B64, 30, VCC_LO));
    k.a.push2(ds(DS_WRITE_B32, 0, 58, 56, 0));
    k.a.push2(ds(DS_WRITE_B32, 0, 58, 56, 4));
    k.a.push(sop1(S_MOV_B64, EXEC_LO, 30));
    k.a.wait();
    k.a.push(sopp(S_BARRIER, 0));
    load_array(k, V_A, LDS_ARG0, rng.below(LANES as u32));
    k.a.wait();
    for (addr, name) in [(2052u32, "2052"), (2048, "2048")] {
        k.a.v_mov_lit(57, addr);
        preload(k, V_R);
        k.a.push2(ds(DS_ADD_RTN_U32, V_R, 57, V_A, 0));
        k.a.wait();
        k.store(V_R, format!("ds_add_rtn_u32 oob addr {name} returns 0"));
        k.a.push2(ds(DS_WRITE_B32, 0, 57, V_A, 0));
        k.a.wait();
    }
    k.a.push(sopp(S_BARRIER, 0));
    for (addr, name) in [(2044u32, "in-bounds 2044 intact"), (2040, "in-bounds 2040 intact"), (2048, "oob read 2048 returns 0"), (2052, "oob read 2052 returns 0")] {
        k.a.v_mov_lit(57, addr);
        preload(k, 62);
        k.a.push2(ds(DS_READ_B32, 62, 57, 0, 0));
        k.a.wait();
        k.store(62, format!("ds_read_b32 {name}"));
    }
}

fn lds_arrays(rng: &mut SplitMix64, edge_pct: u32) -> Arrays {
    let mut arrays = [[0u32; LANES]; ARRAYS];
    arrays[LDS_INIT] = fill(rng, edge_pct, &EDGE_U32, u32_word);
    let init = arrays[LDS_INIT][0];
    arrays[LDS_ARG1] = fill(rng, edge_pct, &EDGE_U32, u32_word);
    for i in 0..LANES {
        arrays[LDS_ARG0][i] = match rng.below(4) {
            0 => init,
            1 => arrays[LDS_ARG1][(i + 1) % LANES],
            _ => u32_word(rng),
        };
    }
    arrays
}

fn lds_policies(slots: &[LdsSlot], arrays: &Arrays, total: usize) -> Vec<SlotPolicy> {
    let mut out = vec![SlotPolicy::Exact; total];
    let init = arrays[LDS_INIT][0];
    for s in slots {
        let mut active_lanes: Vec<usize> = Vec::new();
        let mut args: Vec<(u32, u32)> = Vec::new();
        let mut prior_inactive: Vec<(usize, u32)> = Vec::new();
        for t in 0..LANES {
            if s.exec >> (t & 63) & 1 == 1 {
                active_lanes.push(t);
                let (d0, d1) = (arrays[LDS_ARG0][(t + s.rot[0] as usize) & (LANES - 1)], arrays[LDS_ARG1][(t + s.rot[1] as usize) & (LANES - 1)]);
                args.push((d0, if s.kind == AtomicKind::CmpSt { d1 } else { 0 }));
            } else {
                prior_inactive.push((t, canary(t)));
            }
        }
        let allowed: Option<Vec<u32>> = match s.kind {
            AtomicKind::WrXchg => Some(args.iter().map(|a| a.0).collect()),
            AtomicKind::CmpSt => Some(std::iter::once(init).chain(args.iter().map(|a| a.1)).collect()),
            _ => None,
        };
        out[s.olds] = SlotPolicy::Atomic(AtomicCheck { kind: s.kind, init, active_lanes, args, final_slot: s.olds + 1, prior_inactive });
        if let Some(bits) = allowed {
            out[s.olds + 1] = SlotPolicy::Float32((0..LANES).map(|_| Float32Expect { allowed_bits: bits.clone(), allow_nan: false }).collect());
        }
    }
    out
}

fn lds_kernel(rng: &mut SplitMix64, name: &'static str, kinds: &[AtomicKind], with_oob: bool) -> Plan {
    let mut k = kernel_start();
    let mut slots = Vec::new();
    for (idx, &kind) in kinds.iter().enumerate() {
        let (olds, exec) = (k.slots.len(), rand_exec(rng));
        let rot = [rng.below(LANES as u32), rng.below(LANES as u32)];
        emit_lds_atomic(&mut k, idx, kind, exec, rot);
        slots.push(LdsSlot { kind, exec, rot, olds });
    }
    if with_oob {
        emit_lds_oob(&mut k, rng);
    }
    let total = k.slots.len();
    let arrays = [lds_arrays(rng, 60), lds_arrays(rng, 20)];
    let variants = vec![variant("edge-heavy", [0; 4], &arrays[0]), variant("random-heavy", [0; 4], &arrays[1])];
    let must: Vec<&'static str> = kinds.iter().map(|&kd| lds_kind(kd).1).chain(["ds_write_b32", "ds_read_b32", "s_barrier"]).collect();
    let kernel = k.kernel(name, LANES as u32, LDS_BYTES, variants, must);
    let policies = arrays.iter().map(|a| lds_policies(&slots, a, total)).collect();
    Plan { kernel, policies }
}

fn lds_plans(rng: &mut SplitMix64) -> Vec<Plan> {
    vec![
        lds_kernel(rng, "fuzz_lds_atomics_a", &[AtomicKind::Add, AtomicKind::Sub, AtomicKind::WrXchg, AtomicKind::CmpSt, AtomicKind::Or, AtomicKind::And], true),
        lds_kernel(rng, "fuzz_lds_atomics_b", &[AtomicKind::Xor, AtomicKind::MinU, AtomicKind::MaxU, AtomicKind::MinI, AtomicKind::MaxI, AtomicKind::Add], false),
    ]
}

type Builder = fn(&mut SplitMix64) -> Vec<Plan>;

const FAMILIES: [(&str, u64, Builder); 6] = [
    ("carry64", 1, carry_plans),
    ("oob_select3", 2, oob_plans),
    ("float_f32_f16", 3, float_plans),
    ("bitfield_shift", 4, bitfield_plans),
    ("cross_lane", 5, cross_lane_plans),
    ("lds_atomics", 6, lds_plans),
];

fn run_family(index: usize) {
    let (name, tag, build) = FAMILIES[index];
    let (_guard, mut rng) = SeedGuard::start(name, tag);
    for plan in build(&mut rng) {
        check_with_policy(&plan.kernel, &plan.policies);
    }
}

pub fn run_fuzz_carry64() {
    run_family(0);
}

pub fn run_fuzz_oob_select3() {
    run_family(1);
}

pub fn run_fuzz_float_f32_f16() {
    run_family(2);
}

pub fn run_fuzz_bitfield_shift() {
    run_family(3);
}

pub fn run_fuzz_cross_lane() {
    run_family(4);
}

pub fn run_fuzz_lds_atomics() {
    run_family(5);
}

pub fn run_fuzz_oob_negative_view_fails_closed() {
    let (_guard, mut rng) = SeedGuard::start("oob_select3_negative_view", 7);
    let k = oob_negative_view_kernel(&mut rng);
    check_with_refusals(&k, &[(32, NEGATIVE_VIEW_REFUSAL), (64, NEGATIVE_VIEW_REFUSAL)]);
}

pub fn all_fuzz_kernels_decode_cleanly() {
    for (name, tag, build) in FAMILIES {
        let (_guard, mut rng) = SeedGuard::start(name, tag);
        for plan in build(&mut rng) {
            assert_decodes(&plan.kernel);
        }
    }
    let (_guard, mut rng) = SeedGuard::start("oob_select3_negative_view", 7);
    assert_decodes(&oob_negative_view_kernel(&mut rng));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mtbuf_half_only_signaling_nans_may_change_the_quiet_bit() {
        for (h, bits) in [(0x7c01, 0x7f80_2000), (0xfd55, 0xffaa_a000)] {
            let expect = mtbuf_half_expect(h);
            assert!(!expect.allow_nan);
            assert_eq!(expect.allowed_bits, [bits, bits | 0x0040_0000]);
            assert!(!expect.matches(bits ^ 0x8000_0000));
            assert!(!expect.matches(bits ^ 0x0000_4000));
            assert!(!expect.matches(0x7fff_ffff));
        }
        for (h, bits) in [(0x7e01, 0x7fc0_2000), (0xffff, 0xffff_e000), (0x7c00, 0x7f80_0000), (0x8000, 0x8000_0000), (1, 0x3380_0000)] {
            let expect = mtbuf_half_expect(h);
            assert!(!expect.allow_nan);
            assert_eq!(expect.allowed_bits, [bits]);
        }
    }

    #[test]
    fn seed_accepts_hex_and_decimal() {
        assert_eq!(parse_seed("0x5244_4E41_325F_4953"), Some(DEFAULT_SEED));
        assert_eq!(parse_seed(" 42 "), Some(42));
        assert_eq!(parse_seed("0xzz"), None);
    }

    #[test]
    fn splitmix_matches_the_published_first_outputs() {
        let mut r = SplitMix64::new(0);
        assert_eq!(r.next_u64(), 0xe220_a839_7b1d_cdaf);
        assert_eq!(r.next_u64(), 0x6e78_9e6a_a1b9_65f4);
    }

    #[test]
    fn f16_rounding_is_single_and_ties_to_even() {
        assert_eq!(f64_to_f16_rne(1.0), 0x3c00);
        assert_eq!(f64_to_f16_rne(1.0 + 2f64.powi(-11)), 0x3c00);
        assert_eq!(f64_to_f16_rne(1.0 + 2f64.powi(-11) + 2f64.powi(-30)), 0x3c01);
        assert_eq!(f64_to_f16_rne(65519.0), 0x7bff);
        assert_eq!(f64_to_f16_rne(65520.0), 0x7c00);
        assert_eq!(f64_to_f16_rne(2f64.powi(-25)), 0x0000);
        assert_eq!(f64_to_f16_rne(2f64.powi(-25) * 1.0000001), 0x0001);
        assert_eq!(f64_to_f16_rne(-0.0), 0x8000);
        assert!(EDGE_F16.iter().filter(|&&h| !is_nan16(h) && h & 0x7fff != 0x7c00).all(|&h| f64_to_f16_rne(f16_to_f64(h)) == h));
    }

    #[test]
    fn double_rounding_triples_separate_fused_from_f32_intermediate() {
        let triples = double_rounding_triples();
        assert!(triples.len() >= 2);
        for &(a, b, c) in triples {
            let naive = f64_to_f16_rne(f64::from(f16_to_f64(a) as f32 * f16_to_f64(b) as f32 + f16_to_f64(c) as f32));
            assert_ne!(naive, f16_fma_exact(a, b, c), "{a:#06x} {b:#06x} {c:#06x}");
        }
    }

    #[test]
    fn f32_legal_sets_keep_signed_zero_unless_flushed_or_clamped() {
        assert_eq!(f32_legal_expect(F32Op::Add, 0x8000_0000, 0x8000_0000, 0, 0, 0, 0, false).allowed_bits, vec![0x8000_0000]);
        assert_eq!(f32_legal_expect(F32Op::Add, 0x8000_0000, 0, 0, 0, 0, 0, false).allowed_bits, vec![0]);
        let clamped = f32_legal_expect(F32Op::Mul, 0x8000_0000, 0x3f80_0000, 0, 0, 0, 0, true);
        assert!(clamped.allowed_bits.contains(&0) && clamped.allowed_bits.contains(&0x8000_0000));
        let nan_clamp = f32_legal_expect(F32Op::Add, 0x7fc0_0000, 0x3f80_0000, 0, 0, 0, 0, true);
        assert_eq!((nan_clamp.allowed_bits, nan_clamp.allow_nan), (vec![0], false));
        let flushed = f32_legal_expect(F32Op::Add, 0x0000_0001, 0, 0, 0, 0, 0, false);
        assert!(flushed.allowed_bits.contains(&1) && flushed.allowed_bits.contains(&0));
        assert!(flushed.matches_under(crate::oracle::FloatCompare::NvObservation, 0));
        assert!(flushed.matches_under(crate::oracle::FloatCompare::NvObservation, 1), "W5A NvObservation keeps the exact unflushed f32 denormal");
        assert!(!flushed.matches_under(crate::oracle::FloatCompare::NvObservation, 2), "a subnormal outside the legal set still fails");
        assert!(!flushed.matches_under(crate::oracle::FloatCompare::Strict, 2));
    }

    #[test]
    fn omod_zero_allows_either_sign_and_med3_nan_follows_min3() {
        let mut z32 = f32_legal_expect(F32Op::Mul, 0x8000_0000, 0x3f80_0000, 0, 0, 0, 1, false).allowed_bits;
        z32.sort_unstable();
        assert_eq!(z32, vec![0, 0x8000_0000]);
        let med = |a: f32, b: f32, c: f32| f32_legal_expect(F32Op::Med3, a.to_bits(), b.to_bits(), c.to_bits(), 0, 0, 0, false).allowed_bits;
        let nan = f32::NAN;
        assert!(med(nan, 5.0, nan).contains(&5f32.to_bits()));
        assert!(med(5.0, nan, nan).contains(&5f32.to_bits()));
        assert!(med(nan, nan, 5.0).contains(&5f32.to_bits()));
        let mixed = med(nan, 5.0, 2.0);
        assert!(mixed.contains(&2f32.to_bits()) && !mixed.contains(&5f32.to_bits()), "{mixed:x?}");
    }

    #[test]
    fn f32_modifiers_apply_abs_before_neg_then_omod_then_clamp() {
        let e = f32_legal_expect(F32Op::Add, 0xbf80_0000, 0, 0, 1, 1, 1, false);
        assert_eq!(e.allowed_bits, vec![0xc000_0000]);
        let c = f32_legal_expect(F32Op::Add, 0x3f80_0000, 0x3f80_0000, 0, 0, 0, 1, true);
        assert_eq!(c.allowed_bits, vec![0x3f80_0000]);
    }

    #[test]
    fn f16_expect_pins_the_untouched_half_and_destination() {
        let prior = 0xcafe_babe;
        let lo = f16_legal_expect(F16Op::Add, 0x3c00, 0x3c00, 0, prior, 0, 0, 0, false);
        assert_eq!((lo.hi_dst, lo.prior_untouched, lo.written.allowed_bits.clone()), (false, 0xcafe, vec![0x4000]));
        let hi = f16_legal_expect(F16Op::Add, 0x3c00, 0x3c00, 0, prior, 0, 0, 0b1000, false);
        assert_eq!((hi.hi_dst, hi.prior_untouched), (true, 0xbabe));
        assert!(hi.matches(0x4000_babe) && !hi.matches(0x4000_babf));
    }

    #[test]
    fn nv_observation_takes_the_canonical_nan_only_on_nan_payload_rows() {
        use super::super::oracle::{FloatCompare, NV_CANONICAL_NAN16, NV_CANONICAL_NAN32};
        let (nv, strict) = (FloatCompare::NvObservation, FloatCompare::Strict);
        // F441: a NaN-looking word that is not an f32 ALU result keeps its bits under every policy.
        let payload = mtbuf_half_expect(0x7e01);
        assert!(!payload.matches_under(strict, NV_CANONICAL_NAN32) && !payload.matches_under(nv, NV_CANONICAL_NAN32), "format conversions are not relaxed");
        let cvt = f32_legal_expect(F32Op::CvtI32, 0xbf80_0000, 0, 0, 0, 0, 0, false);
        assert_eq!(cvt.allowed_bits, vec![0xffff_ffff]);
        assert!(cvt.matches_under(nv, 0xffff_ffff) && !cvt.matches_under(nv, NV_CANONICAL_NAN32), "CvtI32(-1.0) = -1, never i32::MAX");
        let untouched = Float16Expect { hi_dst: false, prior_untouched: 0x1234, written: HalfExpect::exact(0x7e01) };
        assert!(!untouched.matches_under(nv, 0x1234_0000 | u32::from(NV_CANONICAL_NAN16)), "an inactive lane's prior half is not a NaN-payload row");
        let one = 0x3f80_0000;
        let normal = f32_legal_expect(F32Op::Add, one, one, 0, 0, 0, 0, false);
        assert!(!normal.matches_under(nv, NV_CANONICAL_NAN32) && !normal.matches_under(nv, 0x4000_0001));
        let neg_zero = f32_legal_expect(F32Op::Mul, 0x8000_0000, one, 0, 0, 0, 0, false);
        assert!(!neg_zero.matches_under(nv, 0) && neg_zero.matches_under(nv, 0x8000_0000), "-0 keeps its sign");
        let inf = f32_legal_expect(F32Op::Mul, 0x7f00_0000, 0x7f00_0000, 0, 0, 0, 0, false);
        assert!(!inf.matches_under(nv, 0x7f7f_ffff) && !inf.matches_under(nv, NV_CANONICAL_NAN32));
        let clamped = f32_legal_expect(F32Op::Add, one, one, 0, 0, 0, 0, true);
        assert!(!clamped.matches_under(nv, 0x4000_0000) && clamped.matches_under(nv, one));

        let prior = 0x1234_5678;
        let add_qnan = f16_legal_expect(F16Op::Add, 0x7e55, 0x3c00, 0, prior, 0, 0, 0, false);
        let canon = 0x1234_0000 | u32::from(NV_CANONICAL_NAN16);
        assert!(!add_qnan.matches_under(strict, canon) && add_qnan.matches_under(nv, canon));
        assert!(!add_qnan.matches_under(nv, 0x1235_0000 | u32::from(NV_CANONICAL_NAN16)), "the untouched half stays exact");
        let add_normal = f16_legal_expect(F16Op::Add, 0x3c00, 0x3c00, 0, prior, 0, 0, 0, false);
        assert!(!add_normal.matches_under(nv, canon));
    }

    #[test]
    fn policy_failure_relaxes_a_device_nan_lane_only_under_nv_observation() {
        use super::super::oracle::{FloatCompare, NV_CANONICAL_NAN16, policy_failure, reference};
        let mut rng = family_rng(DEFAULT_SEED, 3);
        let plans = float_plans(&mut rng);
        let (plan, vi, s, t) = plans
            .iter()
            .find_map(|p| {
                p.policies.iter().enumerate().find_map(|(vi, slots)| {
                    slots.iter().enumerate().find_map(|(s, pol)| match pol {
                        SlotPolicy::Float16(exps) => exps.iter().position(|e| e.written.allowed_bits.iter().all(|&h| is_nan16(h) && h != NV_CANONICAL_NAN16)).map(|t| (p, vi, s, t)),
                        _ => None,
                    })
                })
            })
            .expect("a float plan with a payload-NaN f16 lane");
        let SlotPolicy::Float16(exps) = &plan.policies[vi][s] else { unreachable!() };
        let mut mem = reference(&plan.kernel, &plan.kernel.variants[vi]);
        let at = (IN_WORDS + s * super::super::kernels::STRIDE + t) * 4;
        let word = u32::from_le_bytes(mem[at..at + 4].try_into().unwrap());
        let canon = if exps[t].hi_dst { (word & 0xffff) | u32::from(NV_CANONICAL_NAN16) << 16 } else { (word & 0xffff_0000) | u32::from(NV_CANONICAL_NAN16) };
        mem[at..at + 4].copy_from_slice(&canon.to_le_bytes());
        let policy = &plan.policies[vi][s];
        assert!(policy_failure(&plan.kernel, s, policy, FloatCompare::Strict, &mem).is_some());
        assert_eq!(policy_failure(&plan.kernel, s, policy, FloatCompare::NvObservation, &mem), None);
        mem[at..at + 4].copy_from_slice(&(canon ^ 1).to_le_bytes());
        assert!(policy_failure(&plan.kernel, s, policy, FloatCompare::NvObservation, &mem).is_some(), "a non-canonical NaN is still wrong");
    }

    #[test]
    fn f16_expect_enforces_exact_nan_payloads_and_rejects_wrong_payloads() {
        let prior = 0x1234_5678;
        let add_qnan = f16_legal_expect(F16Op::Add, 0x7e55, 0x3c00, 0, prior, 0, 0, 0, false);
        assert_eq!(add_qnan.written.allowed_bits, vec![0x7e55]);
        assert!(add_qnan.matches(0x1234_7e55));
        assert!(!add_qnan.matches(0x1234_7e54));
        assert!(!add_qnan.matches(0x1234_7e00));
        assert!(!add_qnan.matches(0x1234_fe55));
        assert!(!add_qnan.matches(0x1235_7e55));

        let add_snan = f16_legal_expect(F16Op::Add, 0x7c01, 0x3c00, 0, prior, 0, 0, 0, false);
        assert_eq!(add_snan.written.allowed_bits, vec![0x7c01, 0x7e01]);
        assert!(add_snan.matches(0x1234_7c01) && add_snan.matches(0x1234_7e01));
        assert!(!add_snan.matches(0x1234_7e00) && !add_snan.matches(0x1234_7c02));

        let sub_rhs_nan = f16_legal_expect(F16Op::Sub, 0x3c00, 0x7e42, 0, prior, 0, 0, 0, false);
        assert_eq!(sub_rhs_nan.written.allowed_bits, vec![0xfe42]);
        assert!(sub_rhs_nan.matches(0x1234_fe42));
        assert!(!sub_rhs_nan.matches(0x1234_7e42));
        assert!(!sub_rhs_nan.matches(0x1234_fe00));

        let sub_mods = f16_legal_expect(F16Op::Sub, 0x0000_fe55, 0x7e11_0000, 0, prior, 0b01, 0b01, 0b1010, false);
        assert_eq!(sub_mods.written.allowed_bits, vec![0xfe55]);
        assert!(sub_mods.matches(0xfe55_5678));
        assert!(!sub_mods.matches(0x7e55_5678));

        let fma_mul_inv_over_z = f16_legal_expect(F16Op::Fma, 0x0000, 0x7c00, 0x7e42, prior, 0, 0, 0, false);
        assert_eq!(fma_mul_inv_over_z.written.allowed_bits, vec![0xfe00]);
        assert!(fma_mul_inv_over_z.matches(0x1234_fe00));
        assert!(!fma_mul_inv_over_z.matches(0x1234_7e42) && !fma_mul_inv_over_z.matches(0x1234_7e00));

        let fma_z_nan = f16_legal_expect(F16Op::Fma, 0x3c00, 0x7c00, 0x7e42, prior, 0, 0, 0, false);
        assert_eq!(fma_z_nan.written.allowed_bits, vec![0x7e42]);
        assert!(fma_z_nan.matches(0x1234_7e42) && !fma_z_nan.matches(0x1234_fe00));

        let fma_x_over_z = f16_legal_expect(F16Op::Fma, 0x7e11, 0x7c00, 0x7e42, prior, 0, 0, 0, false);
        assert_eq!(fma_x_over_z.written.allowed_bits, vec![0x7e11]);
        assert!(fma_x_over_z.matches(0x1234_7e11) && !fma_x_over_z.matches(0x1234_7e42));

        let fma_add_inv = f16_legal_expect(F16Op::Fma, 0x3c00, 0x7c00, 0xfc00, prior, 0, 0, 0, false);
        assert_eq!(fma_add_inv.written.allowed_bits, vec![0xfe00]);
        assert!(fma_add_inv.matches(0x1234_fe00) && !fma_add_inv.matches(0x1234_7e00));

        let mul_inv = f16_legal_expect(F16Op::Mul, 0x0000, 0x7c00, 0, prior, 0, 0, 0, false);
        assert_eq!(mul_inv.written.allowed_bits, vec![0xfe00]);
        assert!(mul_inv.matches(0x1234_fe00));
        assert!(!mul_inv.matches(0x1234_7e00) && !mul_inv.matches(0x1234_7e01) && !mul_inv.matches(0x1234_fe01));

        let clamped = f16_legal_expect(F16Op::Add, 0x7e55, 0x3c00, 0, prior, 0, 0, 0, true);
        assert_eq!(clamped.written.allowed_bits, vec![0x0000]);
        assert!(clamped.matches(0x1234_0000) && !clamped.matches(0x1234_7e55));

        let min_qnan_num = f16_legal_expect(F16Op::Min, 0x7e55, 0x3c00, 0, prior, 0, 0, 0, false);
        assert_eq!(min_qnan_num.written.allowed_bits, vec![0x3c00]);
        assert!(!min_qnan_num.matches(0x1234_7e55) && !min_qnan_num.matches(0x1234_7e00));

        let min_snan_num = f16_legal_expect(F16Op::Min, 0x7c01, 0x3c00, 0, prior, 0, 0, 0, false);
        assert_eq!(min_snan_num.written.allowed_bits, vec![0x3c00, 0x7e01]);
        assert!(min_snan_num.matches(0x1234_3c00) && min_snan_num.matches(0x1234_7e01));
        assert!(!min_snan_num.matches(0x1234_7e00) && !min_snan_num.matches(0x1234_7e02) && !min_snan_num.matches(0x1234_7c01));

        let max_both_qnan = f16_legal_expect(F16Op::Max, 0x7e11, 0x7e22, 0, prior, 0, 0, 0, false);
        assert_eq!(max_both_qnan.written.allowed_bits, vec![0x7e11]);
        assert!(max_both_qnan.matches(0x1234_7e11));
        assert!(!max_both_qnan.matches(0x1234_7e22) && !max_both_qnan.matches(0x1234_7e00) && !max_both_qnan.matches(0x1234_fe00) && !max_both_qnan.matches(0x1234_fe11) && !max_both_qnan.matches(0x1234_7fff));

        let min_both_snan = f16_legal_expect(F16Op::Min, 0x7c01, 0x7c02, 0, prior, 0, 0, 0, false);
        assert_eq!(min_both_snan.written.allowed_bits, vec![0x7c01, 0x7e01]);
        assert!(min_both_snan.matches(0x1234_7c01) && min_both_snan.matches(0x1234_7e01));
        assert!(!min_both_snan.matches(0x1234_7c02) && !min_both_snan.matches(0x1234_7e02) && !min_both_snan.matches(0x1234_7e00));

        let max_both_clamp = f16_legal_expect(F16Op::Max, 0x7e11, 0x7e22, 0, prior, 0, 0, 0, true);
        assert_eq!(max_both_clamp.written.allowed_bits, vec![0x0000]);
        assert!(max_both_clamp.matches(0x1234_0000) && !max_both_clamp.matches(0x1234_7e11));

        let cvt = f16_legal_expect(F16Op::CvtF16F32, 0x7fc1_2345, 0, 0, prior, 0, 1, 0b1000, false);
        assert_eq!(cvt.written.allowed_bits, vec![0xfe09]);
        assert!(cvt.matches(0xfe09_5678));
        assert!(!cvt.matches(0x7e09_5678) && !cvt.matches(0x7e00_5678) && !cvt.matches(0xfe08_5678));

        let cvt_clamp = f16_legal_expect(F16Op::CvtF16F32, 0x7fc1_2345, 0, 0, prior, 0, 0, 0, true);
        assert_eq!(cvt_clamp.written.allowed_bits, vec![0x0000]);
        assert!(!cvt_clamp.matches(0x1234_7e09));

        let ieee0_dx1 = RdnaF16Mode { ieee: false, dx10_clamp: true };
        let ieee1_dx1 = RdnaF16Mode { ieee: true, dx10_clamp: true };
        let ieee0_dx0 = RdnaF16Mode { ieee: false, dx10_clamp: false };
        let ieee1_dx0 = RdnaF16Mode { ieee: true, dx10_clamp: false };

        for op in [F16Op::Min, F16Op::Max] {
            let m0 = f16_legal_expect_mode(op, 0x7e11, 0x7c02, 0, prior, 0, 0, 0, false, ieee0_dx1);
            assert_eq!(m0.written.allowed_bits, vec![0x7e11]);
            assert!(m0.matches(0x1234_7e11) && !m0.matches(0x1234_7e02) && !m0.matches(0x1234_7c02) && !m0.matches(0x1234_7e00));

            let m1 = f16_legal_expect_mode(op, 0x7e11, 0x7c02, 0, prior, 0, 0, 0, false, ieee1_dx1);
            assert_eq!(m1.written.allowed_bits, vec![0x7e02]);
            assert!(m1.matches(0x1234_7e02) && !m1.matches(0x1234_7e11) && !m1.matches(0x1234_7c02) && !m1.matches(0x1234_7e00));

            let both = f16_legal_expect(op, 0x7e11, 0x7c02, 0, prior, 0, 0, 0, false);
            assert_eq!(both.written.allowed_bits, vec![0x7e11, 0x7e02]);
            assert!(both.matches(0x1234_7e11) && both.matches(0x1234_7e02));
            assert!(!both.matches(0x1234_7c02) && !both.matches(0x1234_7e22) && !both.matches(0x1234_7e00) && !both.matches(0x1234_fe00));

            let snan_num_0 = f16_legal_expect_mode(op, 0x7c01, 0x3c00, 0, prior, 0, 0, 0, false, ieee0_dx1);
            assert_eq!(snan_num_0.written.allowed_bits, vec![0x3c00]);
            assert!(!snan_num_0.matches(0x1234_7e01) && !snan_num_0.matches(0x1234_7c01));

            let snan_num_1 = f16_legal_expect_mode(op, 0x7c01, 0x3c00, 0, prior, 0, 0, 0, false, ieee1_dx1);
            assert_eq!(snan_num_1.written.allowed_bits, vec![0x7e01]);
            assert!(!snan_num_1.matches(0x1234_3c00) && !snan_num_1.matches(0x1234_7c01));

            assert_eq!(f16_legal_expect_mode(op, 0x7e11, 0x7c02, 0, prior, 0, 0, 0, true, ieee0_dx1).written.allowed_bits, vec![0x0000]);
            assert_eq!(f16_legal_expect_mode(op, 0x7e11, 0x7c02, 0, prior, 0, 0, 0, true, ieee1_dx1).written.allowed_bits, vec![0x0000]);
            assert_eq!(f16_legal_expect_mode(op, 0x7e11, 0x7c02, 0, prior, 0, 0, 0, true, ieee0_dx0).written.allowed_bits, vec![0x7e11]);
            assert_eq!(f16_legal_expect_mode(op, 0x7e11, 0x7c02, 0, prior, 0, 0, 0, true, ieee1_dx0).written.allowed_bits, vec![0x7e02]);
            assert_eq!(f16_legal_expect_mode(op, 0x7c01, 0x3c00, 0, prior, 0, 0, 0, true, ieee0_dx0).written.allowed_bits, vec![0x3c00]);
            assert_eq!(f16_legal_expect_mode(op, 0x7c01, 0x3c00, 0, prior, 0, 0, 0, true, ieee1_dx0).written.allowed_bits, vec![0x7e01]);
        }

        assert_eq!(f16_legal_expect_mode(F16Op::Add, 0x7e55, 0x3c00, 0, prior, 0, 0, 0, true, ieee0_dx1).written.allowed_bits, vec![0x0000]);
        assert_eq!(f16_legal_expect_mode(F16Op::Add, 0x7e55, 0x3c00, 0, prior, 0, 0, 0, true, ieee0_dx0).written.allowed_bits, vec![0x7e55]);
        assert_eq!(f16_legal_expect_mode(F16Op::Add, 0x7c01, 0x3c00, 0, prior, 0, 0, 0, true, ieee0_dx0).written.allowed_bits, vec![0x7c01]);
        assert_eq!(f16_legal_expect_mode(F16Op::Add, 0x7c01, 0x3c00, 0, prior, 0, 0, 0, true, ieee1_dx0).written.allowed_bits, vec![0x7e01]);
        assert_eq!(f16_legal_expect_mode(F16Op::Mul, 0x0000, 0x7c00, 0, prior, 0, 0, 0, true, ieee0_dx0).written.allowed_bits, vec![0xfe00]);
        assert_eq!(f16_legal_expect_mode(F16Op::Mul, 0x0000, 0x7c00, 0, prior, 0, 0, 0, true, ieee0_dx1).written.allowed_bits, vec![0x0000]);
        assert_eq!(f16_legal_expect_mode(F16Op::CvtF16F32, 0x7fc1_2345, 0, 0, prior, 0, 0, 0, true, ieee0_dx0).written.allowed_bits, vec![0x7e09]);
        assert_eq!(f16_legal_expect_mode(F16Op::CvtF16F32, 0x7fc1_2345, 0, 0, prior, 0, 0, 0, true, ieee1_dx0).written.allowed_bits, vec![0x7e09]);
        assert_eq!(f16_legal_expect_mode(F16Op::CvtF16F32, 0x7fc1_2345, 0, 0, prior, 0, 0, 0, true, ieee1_dx1).written.allowed_bits, vec![0x0000]);
    }

    #[test]
    fn float_fuzz_plans_reference_satisfies_exact_f16_nan_policies() {
        let mut rng = family_rng(DEFAULT_SEED, 3);
        let plans = float_plans(&mut rng);
        let mut f16_slots = 0usize;
        let mut nan_lanes = 0usize;
        for plan in &plans {
            for (vi, variant) in plan.kernel.variants.iter().enumerate() {
                let mem = super::super::oracle::reference(&plan.kernel, variant);
                for (s, policy) in plan.policies[vi].iter().enumerate() {
                    if let SlotPolicy::Float16(exps) = policy {
                        f16_slots += 1;
                        nan_lanes += exps.iter().filter(|e| e.written.allowed_bits.iter().any(|&h| is_nan16(h))).count();
                    }
                    if let Some(why) = super::super::oracle::policy_failure(&plan.kernel, s, policy, super::super::oracle::FloatCompare::Strict, &mem) {
                        panic!("{} [{}] slot `{}` failed reference policy check:\n{why}", plan.kernel.name, variant.name, plan.kernel.slots[s]);
                    }
                }
            }
        }
        assert!(f16_slots > 0 && nan_lanes > 0, "expected f16 slots ({f16_slots}) and NaN lanes ({nan_lanes})");
    }

    #[test]
    fn swizzle_validity_matches_quad_and_butterfly_sources() {
        assert!(swizzle_reads_only_active(u64::MAX, 0x8000 | quad_ctrl([3, 2, 1, 0])));
        assert!(!swizzle_reads_only_active(0x5555_5555_5555_5555, 0x8000 | quad_ctrl([1, 0, 3, 2])));
        assert!(swizzle_reads_only_active(0x0f0f_0f0f_0f0f_0f0f, 0x8000 | quad_ctrl([3, 2, 1, 0])));
    }

    #[test]
    fn exec_masks_are_nonempty_and_cover_the_empty_low_half() {
        let mut rng = SplitMix64::new(DEFAULT_SEED);
        assert!((0..2000).all(|_| rand_exec(&mut rng) != 0));
        let masks = cross_lane_masks(&mut rng, 8);
        assert!(masks.iter().any(|&m| m & 0xffff_ffff == 0 && m != 0));
    }

    #[test]
    fn every_fuzz_kernel_decodes_and_translates_on_both_wave_widths() {
        use super::super::oracle::{spirv_val, translate};
        let mut failures = Vec::new();
        for (name, tag, build) in FAMILIES {
            let mut rng = family_rng(DEFAULT_SEED, tag);
            for plan in build(&mut rng) {
                let k = &plan.kernel;
                let bytes: Vec<u8> = k.code.iter().flat_map(|w| w.to_le_bytes()).collect();
                let decoded = vesuvite_shader::gfx10::decode(&bytes).unwrap_or_else(|e| panic!("{name}/{}: cannot decode: {e:?}", k.name));
                for want in &k.must_decode {
                    if !decoded.iter().any(|i| i.name() == Some(*want)) {
                        failures.push(format!("{name}/{}: does not encode {want}", k.name));
                    }
                }
                for wave in [32, 64] {
                    match translate(k, wave) {
                        Err(e) => failures.push(format!("{name}/{} wave{wave}: translation failed: {e}", k.name)),
                        Ok(shader) => {
                            if let Err(e) = spirv_val(shader.spirv_bytes()) {
                                failures.push(format!("{name}/{} wave{wave}: spirv-val: {e}", k.name));
                            }
                        }
                    }
                }
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }

    #[test]
    fn oob_stores_reserve_distinct_slots_and_preserve_inputs() {
        let mut rng = family_rng(DEFAULT_SEED, 2);
        let mut k = kernel_start();
        let cases = oob_store_cases(&mut k, &mut rng);
        assert_eq!(cases.len(), 4);
        assert_eq!(k.slots.len(), cases.len());
        for (i, case) in cases.iter().enumerate() {
            let Disp::Add(base) = case.disp else { panic!("expected an output slot") };
            assert_eq!(base as usize, (IN_WORDS + i * STRIDE) * 4);
            assert!(case.d2 as usize <= STRIDE * 4);
        }
        let stores = oob_plans(&mut rng).pop().unwrap().kernel;
        assert_eq!(stores.slots.len(), 2 * cases.len());
        let inputs = IN_WORDS * 4;
        let readbacks = inputs + cases.len() * STRIDE * 4;
        for variant in &stores.variants {
            let before = stores.memory(variant);
            let after = super::super::oracle::reference(&stores, variant);
            assert_eq!(&after[..inputs], &before[..inputs]);
            assert_ne!(&after[inputs..readbacks], &before[inputs..readbacks]);
            assert_ne!(&after[readbacks..], &before[readbacks..]);
        }
    }

    #[test]
    fn negative_view_displacement_is_refused_on_both_wave_widths() {
        use super::super::oracle::translate;
        let k = oob_negative_view_kernel(&mut SplitMix64::new(DEFAULT_SEED));
        let bytes: Vec<u8> = k.code.iter().flat_map(|w| w.to_le_bytes()).collect();
        let decoded = vesuvite_shader::gfx10::decode(&bytes).expect("decodes");
        assert!(k.must_decode.iter().all(|want| decoded.iter().any(|i| i.name() == Some(*want))));
        for wave in [32, 64] {
            let err = translate(&k, wave).err().unwrap_or_else(|| panic!("wave{wave}: vesuvite_shader now translates a negative view displacement; fold it into the load kernel"));
            assert!(err.contains(NEGATIVE_VIEW_REFUSAL), "wave{wave}: {err}");
        }
    }

    #[test]
    fn every_family_builds_a_consistent_plan() {
        for (name, tag, build) in FAMILIES {
            let mut rng = family_rng(DEFAULT_SEED, tag);
            for plan in build(&mut rng) {
                assert_eq!(plan.policies.len(), plan.kernel.variants.len(), "{name}");
                assert!(plan.policies.iter().all(|p| p.len() == plan.kernel.slots.len()), "{name} {}", plan.kernel.name);
            }
        }
    }
}
