//! Real-corpus dual-GPU differential runner: console wave64 compute programs from `created-shaders.bin`, translated at each GPU's wave width, bound to per-hash heap/root fixtures and run side by side; RADV also runs the wave32 module as a same-hardware control.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use ash::vk;
use vesuvite_shader::emit::{
    LOOP_REPORT_ENTRIES, LoopReportReason, StaticSampler, USER_GROUP_BASE, USER_MEMORY_BASE, USER_QUAD_MASK, USER_VIEW_BIAS, UserData, loop_report_read_with_reason,
};
use vesuvite_shader::emit_spirv::{
    BIND_SAMPLER_HEAP, GLOBAL_OFF_POOL, GLOBAL_OFF_RT_COUNTS, GLOBAL_OFF_TABLES, GLOBAL_OFF_ZERO_VA, HeapImageDims, PC_OFF_GLOBALS_BDA, ROOT_OFF_DESCS, ROOT_OFF_INSTANCES, ROOT_OFF_RTAS_SLOTS,
    ROOT_OFF_USER_DATA, RootBinding, RootDescKind, SAMPLER_HEAP_CLAMP, SpirvShader, types::op as spv_op,
};
use vesuvite_shader::native::StageIo;
use vesuvite_shader::v2::ir::{AccessRole, DescKind, ImageDim};
use vesuvite_shader::{AccessTexel, Container, FourCC, HwStage, NativeProgram, ProvenanceArm, ResourceType, RootType, TABLE_HEADER_LEN_MASK, TABLE_HEADER_TAG, UsedResource, VerifiedProvenance, native_programs};

use super::gpu::records_host::memory::k_high_of;
use super::gpu::records_host::on_records;
use super::gpu::records_host::bound::{Bound, BoundView, Shows, root_bindings, title_words};
use super::gpu::{CorpusJob, CorpusReadback, GpuInfo, SpirvExtCaps, JobImage, JobPtr, JobSampler, PUSH_BYTES, Set0Binding, Set0Desc, VENDOR_AMD, VENDOR_NVIDIA, host};
use super::oracle::{HeapLimits, spirv_val, translate_container_in_heap_with_provenance};

#[path = "replace_diff.rs"]
pub mod replace_diff;

#[path = "blindspots.rs"]
pub mod blindspots;

pub(crate) const TAG: &[u8; 8] = b"VICPSHD1";
/// Below the home folder.
const DEFAULT_CORPUS: &str = ".cache/vesuvite/cache/pipelines/created-shaders.bin";
pub(crate) const TABLE_ENTRIES: u32 = 2048;
pub(crate) const ENTRY_BYTES: u32 = 32;
pub(crate) const MAX_TABLES: u32 = 4;
pub(crate) const NULL_SLOT: u32 = 0;
pub(crate) const TITLE_NULL: u32 = Layout::TABLES.title_null();
pub(crate) const FIRST_LIVE: u32 = Layout::TABLES.first_live();
pub(crate) const HEAP_LIMIT: u32 = Layout::TABLES.heap_limit();
pub(crate) const N_SLOTS: usize = Layout::TABLES.n_slots();
pub(crate) const CORPUS_HEAP: HeapLimits = Layout::TABLES.heap();
pub(crate) const DIRECT_SLOTS: u32 = 31;
/// `Region::table` of a direct heap slot, which no table names.
pub(crate) const DIRECT_TABLE: u8 = u8::MAX;
pub(crate) const PRIMARY_RUNS: [&str; 3] = ["rtx_w32", "radv_w64", "radv_w32_control"];
pub(crate) const REPEATS: usize = 8;
const REGION_ALIGN: usize = 256;
pub(crate) const SMALL_REGION: usize = 256;
const RAW_REGION: usize = 4096;
const MAX_REGION: usize = 64 << 10;
const DEFAULT_RECORDS: usize = 16;
const ROOT_DESC_BYTES: usize = 4096;
const SCRATCH: usize = 64 << 10;
const SHOWN: usize = 10;
pub(crate) const DEFAULT_SWEEP_PER_STRATUM: usize = 2;
const PC_GLOBALS: usize = 0;
pub(crate) const PC_ROOT: usize = 8;
pub(crate) const PC_USER_DATA: usize = 16;
const INLINE_USER_DATA: u32 = 28;
pub(crate) const TLAS_SLOTS: usize = 8;
#[allow(dead_code)]
pub(crate) const SAMPLER_HEAP_SLOTS: usize = SAMPLER_HEAP_CLAMP as usize + 1;
pub(crate) const USER_VIEW_ADDRESS: u32 = 257;
pub(crate) const USER_RTAS_FIRST: u32 = 261;
pub(crate) const USER_RTAS_LAST: u32 = 264;
pub(crate) const FLOATS: [f32; 16] = [0.0, 1.0, -1.0, 0.5, 2.0, -0.25, 3.0, 0.125, 16.0, -8.0, 100.0, 1024.0, 0.000_976_562_5, -0.0, 65504.0, 0.75];

pub(crate) fn env_on(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| v == "1")
}

/// Heap index of entry 0 of the `k`-th bound table; heap entries [0, TABLE_ENTRIES) and the TABLE_ENTRIES after every table are guards that map to the title null, so an entry past a table's end never reaches the next table.
pub(crate) fn table_base(k: usize) -> u32 {
    (2 * k as u32 + 1) * TABLE_ENTRIES
}

/// Heap entries the tables global holds for `n` tables, trailing guard included; a checked read past them yields 0, the null slot.
pub(crate) fn heap_entries(n: usize) -> u32 {
    table_base(n) + TABLE_ENTRIES
}

/// The set-0 slots of a fixture. Slot 0 is the null descriptor and slots `1..=direct` back direct heap indices (a title slot the program computes, clamped to the title null). Then come the title null every larger direct index clamps to, the translator's heap view and loop report, the tables' live slots, and the heap-limit null above them, so no index the title clamp lets through reaches a table entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub direct: u32,
}

impl Layout {
    pub const TABLES: Layout = Layout { direct: 0 };
    pub const DIRECT: Layout = Layout { direct: DIRECT_SLOTS };

    pub const fn title_null(self) -> u32 {
        1 + self.direct
    }

    pub const fn first_live(self) -> u32 {
        self.title_null() + 3
    }

    pub const fn heap_limit(self) -> u32 {
        self.first_live() + MAX_TABLES * TABLE_ENTRIES
    }

    pub const fn n_slots(self) -> usize {
        self.heap_limit() as usize + 1
    }

    /// The loop report slot of the lists' layout under `heap()`.
    pub const fn loop_slot(self) -> u32 {
        self.title_null() + 2
    }

    pub const fn heap(self) -> HeapLimits {
        HeapLimits { view: self.heap_limit(), title: self.title_null() }
    }

    pub fn direct_slots(self) -> std::ops::RangeInclusive<u32> {
        1..=self.direct
    }

    /// Set-0 slot of table `k` entry `e`.
    pub(crate) fn live_slot(self, k: usize, e: u32) -> u32 {
        self.first_live() + k as u32 * TABLE_ENTRIES + e
    }

    pub(crate) fn is_live(self, slot: u32) -> bool {
        (self.first_live()..self.heap_limit()).contains(&slot)
    }

    /// Inverse of `table_base`/`live_slot`: the live slot a heap index selects, or None for guards and indices past every table.
    pub(crate) fn slot_of_heap(self, n_tables: usize, h: u32) -> Option<u32> {
        let q = h / TABLE_ENTRIES;
        let k = (q.checked_sub(1)? / 2) as usize;
        (q % 2 == 1 && k < n_tables).then(|| self.live_slot(k, h % TABLE_ENTRIES))
    }

    /// The tables global: heap index to set-0 slot, guards on the title null; word 0 is the reserved empty table and the word before each table's base is its tagged length header (the §4.0 table ABI).
    pub(crate) fn heap_table(self, n_tables: usize) -> Vec<u32> {
        let mut words: Vec<u32> = (0..heap_entries(n_tables)).map(|h| self.slot_of_heap(n_tables, h).unwrap_or(self.title_null())).collect();
        words[0] = table_header(0);
        for k in 0..n_tables {
            words[table_base(k) as usize - 1] = table_header(TABLE_ENTRIES);
        }
        words
    }
}

/// The tagged length word a table's reader checks before indexing it.
pub(crate) const fn table_header(len: u32) -> u32 {
    TABLE_HEADER_TAG | (len & TABLE_HEADER_LEN_MASK)
}

/// What the translator's checked tables read resolves `h` to: out-of-range reads return 0, the null slot.
pub(crate) fn resolve_heap(table: &[u32], h: u32) -> u32 {
    table.get(h as usize).copied().unwrap_or(NULL_SLOT)
}

pub fn corpus_path() -> PathBuf {
    std::env::var_os("VSV_CORPUS_PATH").map_or_else(|| PathBuf::from(std::env::var_os("HOME").expect("HOME names the folder of the default shader corpus")).join(DEFAULT_CORPUS), PathBuf::from)
}

pub fn hash_of(bytes: &[u8]) -> u64 {
    u64::from_be_bytes(blake3::hash(bytes).as_bytes()[..8].try_into().expect("8 bytes"))
}

#[derive(Clone, Copy, Debug)]
pub struct Record {
    pub hash: u64,
    pub offset: usize,
    pub len: usize,
}

pub struct Corpus {
    pub data: Vec<u8>,
    pub records: Vec<Record>,
    pub duplicates: usize,
}

impl Corpus {
    pub fn bytes(&self, r: &Record) -> &[u8] {
        &self.data[r.offset..r.offset + r.len]
    }

    pub fn find(&self, hash: u64) -> Option<Record> {
        self.records.iter().copied().find(|r| r.hash == hash)
    }
}

pub fn parse_corpus(data: Vec<u8>) -> Result<Corpus, String> {
    if !data.starts_with(TAG) {
        return Err("not a VICPSHD1 created-shaders corpus".into());
    }
    let mut records = Vec::new();
    let mut seen = BTreeSet::new();
    let mut duplicates = 0;
    let mut off = TAG.len();
    while off + 4 <= data.len() {
        let len = u32::from_le_bytes(data[off..off + 4].try_into().expect("4 bytes")) as usize;
        off += 4;
        let Some(bytes) = data.get(off..off + len) else {
            return Err(format!("record at {:#x} runs {len} bytes past the end", off - 4));
        };
        let hash = hash_of(bytes);
        if seen.insert(hash) {
            records.push(Record { hash, offset: off, len });
        } else {
            duplicates += 1;
        }
        off += len;
    }
    if off != data.len() {
        return Err(format!("{} trailing bytes after the last record", data.len() - off));
    }
    Ok(Corpus { data, records, duplicates })
}

pub fn native(bytes: &[u8]) -> Option<NativeProgram> {
    let c = Container::parse(bytes).ok()?;
    let dxil = c.part(FourCC::DXIL)?;
    native_programs(dxil.data).ok()?.into_iter().find(|p| matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Numeric {
    Float,
    Uint,
    Sint,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ImageTy {
    pub dim: u32,
    pub depth: u32,
    pub arrayed: bool,
    pub ms: bool,
    pub numeric: Numeric,
    pub format: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum VarTy {
    Image(ImageTy),
    Block,
    Sampler,
    Accel,
    Other,
}

pub fn reflect_bindings(words: &[u32]) -> BTreeMap<(u32, u32), BTreeSet<VarTy>> {
    let mut out = BTreeMap::<(u32, u32), BTreeSet<VarTy>>::new();
    for (place, ty) in reflect_vars(words).into_values() {
        out.entry(place).or_default().insert(ty);
    }
    out
}

pub fn reflect_vars(words: &[u32]) -> BTreeMap<u32, ((u32, u32), VarTy)> {
    const TYPE_INT: u32 = 21;
    const TYPE_FLOAT: u32 = 22;
    const TYPE_IMAGE: u32 = 25;
    const TYPE_SAMPLER: u32 = 26;
    const TYPE_ACCEL_STRUCT: u32 = 5341;
    const TYPE_ARRAY: u32 = 28;
    const TYPE_RUNTIME_ARRAY: u32 = 29;
    const TYPE_STRUCT: u32 = 30;
    const TYPE_POINTER: u32 = 32;
    const VARIABLE: u32 = 59;
    const DECORATE: u32 = 71;
    const DESCRIPTOR_SET: u32 = 34;
    const BINDING: u32 = 33;
    let mut scalars = BTreeMap::new();
    let mut tys = BTreeMap::new();
    let mut elems = BTreeMap::new();
    let mut ptrs = BTreeMap::new();
    let mut vars = Vec::new();
    let mut deco = BTreeMap::<u32, (Option<u32>, Option<u32>)>::new();
    let mut at = 5;
    while let Some(&w) = words.get(at) {
        let len = (w >> 16) as usize;
        if len == 0 || at + len > words.len() {
            break;
        }
        let o = &words[at..at + len];
        match w & 0xffff {
            TYPE_INT if len >= 4 => {
                scalars.insert(o[1], if o[3] == 1 { Numeric::Sint } else { Numeric::Uint });
            }
            TYPE_FLOAT => {
                scalars.insert(o[1], Numeric::Float);
            }
            TYPE_IMAGE if len >= 9 => {
                let numeric = scalars.get(&o[2]).copied().unwrap_or(Numeric::Float);
                tys.insert(o[1], VarTy::Image(ImageTy { dim: o[3], depth: o[4], arrayed: o[5] == 1, ms: o[6] == 1, numeric, format: o[8] }));
            }
            TYPE_SAMPLER => {
                tys.insert(o[1], VarTy::Sampler);
            }
            TYPE_ACCEL_STRUCT => {
                tys.insert(o[1], VarTy::Accel);
            }
            TYPE_STRUCT => {
                tys.insert(o[1], VarTy::Block);
            }
            TYPE_ARRAY | TYPE_RUNTIME_ARRAY if len >= 3 => {
                elems.insert(o[1], o[2]);
            }
            TYPE_POINTER if len >= 4 => {
                ptrs.insert(o[1], o[3]);
            }
            VARIABLE if len >= 4 => vars.push((o[2], o[1])),
            DECORATE if len >= 4 => {
                let e = deco.entry(o[1]).or_default();
                match o[2] {
                    DESCRIPTOR_SET => e.0 = Some(o[3]),
                    BINDING => e.1 = Some(o[3]),
                    _ => {}
                }
            }
            _ => {}
        }
        at += len;
    }
    let mut out = BTreeMap::new();
    for (var, ptr_ty) in vars {
        let Some(&(Some(set), Some(binding))) = deco.get(&var) else {
            continue;
        };
        let mut t = ptrs.get(&ptr_ty).copied().unwrap_or(0);
        while let Some(&e) = elems.get(&t) {
            t = e;
        }
        out.insert(var, ((set, binding), tys.get(&t).copied().unwrap_or(VarTy::Other)));
    }
    out
}

pub(crate) fn word(seed: u64, i: u64) -> u32 {
    let mut z = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ i.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    let pick = (z >> 8) as u32;
    match z % 8 {
        0..=2 => pick % 16,
        3 => pick % 256,
        4..=6 => FLOATS[pick as usize % FLOATS.len()].to_bits(),
        _ => 0,
    }
}

fn fill(seed: u64, base: u64, n: usize) -> Vec<u8> {
    (0..n / 4).flat_map(|i| word(seed, base + i as u64).to_le_bytes()).collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Policy {
    Exact,
    Multiset(usize),
    /// A radix pass's output list: its first `count` elements of `elem` bytes, whose first dword is the sorted word, sorted by byte `key_shift / 8` of the inverted word: see [`radix_runs_agree`].
    RadixRuns { elem: usize, key_shift: u32, count: usize },
    /// `RadixRuns` over a list read through set-0 `binding`'s texel view, its element size that of the format the fixture binds there ([`Fixture::texel_format`]); unresolved, it agrees with nothing.
    RadixRunsOf { binding: u32, key_shift: u32, count: usize },
}

pub struct Spec {
    pub hash: u64,
    pub layout: Layout,
    pub name: &'static str,
    pub groups: [u32; 3],
    pub seeds: &'static [u64],
    pub constants: &'static [(u8, u32, &'static [u32])],
    pub records: &'static [(u8, u32, usize)],
    pub patches: fn() -> Vec<Patch>,
    pub texels: &'static [TexelPatch],
    pub policies: &'static [(u8, u32, Policy)],
}

/// A rewrite of the first 32-bit (or half-float, see `patch_texels`) component of every mip-0, layer-0 texel of the set-0 `binding` (0 sampled, 1 storage) image at `table` `entry`, as `texel(x, y, filled)`; a sampled image gets its own copy so no other slot sees it.
pub struct TexelPatch {
    pub binding: u32,
    pub table: u8,
    pub entry: u32,
    pub texel: fn(u32, u32, u32) -> u32,
}

/// A 16-bit float image is patched through the f32 bits of its first component, rounded to nearest even on the way back.
pub(crate) fn patch_texels(im: &mut JobImage, texel: fn(u32, u32, u32) -> u32) -> Result<(), String> {
    use vk::Format as F;
    let half = im.format == F::R16G16B16A16_SFLOAT;
    if !half && !matches!(im.format, F::R32G32B32A32_SFLOAT | F::R32G32B32A32_UINT | F::R32G32B32A32_SINT | F::R32_SFLOAT | F::R32_UINT | F::R32_SINT) {
        return Err(format!("texel patch on a {:?} image, which holds no 32-bit or 16-bit float component", im.format));
    }
    let size = JobImage::texel_bytes(im.format) as usize;
    let [w, h, _] = im.mip_extent(0);
    for y in 0..h {
        for x in 0..w {
            let at = (y * w + x) as usize * size;
            if half {
                let old = (super::ref_eval::f16_to_f64(u16::from_le_bytes(im.texels[at..at + 2].try_into().expect("2 bytes"))) as f32).to_bits();
                let new = super::ref_eval::f64_to_f16_rne(f64::from(f32::from_bits(texel(x, y, old))));
                im.texels[at..at + 2].copy_from_slice(&new.to_le_bytes());
            } else {
                let old = u32::from_le_bytes(im.texels[at..at + 4].try_into().expect("4 bytes"));
                im.texels[at..at + 4].copy_from_slice(&texel(x, y, old).to_le_bytes());
            }
        }
    }
    Ok(())
}

pub struct Patch {
    pub table: u8,
    pub entry: u32,
    pub at: usize,
    pub words: Vec<u32>,
}

fn no_patches() -> Vec<Patch> {
    Vec::new()
}

pub(crate) const TREE_BATCHES: [(u32, u32); 4] = [(0, 40), (64, 64), (128, 17), (192, 63)];
pub(crate) const TREE_BATCH_BYTES: u32 = 4096;
pub(crate) const TREE_CULL_LISTS: usize = 5;
pub(crate) const TREE_LIST_WORD: usize = 12;
pub(crate) const TREE_LIST_BYTES: u32 = 4096;
pub(crate) const TREE_LISTS_AT: u32 = 32 << 10;

fn hair_viewport() -> Vec<Patch> {
    vec![Patch { table: 1, entry: 4, at: 0x44, words: vec![64f32.to_bits(), 64f32.to_bits()] }]
}

pub(crate) fn tree_cull_batches() -> Vec<Patch> {
    let mut p = vec![Patch { table: 1, entry: 0, at: 0, words: (0..TREE_BATCHES.len() as u32).map(|g| g * TREE_BATCH_BYTES).collect() }];
    for (g, &(start, count)) in TREE_BATCHES.iter().enumerate() {
        let b = g as u32 * TREE_BATCH_BYTES;
        let at = b as usize;
        p.push(Patch { table: 0, entry: 86, at, words: vec![b + 256, b + 256, b + 512] });
        p.push(Patch { table: 0, entry: 86, at: at + TREE_LIST_WORD, words: (0..TREE_CULL_LISTS as u32).map(|l| TREE_LISTS_AT + (g as u32 * TREE_CULL_LISTS as u32 + l) * TREE_LIST_BYTES).collect() });
        p.push(Patch { table: 0, entry: 86, at: at + 40, words: vec![0, b + 2048] });
        p.push(Patch { table: 0, entry: 86, at: at + 56, words: vec![g as u32, start, count] });
    }
    p
}

/// Table 0 entry 185 is the per-batch counters below `TREE_LISTS_AT`, then one disjoint `TREE_LIST_BYTES` output list per workgroup and list base.
const TREE_CULL_RECORDS: &[(u8, u32, usize)] = &[(0, 86, 32 << 10), (0, 185, (TREE_LISTS_AT + TREE_BATCHES.len() as u32 * TREE_CULL_LISTS as u32 * TREE_LIST_BYTES) as usize), (1, 0, 256)];

pub(crate) const TREE_CULL_POLICIES: &[(u8, u32, Policy)] =&[(1, 1, Policy::Exact), (1, 2, Policy::Multiset(16)), (1, 3, Policy::Exact), (1, 4, Policy::Exact), (0, 185, Policy::Multiset(TREE_CULL_INDEX_BYTES))];

/// Bytes of one visible-index dword appended into table 0 entry 185 by `buffer_atomic_add glc +1` then `buffer_store_dword offen`, whose cross-workgroup order is undefined.
const TREE_CULL_INDEX_BYTES: usize = 4;

pub const SEEDS: [Spec; 3] = [
    Spec {
        hash: 0x5567_9a05_4764_9d0b,
        layout: Layout::TABLES,
        name: "CS_Tree_BatchCull",
        groups: [4, 1, 1],
        seeds: &[10, 56, 61],
        constants: &[(2, 0, &[0])],
        records: TREE_CULL_RECORDS,
        patches: tree_cull_batches,
        texels: &[],
        policies: TREE_CULL_POLICIES,
    },
    Spec {
        hash: 0x89d0_8e56_1897_d4e5,
        layout: Layout::TABLES,
        name: "CS_Tree_BatchCull_ImposterOnly",
        groups: [4, 1, 1],
        seeds: &[5, 49, 61],
        constants: &[(2, 0, &[0])],
        records: TREE_CULL_RECORDS,
        patches: tree_cull_batches,
        texels: &[],
        policies: TREE_CULL_POLICIES,
    },
    Spec {
        hash: 0x0a5e_cfee_6b79_e13b,
        layout: Layout::TABLES,
        name: "CS_GenerateShadowMasks_HairOnly",
        groups: [2, 2, 1],
        seeds: &[19, 36, 51],
        constants: &[],
        records: &[],
        patches: hair_viewport,
        texels: &[],
        policies: &[],
    },
];

pub(crate) const SWEEP_SPEC: Spec = Spec { hash: 0, layout: Layout::TABLES, name: "sweep", groups: [2, 1, 1], seeds: &[1], constants: &[], records: &[], patches: no_patches, texels: &[], policies: &[] };

#[derive(Clone, Debug)]
pub(crate) struct Region {
    pub(crate) table: u8,
    pub(crate) entry: u32,
    pub(crate) slot: u32,
    pub(crate) offset: usize,
    pub(crate) len: usize,
    pub(crate) declared: Option<UsedResource>,
}

pub(crate) fn ud_word(tables: &[u8], constants: &BTreeMap<(u8, u32), u32>, root: RootType, slot: u8, dword: u32) -> u32 {
    match root {
        RootType::Table => {
            let k = tables.iter().position(|&t| t == slot).expect("table slot");
            table_base(k) * ENTRY_BYTES
        }
        RootType::Constants => constants.get(&(slot, dword)).copied().unwrap_or(0),
        RootType::Other(USER_VIEW_ADDRESS) => 0x0001_0000,
        _ => 0,
    }
}

/// A value with its provenance: a constant; `scale * base + off` for table `k`, whose heap entry `base` is the fixture's (`off` None once table-independent data joined it); a value proven independent of every table base; or a table-derived value the analysis cannot follow, which poisons everything it reaches.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Sym {
    Const(u32),
    Table { k: usize, base: i64, scale: i64, off: Option<i64> },
    Dynamic,
    Invalid,
}

impl Sym {
    /// The table user-data word: the byte address of table `k`, `ENTRY_BYTES * table_base(k)`.
    pub(crate) fn table(k: usize) -> Self {
        Sym::Table { k, base: i64::from(table_base(k)), scale: i64::from(ENTRY_BYTES), off: Some(0) }
    }

    /// Keeps a table form only while its 32-bit value cannot wrap: the base term, and with a known offset the whole value, must lie in `0..=u32::MAX`.
    fn checked(k: usize, base: i64, scale: i64, off: Option<i64>) -> Self {
        let fits = |v: Option<i64>| v.is_some_and(|v| (0..=i64::from(u32::MAX)).contains(&v));
        let base_term = scale.checked_mul(base);
        let whole = match off {
            Some(o) => base_term.and_then(|b| b.checked_add(o)),
            None => base_term,
        };
        if scale > 0 && fits(base_term) && fits(whole) { Sym::Table { k, base, scale, off } } else { Sym::Invalid }
    }

    /// A table form from checked arithmetic: any intermediate overflow, like a wrap of the 32-bit value, is invalid.
    fn checked_form(k: usize, base: i64, scale: Option<i64>, off: Option<Option<i64>>) -> Self {
        match (scale, off) {
            (Some(scale), Some(off)) => Sym::checked(k, base, scale, off),
            _ => Sym::Invalid,
        }
    }

    /// One SPIR-V integer operation. A table form survives only affine, non-wrapping arithmetic on a single base (adding, subtracting or multiplying by constants, shifts that divide the scale exactly) or adding table-independent data; anything else on a table form is invalid, as is any shift by 32 or more.
    pub(crate) fn apply(code: u32, x: Sym, y: Sym) -> Sym {
        use Sym::{Const, Dynamic, Invalid, Table};
        let lift = |o: Option<i64>, f: &dyn Fn(i64) -> Option<i64>| match o {
            Some(o) => f(o).map(Some),
            None => Some(None),
        };
        match (code, x, y) {
            (_, Invalid, _) | (_, _, Invalid) => Invalid,
            (194 | 196, _, Const(c)) if c >= 32 => Invalid,
            (_, Const(a), Const(b)) => Const(match code {
                128 => a.wrapping_add(b),
                130 => a.wrapping_sub(b),
                132 => a.wrapping_mul(b),
                194 => a >> b,
                196 => a << b,
                197 => a | b,
                _ => a & b,
            }),
            (128, Table { k, base, scale, off }, Const(c)) | (128, Const(c), Table { k, base, scale, off }) => Sym::checked_form(k, base, Some(scale), lift(off, &|o| o.checked_add(i64::from(c)))),
            (128, Table { k, base, scale, .. }, Dynamic) | (128, Dynamic, Table { k, base, scale, .. }) | (130, Table { k, base, scale, .. }, Dynamic) => Sym::checked(k, base, scale, None),
            (130, Table { k, base, scale, off }, Const(c)) => Sym::checked_form(k, base, Some(scale), lift(off, &|o| o.checked_sub(i64::from(c)))),
            (132, Table { k, base, scale, off }, Const(c)) | (132, Const(c), Table { k, base, scale, off }) => {
                Sym::checked_form(k, base, scale.checked_mul(i64::from(c)), lift(off, &|o| o.checked_mul(i64::from(c))))
            }
            (196, Table { k, base, scale, off }, Const(c)) => Sym::checked_form(k, base, scale.checked_mul(1i64 << c), lift(off, &|o| o.checked_mul(1i64 << c))),
            (194, Table { k, base, scale, off }, Const(c)) if scale % (1i64 << c) == 0 => Sym::checked(k, base, scale >> c, off.map(|o| o.div_euclid(1i64 << c))),
            (_, Table { .. }, _) | (_, _, Table { .. }) => Invalid,
            _ => Dynamic,
        }
    }
}

/// Where one arm of a set-0 descriptor index comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Arm {
    /// A tables-global read at entry `entry` of bound table `k` (by position in the bound tables), proven affine in that table's base alone.
    Table { k: usize, entry: i64 },
    /// A tables-global read at table `k`'s base plus table-independent data.
    TableDynamic(usize),
    /// A tables-global read at a constant heap entry no bound table's base takes part in.
    Absolute(u32),
    /// A tables-global read whose offset is not affine in exactly one bound table's base.
    Ambiguous,
    /// A set-0 slot that bypasses the tables and is proven no larger than this, or equal to this allocated non-live slot (below the first live slot, or the heap-limit null).
    Direct(u32),
    /// A set-0 slot that bypasses the tables and is not proven to stay off every live slot.
    UnknownDirect,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Set0Access {
    pub binding: u32,
    pub ty: VarTy,
    pub arms: BTreeSet<Arm>,
}

pub(crate) const OP_EXT_INST: u32 = 12;
pub(crate) const OP_TYPE_VECTOR: u32 = 23;
pub(crate) const OP_TYPE_ARRAY: u32 = 28;
pub(crate) const OP_TYPE_RUNTIME_ARRAY: u32 = 29;
pub(crate) const OP_TYPE_STRUCT: u32 = 30;
pub(crate) const OP_TYPE_POINTER: u32 = 32;
pub(crate) const OP_DECORATE: u32 = 71;
pub(crate) const OP_MEMBER_DECORATE: u32 = 72;
pub(crate) const DECORATION_ARRAY_STRIDE: u32 = 6;
pub(crate) const DECORATION_OFFSET: u32 = 35;
pub(crate) const OP_TYPE_INT: u32 = 21;
pub(crate) const OP_TYPE_FLOAT: u32 = 22;
pub(crate) const OP_CONSTANT_TRUE: u32 = 41;
pub(crate) const OP_CONSTANT_FALSE: u32 = 42;
pub(crate) const OP_CONSTANT: u32 = 43;
pub(crate) const OP_CONSTANT_NULL: u32 = 46;
pub(crate) const OP_FUNCTION: u32 = 54;
pub(crate) const OP_FUNCTION_PARAMETER: u32 = 55;
pub(crate) const OP_FUNCTION_END: u32 = 56;
pub(crate) const OP_FUNCTION_CALL: u32 = 57;
pub(crate) const OP_VARIABLE: u32 = 59;
pub(crate) const OP_LOAD: u32 = 61;
pub(crate) const OP_STORE: u32 = 62;
pub(crate) const OP_ACCESS_CHAIN: u32 = 65;
pub(crate) const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = 66;
pub(crate) const OP_COMPOSITE_EXTRACT: u32 = 81;
const OP_COPY_OBJECT: u32 = 83;
pub(crate) const OP_UCONVERT: u32 = 113;
pub(crate) const OP_CONVERT_U_TO_PTR: u32 = 120;
pub(crate) const OP_BITCAST: u32 = 124;
pub(crate) const OP_IADD: u32 = 128;
pub(crate) const OP_COMPOSITE_CONSTRUCT: u32 = 80;
pub(crate) const OP_SHIFT_LEFT: u32 = 196;
pub(crate) const OP_BITWISE_OR: u32 = 197;
const OP_LOGICAL_OR: u32 = 166;
pub(crate) const OP_LOGICAL_AND: u32 = 167;
const OP_LOGICAL_NOT: u32 = 168;
pub(crate) const OP_SELECT: u32 = 169;
pub(crate) const OP_IEQUAL: u32 = 170;
const OP_UGREATER_THAN: u32 = 172;
pub(crate) const OP_UGREATER_THAN_EQUAL: u32 = 174;
pub(crate) const OP_ULESS_THAN: u32 = 176;
pub(crate) const OP_ULESS_THAN_EQUAL: u32 = 178;
pub(crate) const OP_SHIFT_RIGHT_LOGICAL: u32 = 194;
pub(crate) const OP_PHI: u32 = 245;
pub(crate) const OP_LABEL: u32 = 248;
pub(crate) const OP_BRANCH: u32 = 249;
pub(crate) const OP_BRANCH_CONDITIONAL: u32 = 250;
pub(crate) const OP_SWITCH: u32 = 251;
pub(crate) const OP_GROUP_NON_UNIFORM_QUAD_BROADCAST: u32 = vesuvite_shader::emit_spirv::types::op::GROUP_NON_UNIFORM_QUAD_BROADCAST as u32;
pub(crate) const STORAGE_PUSH_CONSTANT: u32 = 9;
pub(crate) const GLSL_UMIN: u32 = 38;
pub(crate) const GLSL_UMAX: u32 = 41;
const ARITH: [u32; 7] = [128, 130, 132, 194, 196, 197, 199];
const MAX_VALUES: usize = 64;

/// Where an instruction's result id sits, mirroring `vesuvite_shader`'s `validate/opcodes.rs` `result_type_and_id`: `None` for instructions without a result, `Some(1)` for strings, imports, decoration groups, labels and types, `Some(2)` for every typed result.
pub(crate) fn result_slot(code: u32) -> Option<usize> {
    match code {
        0 | 2..=6 | 8 | 317 | 330 | 10 | 14..=16 | 331 | 17 | 39 | 56 | 62..=64 | 71 | 72 | 74 | 75 | 332 | 5632 | 5633 | 99 | 218..=221 | 224 | 225 | 228 | 246 | 247 | 249..=257 | 4473..=4476 | 5295 | 5364 | 5365 | 5380 | 4416 => None,
        7 | 11 | 73 | 248 | 19..=38 | 4472 | 5341 => Some(1),
        _ => Some(2),
    }
}

/// An `OpSwitch`'s branch targets, default first then each case, for a selector of `selector_width` bits (unknown means 32); case literals span `selector_width / 32` words.
pub(crate) fn switch_targets(o: &[u32], selector_width: Option<u32>) -> impl Iterator<Item = u32> + '_ {
    let sel_words = (selector_width.unwrap_or(32) / 32).max(1) as usize;
    std::iter::once(o[2]).chain(o[3..].chunks_exact(sel_words + 1).map(move |case| case[sel_words]))
}

/// The push-constant block's type tree, enough to turn an access chain into a byte offset.
#[derive(Default)]
struct PushLayout {
    block: Option<u32>,
    pointees: BTreeMap<u32, u32>,
    members: BTreeMap<u32, Vec<u32>>,
    member_offsets: BTreeMap<(u32, u32), u32>,
    elements: BTreeMap<u32, u32>,
    strides: BTreeMap<u32, u32>,
}

pub(crate) struct SpvModule<'w> {
    defs: BTreeMap<u32, (u32, &'w [u32])>,
    result_types: BTreeMap<u32, u32>,
    pc_var: Option<u32>,
    push_layout: PushLayout,
    stores: BTreeMap<u32, Vec<u32>>,
    int_types: BTreeMap<u32, (u32, u32)>,
    float_types: BTreeMap<u32, u32>,
    vector_types: BTreeMap<u32, (u32, u32)>,
    int_nulls: BTreeSet<u32>,
    const_bools: BTreeMap<u32, bool>,
    functions: BTreeMap<u32, (u32, Vec<(u32, u32)>)>,
    tainted: BTreeSet<u32>,
    block_preds: BTreeMap<u32, Vec<(u32, Option<(u32, bool)>)>>,
    chains: Vec<(u32, u32, Option<u32>)>,
}

impl<'w> SpvModule<'w> {
    pub(crate) fn parse(words: &'w [u32], push: &dyn Fn(u32) -> Sym) -> Self {
        let mut m = SpvModule {
            defs: BTreeMap::new(),
            result_types: BTreeMap::new(),
            pc_var: None,
            push_layout: PushLayout::default(),
            stores: BTreeMap::new(),
            int_types: BTreeMap::new(),
            float_types: BTreeMap::new(),
            vector_types: BTreeMap::new(),
            int_nulls: BTreeSet::new(),
            const_bools: BTreeMap::new(),
            functions: BTreeMap::new(),
            tainted: BTreeSet::new(),
            block_preds: BTreeMap::new(),
            chains: Vec::new(),
        };
        let mut graph = Vec::<(u32, &[u32], u32)>::new();
        let mut store_pairs = Vec::new();
        let mut function = None;
        let mut cur_block = None;
        let mut at = 5;
        while let Some(&w) = words.get(at) {
            let len = (w >> 16) as usize;
            if len == 0 || at + len > words.len() {
                break;
            }
            let (code, o) = (w & 0xffff, &words[at..at + len]);
            match code {
                OP_TYPE_INT if len >= 4 => {
                    m.int_types.insert(o[1], (o[2], o[3]));
                }
                OP_TYPE_FLOAT if len >= 3 => {
                    m.float_types.insert(o[1], o[2]);
                }
                OP_CONSTANT_TRUE if len >= 3 => {
                    m.const_bools.insert(o[2], true);
                }
                OP_CONSTANT_FALSE if len >= 3 => {
                    m.const_bools.insert(o[2], false);
                }
                OP_CONSTANT_NULL if len == 3 && m.int_types.contains_key(&o[1]) => {
                    m.int_nulls.insert(o[2]);
                }
                OP_FUNCTION if len >= 5 => {
                    m.functions.insert(o[2], (o[1], Vec::new()));
                    function = Some(o[2]);
                    cur_block = None;
                }
                OP_FUNCTION_END => {
                    function = None;
                    cur_block = None;
                }
                OP_LABEL if len >= 2 => {
                    cur_block = Some(o[1]);
                }
                OP_BRANCH if len >= 2 => {
                    if let Some(bb) = cur_block {
                        m.block_preds.entry(o[1]).or_default().push((bb, None));
                    }
                }
                OP_BRANCH_CONDITIONAL if len >= 4 => {
                    if let Some(bb) = cur_block {
                        if o[2] == o[3] {
                            m.block_preds.entry(o[2]).or_default().push((bb, None));
                        } else {
                            m.block_preds.entry(o[2]).or_default().push((bb, Some((o[1], true))));
                            m.block_preds.entry(o[3]).or_default().push((bb, Some((o[1], false))));
                        }
                    }
                }
                OP_SWITCH if len >= 3 => {
                    if let Some(bb) = cur_block {
                        for target in switch_targets(o, m.width(o[1])) {
                            m.block_preds.entry(target).or_default().push((bb, None));
                        }
                    }
                }
                OP_FUNCTION_PARAMETER if len >= 3 => {
                    if let Some(f) = function.and_then(|f| m.functions.get_mut(&f)) {
                        f.1.push((o[1], o[2]));
                    }
                }
                OP_TYPE_VECTOR if len >= 4 => {
                    m.vector_types.insert(o[1], (o[2], o[3]));
                    m.push_layout.elements.insert(o[1], o[2]);
                }
                OP_TYPE_RUNTIME_ARRAY if len >= 3 => {
                    m.push_layout.elements.insert(o[1], o[2]);
                }
                OP_TYPE_ARRAY if len >= 4 => {
                    m.push_layout.elements.insert(o[1], o[2]);
                }
                OP_TYPE_STRUCT if len >= 2 => {
                    m.push_layout.members.insert(o[1], o[2..].to_vec());
                }
                OP_TYPE_POINTER if len >= 4 => {
                    m.push_layout.pointees.insert(o[1], o[3]);
                }
                OP_DECORATE if len >= 4 && o[2] == DECORATION_ARRAY_STRIDE => {
                    m.push_layout.strides.insert(o[1], o[3]);
                }
                OP_MEMBER_DECORATE if len >= 5 && o[3] == DECORATION_OFFSET => {
                    m.push_layout.member_offsets.insert((o[1], o[2]), o[4]);
                }
                OP_VARIABLE if len >= 4 && o[3] == STORAGE_PUSH_CONSTANT => {
                    m.pc_var = Some(o[2]);
                    m.push_layout.block = m.push_layout.pointees.get(&o[1]).copied();
                }
                OP_STORE if len >= 3 => {
                    m.stores.entry(o[1]).or_default().push(o[2]);
                    store_pairs.push((o[1], o[2]));
                }
                OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN if len >= 5 => m.chains.push((o[3], o[4], cur_block)),
                _ => {}
            }
            if let Some(r) = result_slot(code).filter(|&r| len > r) {
                if r == 2 {
                    m.defs.entry(o[2]).or_insert((code, &o[3..]));
                    m.result_types.entry(o[2]).or_insert(o[1]);
                }
                graph.push((o[r], &o[r + 1..], code));
            }
            at += len;
        }
        m.stores.retain(|var, _| m.defs.get(var).is_some_and(|d| d.0 == OP_VARIABLE));
        let root = |m: &SpvModule<'_>, mut ptr: u32| {
            while let Some(&(OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN, a)) = m.defs.get(&ptr) {
                ptr = a[0];
            }
            ptr
        };
        for &(id, _, code) in &graph {
            if matches!(code, OP_LOAD | OP_COMPOSITE_EXTRACT) && matches!(m.pc_word(id).map(push), Some(Sym::Table { .. })) {
                m.tainted.insert(id);
            }
        }
        loop {
            let before = m.tainted.len();
            for &(id, operands, code) in &graph {
                let helper = (code == OP_FUNCTION_CALL && m.tables_read(id).is_some()) || (code == OP_SELECT && m.inline_tables_read(id).is_some());
                if !helper && !m.tainted.contains(&id) && operands.iter().any(|x| m.tainted.contains(x)) {
                    m.tainted.insert(id);
                }
            }
            for &(ptr, value) in &store_pairs {
                if m.tainted.contains(&value) {
                    let r = root(&m, ptr);
                    m.tainted.insert(ptr);
                    m.tainted.insert(r);
                }
            }
            if m.tainted.len() == before {
                break;
            }
        }
        m
    }

    /// A scalar integer constant's value; a scalar integer `OpConstantNull` is exactly 0 by the SPIR-V spec.
    fn constant(&self, id: u32) -> Option<u64> {
        match self.defs.get(&id) {
            Some(&(OP_CONSTANT, [lo])) => Some(u64::from(*lo)),
            Some(&(OP_CONSTANT, [lo, hi])) => Some(u64::from(*lo) | u64::from(*hi) << 32),
            Some(&(OP_CONSTANT_NULL, [])) if self.int_nulls.contains(&id) => Some(0),
            _ => None,
        }
    }

    fn scalar_bytes(&self, ty: u32) -> Option<u32> {
        self.int_types.get(&ty).map(|&(w, _)| w / 8).or_else(|| self.float_types.get(&ty).map(|&w| w / 8))
    }

    fn width(&self, id: u32) -> Option<u32> {
        self.int_types.get(self.result_types.get(&id)?).map(|&(width, _)| width)
    }

    fn pc_byte(&self, load: u32) -> Option<u32> {
        let &(OP_LOAD, a) = self.defs.get(&load)? else { return None };
        let &(OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN, chain) = self.defs.get(a.first()?)? else { return None };
        (Some(*chain.first()?) == self.pc_var).then_some(())?;
        let index: Vec<u32> = chain[1..].iter().map(|&c| self.constant(c).and_then(|v| u32::try_from(v).ok())).collect::<Option<_>>()?;
        let layout = &self.push_layout;
        let Some(mut ty) = layout.block.filter(|b| layout.member_offsets.contains_key(&(*b, 0))) else {
            return match index[..] {
                [0, dword] => dword.checked_mul(4),
                _ => None,
            };
        };
        let mut at = 0u32;
        for i in index {
            let step = if let Some(members) = layout.members.get(&ty) {
                let off = *layout.member_offsets.get(&(ty, i))?;
                ty = *members.get(i as usize)?;
                off
            } else if let Some(&stride) = layout.strides.get(&ty) {
                ty = *layout.elements.get(&ty)?;
                stride.checked_mul(i)?
            } else {
                ty = *layout.elements.get(&ty)?;
                self.scalar_bytes(ty)?.checked_mul(i)?
            };
            at = at.checked_add(step)?;
        }
        Some(at)
    }

    fn bitcast_preserves_32bit_lanes(&self, dst_id: u32, src_id: u32) -> bool {
        let Some(&dst_ty) = self.result_types.get(&dst_id) else { return false };
        let Some(&src_ty) = self.result_types.get(&src_id) else { return false };
        let Some(&(dst_elem, dst_n)) = self.vector_types.get(&dst_ty) else { return false };
        let Some(&(src_elem, src_n)) = self.vector_types.get(&src_ty) else { return false };
        dst_n == src_n && self.scalar_bytes(dst_elem) == Some(4) && self.scalar_bytes(src_elem) == Some(4)
    }

    fn bitcast_preserves_32bit_scalar(&self, dst_id: u32, src_id: u32) -> bool {
        let Some(&dst_ty) = self.result_types.get(&dst_id) else { return false };
        let Some(&src_ty) = self.result_types.get(&src_id) else { return false };
        self.scalar_bytes(dst_ty) == Some(4) && self.scalar_bytes(src_ty) == Some(4)
    }

    pub(crate) fn pc_word(&self, id: u32) -> Option<u32> {
        match self.defs.get(&id) {
            Some(&(OP_LOAD, _)) => {
                let ty = self.result_types.get(&id)?;
                if self.push_layout.elements.contains_key(ty) {
                    return None;
                }
                let byte = self.pc_byte(id)?;
                (byte % 4 == 0 && self.scalar_bytes(*ty) == Some(4)).then_some(byte / 4)
            }
            Some(&(OP_COMPOSITE_EXTRACT, [composite, lane])) => {
                let res_ty = *self.result_types.get(&id)?;
                (self.scalar_bytes(res_ty) == Some(4)).then_some(())?;
                let mut cur = *composite;
                let &(init_elem, init_n) = self.vector_types.get(self.result_types.get(&cur)?)?;
                (self.scalar_bytes(init_elem) == Some(4) && *lane < init_n).then_some(())?;
                for _ in 0..8 {
                    match self.defs.get(&cur) {
                        Some(&(OP_COPY_OBJECT, [inner, ..])) => cur = *inner,
                        Some(&(OP_GROUP_NON_UNIFORM_QUAD_BROADCAST, [_, inner, _])) => cur = *inner,
                        Some(&(OP_BITCAST, [inner, ..])) => {
                            if !self.bitcast_preserves_32bit_lanes(cur, *inner) {
                                return None;
                            }
                            cur = *inner;
                        }
                        _ => break,
                    }
                }
                let &(elem_ty, count) = self.vector_types.get(self.result_types.get(&cur)?)?;
                (self.scalar_bytes(elem_ty) == Some(4) && *lane < count).then_some(())?;
                let base = self.pc_byte(cur)?;
                (base % 4 == 0).then_some(base / 4 + *lane)
            }
            _ => None,
        }
    }

    fn push_pointer(&self, id: u32, byte_off: u32) -> bool {
        if self.width(id) == Some(64) && self.pc_byte(id) == Some(byte_off) {
            return true;
        }
        let composed = || {
            let &(OP_BITWISE_OR, [lo, hi]) = self.defs.get(&id)? else { return None };
            let &(OP_UCONVERT, [lo]) = self.defs.get(lo)? else { return None };
            let &(OP_SHIFT_LEFT, [hi, by]) = self.defs.get(hi)? else { return None };
            let &(OP_UCONVERT, [hi]) = self.defs.get(hi)? else { return None };
            let g = byte_off / 4;
            (self.constant(*by) == Some(32) && self.pc_word(*lo) == Some(g) && self.pc_word(*hi) == Some(g + 1)).then_some(())
        };
        let packed = || {
            let &(OP_BITCAST, [v]) = self.defs.get(&id)? else { return None };
            let &(OP_COMPOSITE_CONSTRUCT, [lo, hi]) = self.defs.get(v)? else { return None };
            let g = byte_off / 4;
            (self.width(id) == Some(64) && self.pc_word(*lo) == Some(g) && self.pc_word(*hi) == Some(g + 1)).then_some(())
        };
        composed().or_else(packed).is_some()
    }

    fn globals_pointer(&self, id: u32) -> bool {
        self.push_pointer(id, PC_OFF_GLOBALS_BDA)
    }

    fn root_pointer(&self, id: u32) -> bool {
        self.push_pointer(id, PC_ROOT as u32)
    }

    fn root_rtas_slot(&self, id: u32) -> Option<u32> {
        let &(OP_LOAD, a) = self.defs.get(&id)? else { return None };
        (self.width(id) == Some(32)).then_some(())?;
        let &(OP_CONVERT_U_TO_PTR, p) = self.defs.get(a.first()?)? else { return None };
        let mut addr = *p.first()?;
        let mut off = 0u64;
        if let Some(&(OP_IADD, [x, c])) = self.defs.get(&addr) {
            off = self.constant(*c)?;
            addr = *x;
        }
        let rel = off.checked_sub(u64::from(ROOT_OFF_RTAS_SLOTS))?;
        (self.root_pointer(addr) && rel % 4 == 0 && rel < 16).then_some((rel / 4) as u32)
    }

    /// The byte offset into the globals block a `Load(ConvertUToPtr(globals + off))` reads.
    fn global_load(&self, id: u32) -> Option<u64> {
        let &(OP_LOAD, a) = self.defs.get(&id)? else { return None };
        let &(OP_CONVERT_U_TO_PTR, p) = self.defs.get(a.first()?)? else { return None };
        let mut addr = *p.first()?;
        let mut off = 0;
        if let Some(&(OP_IADD, [x, c])) = self.defs.get(&addr) {
            off = self.constant(*c)?;
            addr = *x;
        }
        self.globals_pointer(addr).then_some(off)
    }

    /// The byte offset of the tables-global read a replacement's remapped SPIR-V makes inline (`remap_dxc_spirv`): `Select(i < size >> 2, Load(Select(i < size >> 2, tables + (i << 2), _)), 0)`, the checked-load helper's semantics with the bound check and the zero result in place.
    fn inline_tables_read(&self, id: u32) -> Option<u32> {
        let &(OP_SELECT, [cond, value, zero]) = self.defs.get(&id)? else { return None };
        (self.constant(*zero) == Some(0)).then_some(())?;
        let &(OP_LOAD, [ptr, ..]) = self.defs.get(value)? else { return None };
        let &(OP_CONVERT_U_TO_PTR, [addr]) = self.defs.get(ptr)? else { return None };
        let &(OP_SELECT, [guard, inside, _]) = self.defs.get(addr)? else { return None };
        let &(OP_IADD, [base, wide]) = self.defs.get(inside)? else { return None };
        let &(OP_UCONVERT, [byte]) = self.defs.get(wide)? else { return None };
        let &(OP_SHIFT_LEFT, [entry, by]) = self.defs.get(byte)? else { return None };
        let &(OP_ULESS_THAN, [checked, bound]) = self.defs.get(cond)? else { return None };
        let &(OP_SHIFT_RIGHT_LOGICAL, [size, by_size]) = self.defs.get(bound)? else { return None };
        let shape = guard == cond && checked == entry && self.constant(*by) == Some(2) && self.constant(*by_size) == Some(2);
        let globals = self.global_load(*base) == Some(u64::from(GLOBAL_OFF_TABLES)) && self.global_load(*size) == Some(u64::from(GLOBAL_OFF_TABLES) + 8);
        (shape && globals).then_some(*byte)
    }

    /// The byte-offset argument of a call to the checked-load helper (`u32 f(u64 addr, u32 size, u32 byte, u64 zero_va)`, unsigned types only) whose address and size are the tables global's.
    fn tables_read(&self, call: u32) -> Option<u32> {
        let &(OP_FUNCTION_CALL, [callee, addr, size, byte, zero]) = self.defs.get(&call)? else { return None };
        let signature = self.unsigned_signature(*callee) == Some((32, vec![Some(64), Some(32), Some(32), Some(64)]));
        let globals = [(addr, GLOBAL_OFF_TABLES), (size, GLOBAL_OFF_TABLES + 8), (zero, GLOBAL_OFF_ZERO_VA)];
        (signature && globals.iter().all(|&(&id, at)| self.global_load(id) == Some(u64::from(at)))).then_some(*byte)
    }

    /// `(return width, parameter widths)` of function `f`, `None` per parameter (or overall, for the return) that is not an unsigned integer.
    fn unsigned_signature(&self, f: u32) -> Option<(u32, Vec<Option<u32>>)> {
        let (ret, params) = self.functions.get(&f)?;
        let unsigned = |t: &u32| self.int_types.get(t).filter(|&&(_, signed)| signed == 0).map(|&(width, _)| width);
        Some((unsigned(ret)?, params.iter().map(|(t, _)| unsigned(t)).collect()))
    }

    fn cond_proves_upper_bound(&self, cond: u32, want: bool, idx: u32, depth: u32, memo: &mut BoundMemo) -> Option<u32> {
        if let Some(&cached) = memo.conds.get(&(cond, want)) {
            return cached;
        }
        if depth >= 32 || !memo.visiting_conds.insert((cond, want)) {
            return None;
        }
        let result = (|| {
            let &(code, a) = self.defs.get(&cond)?;
            let lt_bound = |c_id: u32| self.constant(c_id).and_then(|c| c.checked_sub(1)).and_then(|v| u32::try_from(v).ok());
            let le_bound = |c_id: u32| self.constant(c_id).and_then(|v| u32::try_from(v).ok());
            match (code, want, a) {
                (OP_ULESS_THAN, true, &[l, r]) if l == idx => lt_bound(r),
                (OP_ULESS_THAN_EQUAL, true, &[l, r]) if l == idx => le_bound(r),
                (OP_UGREATER_THAN, true, &[l, r]) if r == idx => lt_bound(l),
                (OP_UGREATER_THAN_EQUAL, true, &[l, r]) if r == idx => le_bound(l),
                (OP_UGREATER_THAN_EQUAL, false, &[l, r]) if l == idx => lt_bound(r),
                (OP_UGREATER_THAN, false, &[l, r]) if l == idx => le_bound(r),
                (OP_ULESS_THAN_EQUAL, false, &[l, r]) if r == idx => lt_bound(l),
                (OP_ULESS_THAN, false, &[l, r]) if r == idx => le_bound(l),
                (OP_IEQUAL, true, &[l, r]) if l == idx => le_bound(r),
                (OP_IEQUAL, true, &[l, r]) if r == idx => le_bound(l),
                (OP_LOGICAL_NOT, _, &[inner]) => self.cond_proves_upper_bound(inner, !want, idx, depth + 1, memo),
                (OP_LOGICAL_AND, true, &[x, y]) => {
                    let a = self.cond_proves_upper_bound(x, true, idx, depth + 1, memo);
                    let b = self.cond_proves_upper_bound(y, true, idx, depth + 1, memo);
                    match (a, b) {
                        (Some(a), Some(b)) => Some(a.min(b)),
                        (a, b) => a.or(b),
                    }
                }
                (OP_LOGICAL_OR, false, &[x, y]) => {
                    let a = self.cond_proves_upper_bound(x, false, idx, depth + 1, memo);
                    let b = self.cond_proves_upper_bound(y, false, idx, depth + 1, memo);
                    match (a, b) {
                        (Some(a), Some(b)) => Some(a.min(b)),
                        (a, b) => a.or(b),
                    }
                }
                (OP_PHI, _, pairs) if pairs.len() >= 2 && pairs.len() % 2 == 0 => {
                    let mut worst: Option<u32> = None;
                    let mut any_live = false;
                    for chunk in pairs.chunks_exact(2) {
                        let (val, pred_bb) = (chunk[0], chunk[1]);
                        if self.const_bools.get(&val) == Some(&!want) {
                            continue;
                        }
                        any_live = true;
                        let bound = self
                            .cond_proves_upper_bound(val, want, idx, depth + 1, memo)
                            .or_else(|| self.guarded_upper_bound_inner(pred_bb, idx, depth + 1, memo))?;
                        worst = Some(worst.map_or(bound, |w| w.max(bound)));
                    }
                    if any_live { worst } else { Some(0) }
                }
                _ => None,
            }
        })();
        memo.visiting_conds.remove(&(cond, want));
        memo.conds.insert((cond, want), result);
        result
    }

    fn guarded_upper_bound_inner(&self, block: u32, idx: u32, depth: u32, memo: &mut BoundMemo) -> Option<u32> {
        if let Some(&cached) = memo.blocks.get(&block) {
            return cached;
        }
        if depth >= 32 || !memo.visiting_blocks.insert(block) {
            return None;
        }
        let result = (|| {
            let preds = self.block_preds.get(&block)?;
            if preds.is_empty() {
                return None;
            }
            let mut worst: Option<u32> = None;
            for &(pred_bb, edge_cond) in preds {
                let bound = edge_cond
                    .and_then(|(cond, want)| self.cond_proves_upper_bound(cond, want, idx, depth + 1, memo))
                    .or_else(|| self.guarded_upper_bound_inner(pred_bb, idx, depth + 1, memo))?;
                worst = Some(worst.map_or(bound, |w| w.max(bound)));
            }
            worst
        })();
        memo.visiting_blocks.remove(&block);
        memo.blocks.insert(block, result);
        result
    }

    fn guarded_upper_bound(&self, block: u32, idx: u32) -> Option<u32> {
        let mut memo = BoundMemo::default();
        self.guarded_upper_bound_inner(block, idx, 0, &mut memo)
    }

    fn eval(&self, push: &dyn Fn(u32) -> Sym, id: u32, depth: u32) -> BTreeSet<Sym> {
        let opaque = || BTreeSet::from([if self.tainted.contains(&id) { Sym::Invalid } else { Sym::Dynamic }]);
        let capped = |v: BTreeSet<Sym>| {
            if v.len() <= MAX_VALUES {
                v
            } else if v.iter().any(|s| matches!(s, Sym::Table { .. } | Sym::Invalid)) {
                BTreeSet::from([Sym::Invalid])
            } else {
                BTreeSet::from([Sym::Dynamic])
            }
        };
        let Some(&(code, a)) = self.defs.get(&id).filter(|_| depth < 64) else {
            return opaque();
        };
        let ev = |x: u32| self.eval(push, x, depth + 1);
        match code {
            OP_CONSTANT => a.first().map_or_else(opaque, |&c| BTreeSet::from([Sym::Const(c)])),
            OP_CONSTANT_NULL if self.constant(id) == Some(0) => BTreeSet::from([Sym::Const(0)]),
            OP_COPY_OBJECT => a.first().map_or_else(opaque, |&x| ev(x)),
            OP_GROUP_NON_UNIFORM_QUAD_BROADCAST if a.len() == 3 => ev(a[1]),
            OP_BITCAST => a.first().filter(|&&x| self.bitcast_preserves_32bit_scalar(id, x)).map_or_else(opaque, |&x| ev(x)),
            OP_COMPOSITE_EXTRACT => self.pc_word(id).map_or_else(opaque, |dword| BTreeSet::from([push(dword)])),
            OP_LOAD => {
                let Some(&ptr) = a.first() else { return opaque() };
                if let Some(values) = self.stores.get(&ptr) {
                    return capped(values.iter().flat_map(|&v| ev(v)).collect());
                }
                self.pc_word(id).map_or_else(opaque, |dword| BTreeSet::from([push(dword)]))
            }
            OP_EXT_INST if a.len() == 4 && matches!(a[1], GLSL_UMIN | GLSL_UMAX) => {
                let (x, y) = (ev(a[2]), ev(a[3]));
                let mut out = BTreeSet::new();
                for &p in &x {
                    for &q in &y {
                        match (p, q) {
                            (Sym::Const(u), Sym::Const(v)) => {
                                out.insert(Sym::Const(if a[1] == GLSL_UMIN { u.min(v) } else { u.max(v) }));
                            }
                            (Sym::Dynamic | Sym::Const(_), Sym::Dynamic | Sym::Const(_)) => {
                                out.insert(Sym::Dynamic);
                            }
                            (t @ Sym::Table { base, scale, off, .. }, Sym::Const(c)) | (Sym::Const(c), t @ Sym::Table { base, scale, off, .. }) => {
                                if let Some(o) = off {
                                    let val = scale * base + o;
                                    let keep_table = if a[1] == GLSL_UMIN { val <= i64::from(c) } else { val >= i64::from(c) };
                                    out.insert(if keep_table { t } else { Sym::Const(c) });
                                } else if a[1] == GLSL_UMIN {
                                    out.insert(t);
                                    out.insert(Sym::Const(c));
                                } else {
                                    out.insert(Sym::Invalid);
                                }
                            }
                            _ => {
                                out.insert(Sym::Invalid);
                            }
                        }
                    }
                }
                capped(out)
            }
            OP_SELECT if a.len() == 3 => capped(ev(a[1]).into_iter().chain(ev(a[2])).collect()),
            OP_PHI if a.len() >= 2 => capped(a.iter().step_by(2).flat_map(|&v| ev(v)).collect()),
            c if ARITH.contains(&c) && a.len() == 2 => {
                let (x, y) = (ev(a[0]), ev(a[1]));
                capped(x.iter().flat_map(|&p| y.iter().map(move |&q| Sym::apply(c, p, q))).collect())
            }
            _ => opaque(),
        }
    }
}

enum Leaf {
    Call(u32),
    Const(u32),
    Below(u32),
    Unknown,
}

fn direct_bound(m: &SpvModule<'_>, id: u32, depth: u32, tlas_root: bool) -> Option<u32> {
    let &(code, a) = m.defs.get(&id).filter(|_| depth < 32)?;
    let b = |x: u32| direct_bound(m, x, depth + 1, tlas_root);
    match code {
        OP_CONSTANT | OP_CONSTANT_NULL => m.constant(id).and_then(|c| u32::try_from(c).ok()),
        OP_LOAD if tlas_root && m.root_rtas_slot(id).is_some() => Some(1),
        OP_COPY_OBJECT => b(*a.first()?),
        OP_GROUP_NON_UNIFORM_QUAD_BROADCAST if a.len() == 3 => b(a[1]),
        OP_BITCAST => {
            let inner = *a.first()?;
            m.bitcast_preserves_32bit_scalar(id, inner).then(|| b(inner)).flatten()
        }
        OP_EXT_INST if a.len() == 4 && a[1] == GLSL_UMIN => match (b(a[2]), b(a[3])) {
            (Some(x), Some(y)) => Some(x.min(y)),
            (x, y) => x.or(y),
        },
        OP_EXT_INST if a.len() == 4 && a[1] == GLSL_UMAX => Some(b(a[2])?.max(b(a[3])?)),
        OP_SELECT if a.len() == 3 => Some(b(a[1])?.max(b(a[2])?)),
        OP_PHI if a.len() >= 2 => a.iter().step_by(2).map(|&v| b(v)).collect::<Option<Vec<u32>>>()?.into_iter().max(),
        _ => None,
    }
}

fn leaves(m: &SpvModule<'_>, id: u32, depth: u32, first_live: u32, out: &mut Vec<Leaf>) {
    let Some(&(code, a)) = m.defs.get(&id).filter(|_| depth < 32) else {
        out.push(Leaf::Unknown);
        return;
    };
    match code {
        OP_CONSTANT | OP_CONSTANT_NULL => out.push(m.constant(id).and_then(|c| u32::try_from(c).ok()).map_or(Leaf::Unknown, Leaf::Const)),
        OP_COPY_OBJECT if !a.is_empty() => leaves(m, a[0], depth + 1, first_live, out),
        OP_GROUP_NON_UNIFORM_QUAD_BROADCAST if a.len() == 3 => leaves(m, a[1], depth + 1, first_live, out),
        OP_BITCAST if !a.is_empty() && m.bitcast_preserves_32bit_scalar(id, a[0]) => leaves(m, a[0], depth + 1, first_live, out),
        OP_EXT_INST if a.len() == 4 && matches!(a[1], GLSL_UMIN | GLSL_UMAX) => match direct_bound(m, id, 0, false) {
            Some(c) if c < first_live => out.push(Leaf::Below(c)),
            _ => {
                leaves(m, a[2], depth + 1, first_live, out);
                leaves(m, a[3], depth + 1, first_live, out);
            }
        },
        OP_SELECT if let Some(byte) = m.inline_tables_read(id) => out.push(Leaf::Call(byte)),
        OP_SELECT if a.len() == 3 => {
            leaves(m, a[1], depth + 1, first_live, out);
            leaves(m, a[2], depth + 1, first_live, out);
        }
        OP_PHI if a.len() >= 2 => {
            for value in a.iter().step_by(2) {
                leaves(m, *value, depth + 1, first_live, out);
            }
        }
        OP_FUNCTION_CALL => out.push(m.tables_read(id).map_or(Leaf::Unknown, Leaf::Call)),
        _ => out.push(Leaf::Unknown),
    }
}

#[derive(Default)]
struct BoundMemo {
    blocks: BTreeMap<u32, Option<u32>>,
    conds: BTreeMap<(u32, bool), Option<u32>>,
    visiting_blocks: BTreeSet<u32>,
    visiting_conds: BTreeSet<(u32, bool)>,
}

fn tlas_leaves(m: &SpvModule<'_>, id: u32, depth: u32, block: Option<u32>, seen: &mut BTreeSet<u32>, out: &mut Vec<Leaf>) {
    if !seen.insert(id) {
        return;
    }
    let Some(&(code, a)) = m.defs.get(&id).filter(|_| depth < 32) else {
        if let Some(bound) = block.and_then(|b| m.guarded_upper_bound(b, id)) {
            out.push(if (bound as usize) < TLAS_SLOTS { Leaf::Below(bound) } else { Leaf::Const(bound) });
        } else {
            out.push(Leaf::Unknown);
        }
        return;
    };
    match code {
        OP_CONSTANT | OP_CONSTANT_NULL => out.push(m.constant(id).and_then(|c| u32::try_from(c).ok()).map_or(Leaf::Unknown, Leaf::Const)),
        OP_LOAD if m.root_rtas_slot(id).is_some() => out.push(Leaf::Const(1)),
        OP_COPY_OBJECT if !a.is_empty() => tlas_leaves(m, a[0], depth + 1, block, seen, out),
        OP_BITCAST if !a.is_empty() && m.bitcast_preserves_32bit_scalar(id, a[0]) => tlas_leaves(m, a[0], depth + 1, block, seen, out),
        OP_EXT_INST if a.len() == 4 && matches!(a[1], GLSL_UMIN | GLSL_UMAX) => match direct_bound(m, id, 0, true) {
            Some(c) if (c as usize) < TLAS_SLOTS => out.push(Leaf::Below(c)),
            _ => {
                tlas_leaves(m, a[2], depth + 1, block, seen, out);
                tlas_leaves(m, a[3], depth + 1, block, seen, out);
            }
        },
        OP_SELECT if a.len() == 3 => {
            tlas_leaves(m, a[1], depth + 1, block, seen, out);
            tlas_leaves(m, a[2], depth + 1, block, seen, out);
        }
        OP_PHI if a.len() >= 2 => {
            for value in a.iter().step_by(2) {
                tlas_leaves(m, *value, depth + 1, block, seen, out);
            }
        }
        _ => {
            if let Some(bound) = block.and_then(|b| m.guarded_upper_bound(b, id)) {
                out.push(if (bound as usize) < TLAS_SLOTS { Leaf::Below(bound) } else { Leaf::Const(bound) });
            } else {
                out.push(Leaf::Unknown);
            }
        }
    }
}

pub fn set0_accesses(words: &[u32], push: &dyn Fn(u32) -> Sym, layout: Layout) -> Vec<Set0Access> {
    let m = SpvModule::parse(words, push);
    let read_at = |byte: Sym| match byte {
        Sym::Table { k, scale: 4, off: Some(off), .. } if off % 4 == 0 => Arm::Table { k, entry: off / 4 },
        Sym::Table { k, scale: 4, off: None, .. } => Arm::TableDynamic(k),
        Sym::Const(b) if b % 4 == 0 => Arm::Absolute(b / 4),
        _ => Arm::Ambiguous,
    };
    let bindings = reflect_vars(words);
    let mut out = Vec::new();
    for &(var, idx, block) in &m.chains {
        let Some(&((0, binding), ty)) = bindings.get(&var) else {
            continue;
        };
        let mut found = Vec::new();
        if binding == 5 {
            let mut seen = BTreeSet::new();
            tlas_leaves(&m, idx, 0, block, &mut seen, &mut found);
        } else {
            leaves(&m, idx, 0, layout.first_live(), &mut found);
        }
        let mut arms = BTreeSet::new();
        for leaf in found {
            match leaf {
                Leaf::Below(c) => {
                    arms.insert(Arm::Direct(c));
                }
                Leaf::Const(c) if binding == 5 => {
                    arms.insert(Arm::Direct(c));
                }
                Leaf::Const(c) => {
                    arms.insert(if c < layout.first_live() || c == layout.heap_limit() { Arm::Direct(c) } else { Arm::UnknownDirect });
                }
                Leaf::Unknown => {
                    arms.insert(Arm::UnknownDirect);
                }
                Leaf::Call(byte) => arms.extend(m.eval(push, byte, 0).into_iter().map(read_at)),
            }
        }
        out.push(Set0Access { binding, ty, arms });
    }
    out
}

#[derive(Clone, Copy)]
pub enum FixtureShader<'a> {
    V2(&'a SpirvShader, &'a VerifiedProvenance),
    External(&'a SpirvShader),
}

impl<'a> FixtureShader<'a> {
    pub fn shader(self) -> &'a SpirvShader {
        match self {
            FixtureShader::V2(s, _) | FixtureShader::External(s) => s,
        }
    }
}

pub fn verify_v2_provenance(prov: &VerifiedProvenance) -> Result<(), String> {
    if !prov.compiler_verified {
        return Err("V2 provenance is not compiler_verified".into());
    }
    if prov.accesses.is_none() {
        return Err("V2 provenance is missing sealed descriptor accesses".into());
    }
    let Some(guards) = prov.loop_cap_guards.as_deref() else {
        return Err("V2 provenance is missing loop-cap guards".into());
    };
    let mut caps: Vec<(u32, u32)> = prov.loop_caps.iter().map(|c| (c.offset, c.limit)).collect();
    let mut guard_pairs: Vec<(u32, u32)> = guards.iter().map(|g| (g.offset, g.limit)).collect();
    if let Some(&(offset, limit)) = caps.iter().chain(&guard_pairs).find(|&&(_, limit)| limit == 0) {
        return Err(format!("V2 provenance has zero loop-cap limit at offset {offset:#x} (limit={limit})"));
    }
    caps.sort_unstable();
    guard_pairs.sort_unstable();
    if caps != guard_pairs {
        return Err(format!("V2 provenance loop_caps ({:?}) disagree with loop_cap_guards ({:?})", prov.loop_caps, guards));
    }
    Ok(())
}

fn access_numeric(t: AccessTexel) -> Numeric {
    match t {
        AccessTexel::Float => Numeric::Float,
        AccessTexel::Uint => Numeric::Uint,
        AccessTexel::Sint => Numeric::Sint,
    }
}

pub fn set0_accesses_from_provenance(
    prov: &VerifiedProvenance,
    tables: &[u8],
    _resources: &[UsedResource],
    spirv: &[u32],
    layout: Layout,
) -> Result<Vec<Set0Access>, String> {
    verify_v2_provenance(prov)?;
    let reflected = reflect_bindings(spirv);
    let mut out = Vec::new();
    let map_arms = |binding: u32, bounds_verified: bool, title_limit: Option<u32>, remaining: &[ProvenanceArm]| -> BTreeSet<Arm> {
        if !bounds_verified || remaining.is_empty() {
            return BTreeSet::from([Arm::Ambiguous]);
        }
        let mut arms = BTreeSet::new();
        for &arm in remaining {
            let mapped = match arm {
                ProvenanceArm::Table { slot, entry } => tables.iter().position(|&t| t == slot).map_or(Arm::Ambiguous, |k| Arm::Table { k, entry: i64::from(entry) }),
                ProvenanceArm::TableDynamic { slot } => tables.iter().position(|&t| t == slot).map_or(Arm::Ambiguous, Arm::TableDynamic),
                ProvenanceArm::Direct(c) if binding == 5 => Arm::Direct(c),
                ProvenanceArm::Direct(c) if c < layout.first_live() || c == layout.heap_limit() => Arm::Direct(c),
                ProvenanceArm::Direct(_) => Arm::UnknownDirect,
                ProvenanceArm::Heap { entry } => {
                    let idx = title_limit.map_or(entry, |limit| entry.min(limit));
                    if idx < layout.first_live() || idx == layout.heap_limit() { Arm::Direct(idx) } else { Arm::UnknownDirect }
                }
                ProvenanceArm::HeapDynamic => match title_limit {
                    Some(limit) if limit < layout.first_live() => Arm::Direct(limit),
                    _ => Arm::UnknownDirect,
                },
                ProvenanceArm::Root { .. } if binding == 5 => Arm::Direct(1),
                ProvenanceArm::Root { .. } | ProvenanceArm::ImmediateSampler => Arm::Ambiguous,
            };
            arms.insert(mapped);
        }
        arms
    };
    for ap in prov.accesses.as_deref().unwrap() {
        match ap.kind {
            DescKind::Buffer => {
                if ap.bounds_verified && !ap.arms.is_empty() && ap.arms.iter().all(|a| matches!(a, ProvenanceArm::Root { .. })) {
                    continue;
                }
                let remaining: Vec<ProvenanceArm> = ap.arms.iter().copied().filter(|a| !matches!(a, ProvenanceArm::Root { .. })).collect();
                let arms = map_arms(2, ap.bounds_verified, ap.title_limit, &remaining);
                out.push(Set0Access { binding: 2, ty: VarTy::Block, arms });
            }
            DescKind::TypedBuffer => {
                let binding = if ap.storage { 6 } else { 3 };
                let matching: Vec<ImageTy> = reflected
                    .get(&(0, binding))
                    .into_iter()
                    .flatten()
                    .filter_map(|t| match *t {
                        VarTy::Image(img) if img.dim == 5 && ap.texel.is_none_or(|tx| img.numeric == access_numeric(tx)) => Some(img),
                        _ => None,
                    })
                    .collect();
                let ty = if !matching.is_empty() {
                    let chosen = if ap.role == AccessRole::Atomic {
                        matching.iter().find(|t| t.format != 0).copied().unwrap_or(matching[0])
                    } else {
                        matching.iter().find(|t| t.format == 0).copied().unwrap_or(matching[0])
                    };
                    VarTy::Image(chosen)
                } else if let Some(tx) = ap.texel {
                    VarTy::Image(ImageTy { dim: 5, depth: 0, arrayed: false, ms: false, numeric: access_numeric(tx), format: 0 })
                } else {
                    VarTy::Other
                };
                let arms = map_arms(binding, ap.bounds_verified, ap.title_limit, &ap.arms);
                out.push(Set0Access { binding, ty, arms });
            }
            DescKind::Image(shape) => {
                let dim = match shape.dim {
                    ImageDim::D1 => 0,
                    ImageDim::D2 => 1,
                    ImageDim::D3 => 2,
                    ImageDim::Cube => 3,
                };
                let binding = if ap.storage { 1 } else { 0 };
                let want_depth = u32::from(ap.depth);
                let matching: Vec<ImageTy> = reflected
                    .get(&(0, binding))
                    .into_iter()
                    .flatten()
                    .filter_map(|t| match *t {
                        VarTy::Image(img)
                            if img.dim == dim
                                && img.arrayed == shape.arrayed
                                && img.ms == shape.msaa
                                && img.depth == want_depth
                                && ap.texel.is_none_or(|tx| img.numeric == access_numeric(tx)) =>
                        {
                            Some(img)
                        }
                        _ => None,
                    })
                    .collect();
                let arms = map_arms(binding, ap.bounds_verified, ap.title_limit, &ap.arms);
                if matching.is_empty() {
                    let ty = ap.texel.map_or(VarTy::Other, |tx| {
                        VarTy::Image(ImageTy { dim, depth: want_depth, arrayed: shape.arrayed, ms: shape.msaa, numeric: access_numeric(tx), format: 0 })
                    });
                    out.push(Set0Access { binding, ty, arms });
                } else {
                    let preferred: Vec<ImageTy> = matching
                        .iter()
                        .copied()
                        .filter(|t| if ap.role == AccessRole::Atomic { t.format != 0 } else { t.format == 0 })
                        .collect();
                    let emit = if preferred.is_empty() { matching } else { preferred };
                    for img in emit {
                        out.push(Set0Access { binding, ty: VarTy::Image(img), arms: arms.clone() });
                    }
                }
            }
            DescKind::Sampler => {
                if ap.bounds_verified && !ap.arms.is_empty() && ap.arms.iter().all(|a| matches!(a, ProvenanceArm::ImmediateSampler)) {
                    continue;
                }
                let remaining: Vec<ProvenanceArm> = ap.arms.iter().copied().filter(|a| !matches!(a, ProvenanceArm::ImmediateSampler)).collect();
                let arms = map_arms(4, ap.bounds_verified, ap.title_limit, &remaining);
                out.push(Set0Access { binding: 4, ty: VarTy::Sampler, arms });
            }
            DescKind::Bvh => {
                let arms = map_arms(5, ap.bounds_verified, ap.title_limit, &ap.arms);
                out.push(Set0Access { binding: 5, ty: VarTy::Accel, arms });
            }
        }
    }
    Ok(out)
}

pub(crate) fn check_isolation(tables: &[u8], accesses: &[Set0Access], layout: Layout) -> Result<(), String> {
    let n = tables.len();
    let heap = layout.heap_table(n);
    for a in accesses {
        let b = a.binding;
        if b == 5 {
            for arm in &a.arms {
                match *arm {
                    Arm::Direct(slot) if (slot as usize) < TLAS_SLOTS => {}
                    Arm::Direct(slot) => return Err(format!("set-0 binding 5 (TLAS) accesses slot {slot}, outside the {TLAS_SLOTS}-slot TLAS layout")),
                    other => return Err(format!("set-0 binding 5 (TLAS) index {other:?} is not proven within the {TLAS_SLOTS}-slot TLAS layout")),
                }
            }
            continue;
        }
        for arm in &a.arms {
            match *arm {
                Arm::Table { k, entry } if !(0..i64::from(TABLE_ENTRIES)).contains(&entry) => {
                    return Err(format!("set-0 binding {b} reads table {} entry {entry}, outside its own {TABLE_ENTRIES}-entry table", tables[k]));
                }
                Arm::Table { .. } | Arm::Direct(_) => {}
                Arm::TableDynamic(_) if n > 1 => return Err(format!("set-0 binding {b} has a dynamic table index with {n} tables bound; table isolation is unproven")),
                Arm::TableDynamic(_) => {}
                Arm::Absolute(h) if layout.is_live(resolve_heap(&heap, h)) => return Err(format!("set-0 binding {b} reads heap entry {h}, which no single bound table's base reaches")),
                Arm::Absolute(_) => {}
                Arm::Ambiguous => return Err(format!("set-0 binding {b} reads the tables global at an offset not affine in exactly one bound table's base")),
                Arm::UnknownDirect => return Err(format!("set-0 binding {b} has a direct set-0 index not proven below the first live slot {}", layout.first_live())),
            }
        }
    }
    Ok(())
}

/// Every declared table descriptor must start, end and stay within one entry of its own table.
fn check_declared(resources: &[UsedResource]) -> Result<(), String> {
    let entry_dwords = ENTRY_BYTES / 4;
    for u in resources.iter().filter(|u| u.root == RootType::Table) {
        let start = u.table_offset_dwords;
        let end = start.checked_add(u32::from(u.dwords.max(1))).ok_or("a declared descriptor offset overflows")?;
        if end > TABLE_ENTRIES * entry_dwords {
            return Err(format!("{:?} reg {} spans table {} dwords {start}..{end}, past the {TABLE_ENTRIES}-entry table", u.kind, u.lower_bound, u.slot));
        }
        if start / entry_dwords != (end - 1) / entry_dwords {
            return Err(format!("{:?} reg {} spans table {} dwords {start}..{end}, across an entry boundary", u.kind, u.lower_bound, u.slot));
        }
    }
    Ok(())
}

pub(crate) struct Fixture {
    pub(crate) layout: Layout,
    pub(crate) groups: [u32; 3],
    pub(crate) tables: Vec<u8>,
    pub(crate) regions: Vec<Region>,
    pub(crate) arena: Vec<u8>,
    pub(crate) root_descs: Vec<(RootBinding, Vec<u8>)>,
    pub(crate) faults: bool,
    pub(crate) set0: BTreeMap<u32, BTreeSet<VarTy>>,
    pub(crate) images: Vec<(JobImage, Option<usize>)>,
    pub(crate) set0_images: BTreeMap<u32, Vec<Option<usize>>>,
    pub(crate) set0_texels: BTreeMap<u32, Vec<Option<vk::Format>>>,
    pub(crate) samplers: Vec<JobSampler>,
    pub(crate) constants: BTreeMap<(u8, u32), u32>,
}

fn admit_rt_host(s: &SpirvShader) -> Result<(), String> {
    if s.stage != HwStage::Cs {
        return Err(format!("stage {:?}", s.stage));
    }
    if s.workgroup_size.is_none() {
        return Err("no workgroup size".into());
    }
    if s.push_plan.is_some() && reflect_bindings(&s.spirv).contains_key(&(0, 5)) {
        return Err("ray structures: a fixture has none on records".into());
    }
    for u in &s.user_data {
        match u.root {
            RootType::Table | RootType::Constants => {}
            RootType::Other(o) if o == USER_GROUP_BASE || matches!(o, USER_VIEW_ADDRESS | 258 | USER_RTAS_FIRST..=USER_RTAS_LAST) => {}
            r => return Err(format!("user data {} from root {r:?}", u.index)),
        }
    }
    for (set, binding) in reflect_bindings(&s.spirv).keys() {
        match (set, binding) {
            (0, 0..=3 | 5 | 6) => {}
            (1, _) => {}
            _ => return Err(format!("descriptor set {set} binding {binding}")),
        }
    }
    Ok(())
}

fn admit(s: &SpirvShader) -> Result<(), String> {
    if s.stage != HwStage::Cs {
        return Err(format!("stage {:?}", s.stage));
    }
    if s.workgroup_size.is_none() {
        return Err("no workgroup size".into());
    }
    if s.push_plan.is_some() && reflect_bindings(&s.spirv).contains_key(&(0, 5)) {
        return Err("ray structures: a fixture has none on records".into());
    }
    for u in &s.user_data {
        match u.root {
            RootType::Table | RootType::Constants => {}
            RootType::Other(o) if o == USER_GROUP_BASE => {}
            r => return Err(format!("user data {} from root {r:?}", u.index)),
        }
    }
    for (set, binding) in reflect_bindings(&s.spirv).keys() {
        match (set, binding) {
            (0, 0..=3 | 6) => {}
            (1, _) => {}
            _ => return Err(format!("descriptor set {set} binding {binding}")),
        }
    }
    Ok(())
}

pub(crate) fn table_slots(shaders: &[&SpirvShader]) -> Vec<u8> {
    let mut t: Vec<u8> = shaders.iter().flat_map(|s| title_words(s).into_owned()).filter(|u| u.root == RootType::Table).map(|u| u.slot).collect();
    t.sort_unstable();
    t.dedup();
    t
}

pub(crate) fn view_format(t: &ImageTy, sampled_with_filter: bool) -> vk::Format {
    match (t.format, t.numeric) {
        (3, _) => vk::Format::R32_SFLOAT,
        (24, _) => vk::Format::R32_SINT,
        (33, _) => vk::Format::R32_UINT,
        (1, _) => vk::Format::R32G32B32A32_SFLOAT,
        (21, _) => vk::Format::R32G32B32A32_SINT,
        (30, _) => vk::Format::R32G32B32A32_UINT,
        (_, Numeric::Float) if t.depth == 1 => vk::Format::D32_SFLOAT,
        (_, Numeric::Float) if sampled_with_filter => vk::Format::R16G16B16A16_SFLOAT,
        (_, Numeric::Float) => vk::Format::R32G32B32A32_SFLOAT,
        (_, Numeric::Uint) => vk::Format::R32G32B32A32_UINT,
        (_, Numeric::Sint) => vk::Format::R32G32B32A32_SINT,
    }
}

fn image_shape(t: &ImageTy) -> Option<(vk::ImageViewType, [u32; 3], u32, u32)> {
    match (t.dim, t.arrayed, t.ms) {
        (_, _, true) => None,
        (0, false, _) => Some((vk::ImageViewType::TYPE_1D, [16, 1, 1], 1, 3)),
        (0, true, _) => Some((vk::ImageViewType::TYPE_1D_ARRAY, [16, 1, 1], 2, 3)),
        (1, false, _) => Some((vk::ImageViewType::TYPE_2D, [16, 16, 1], 1, 3)),
        (1, true, _) => Some((vk::ImageViewType::TYPE_2D_ARRAY, [16, 16, 1], 2, 3)),
        (2, false, _) => Some((vk::ImageViewType::TYPE_3D, [8, 8, 8], 1, 2)),
        (3, false, _) => Some((vk::ImageViewType::CUBE, [8, 8, 1], 6, 2)),
        (3, true, _) => Some((vk::ImageViewType::CUBE_ARRAY, [8, 8, 1], 12, 2)),
        _ => None,
    }
}

pub(crate) fn job_image(t: &ImageTy, storage: bool, filtered: bool, seed: u64, salt: u64) -> Option<JobImage> {
    let (view_type, extent, layers, mips) = image_shape(t)?;
    let format = view_format(t, filtered);
    let constant = filtered && t.numeric == Numeric::Float;
    let mut im = JobImage { view_type, format, extent, layers, mips, storage, texels: Vec::new() };
    let texel = JobImage::texel_bytes(format) as usize;
    let len = im.byte_len() as usize;
    let lane = |i: u64| -> [u8; 4] {
        let w = word(seed ^ 0x1a6e, if constant { salt } else { salt.wrapping_mul(1 << 32) + i });
        let f = if w < 256 { w as f32 / 16.0 } else { f32::from_bits(w) };
        match format {
            vk::Format::R16G16B16A16_SFLOAT => {
                let h = f16_bits(f);
                [h as u8, (h >> 8) as u8, 0, 0]
            }
            vk::Format::R32G32B32A32_UINT | vk::Format::R32G32B32A32_SINT | vk::Format::R32_UINT | vk::Format::R32_SINT => (w & 0xff).to_le_bytes(),
            vk::Format::D32_SFLOAT => (f.abs().min(1.0)).to_le_bytes(),
            _ => f.to_le_bytes(),
        }
    };
    let comp = if format == vk::Format::R16G16B16A16_SFLOAT { 2 } else { 4 };
    im.texels = (0..len / comp).flat_map(|i| lane(i as u64)[..comp].to_vec()).collect();
    debug_assert_eq!(im.texels.len() % texel, 0);
    Some(im)
}

pub(crate) fn f16_bits(f: f32) -> u16 {
    let b = f.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    if f == 0.0 || exp <= 0 {
        return sign;
    }
    if exp >= 31 {
        return sign | 0x7bff;
    }
    sign | ((exp as u16) << 10) | ((b >> 13) & 0x3ff) as u16
}

fn sampler_of(s: &StaticSampler) -> JobSampler {
    let lin = |b: u32| if b != 0 { vk::Filter::LINEAR } else { vk::Filter::NEAREST };
    let address = |m: u32| match m {
        1 => vk::SamplerAddressMode::REPEAT,
        2 => vk::SamplerAddressMode::MIRRORED_REPEAT,
        4 => vk::SamplerAddressMode::CLAMP_TO_BORDER,
        5 => vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE,
        _ => vk::SamplerAddressMode::CLAMP_TO_EDGE,
    };
    let reduction = match (s.filter >> 7) & 3 {
        2 => Some(vk::SamplerReductionMode::MIN),
        3 => Some(vk::SamplerReductionMode::MAX),
        _ => None,
    };
    let compare = ((s.filter >> 7) & 3 == 1).then(|| vk::CompareOp::from_raw(s.comparison.saturating_sub(1) as i32));
    let aniso = s.filter & 0x40 != 0;
    JobSampler {
        mag: if aniso { vk::Filter::LINEAR } else { lin(s.filter >> 2 & 1) },
        min: if aniso { vk::Filter::LINEAR } else { lin(s.filter >> 4 & 1) },
        mip: if aniso || s.filter & 1 != 0 { vk::SamplerMipmapMode::LINEAR } else { vk::SamplerMipmapMode::NEAREST },
        address: s.address.map(address),
        compare,
        reduction,
        border: match s.border {
            1 => vk::BorderColor::FLOAT_OPAQUE_BLACK,
            2 => vk::BorderColor::FLOAT_OPAQUE_WHITE,
            _ => vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
        },
        mip_lod_bias: s.mip_lod_bias,
        min_lod: s.min_lod,
        max_lod: s.max_lod,
        anisotropy: None,
    }
}

fn declared_at(resources: &[UsedResource], table: u8, entry: u32) -> Option<UsedResource> {
    resources.iter().copied().find(|u| u.root == RootType::Table && u.slot == table && u.table_offset_dwords / (ENTRY_BYTES / 4) == entry)
}

pub(crate) fn region_len(spec: &Spec, d: Option<&UsedResource>, table: u8, entry: u32) -> usize {
    if let Some(&(_, _, bytes)) = spec.records.iter().find(|r| r.0 == table && r.1 == entry) {
        return bytes.next_multiple_of(REGION_ALIGN);
    }
    let n = match d {
        None => SMALL_REGION,
        Some(u) if u.kind == ResourceType::Cbv => RAW_REGION,
        Some(u) if u.stride > 4 => (u.stride as usize * DEFAULT_RECORDS).clamp(SMALL_REGION, MAX_REGION),
        Some(_) => RAW_REGION,
    };
    n.next_multiple_of(REGION_ALIGN)
}

/// Whether a bound module may read, as `read`, a view the view-defining modules made as `view`: same kind; for images the same dimension, arraying, multisampling and numeric class, and a format the read may take. A read of unknown format takes any view; a concrete read of a view of unknown format must name exactly the concrete Vulkan format the fixture binds for it (`view_format`, filtered for a sampled view with static samplers); two concrete formats must be equal.
pub fn view_compatible(view: &VarTy, read: &VarTy, filtered: bool) -> bool {
    match (view, read) {
        (VarTy::Image(v), VarTy::Image(r)) => {
            let format = match (v.format, r.format) {
                (_, 0) => true,
                (0, f) => spirv_image_format(f) == Some(view_format(v, filtered)),
                (vf, rf) => vf == rf,
            };
            v.dim == r.dim && v.arrayed == r.arrayed && v.ms == r.ms && v.numeric == r.numeric && format
        }
        (v, r) => v == r,
    }
}

/// The Vulkan format of a SPIR-V image format the fixture binds views in, `None` for one it never binds.
pub fn spirv_image_format(format: u32) -> Option<vk::Format> {
    match format {
        1 => Some(vk::Format::R32G32B32A32_SFLOAT),
        2 => Some(vk::Format::R16G16B16A16_SFLOAT),
        3 => Some(vk::Format::R32_SFLOAT),
        21 => Some(vk::Format::R32G32B32A32_SINT),
        24 => Some(vk::Format::R32_SINT),
        30 => Some(vk::Format::R32G32B32A32_UINT),
        33 => Some(vk::Format::R32_UINT),
        _ => None,
    }
}

fn is_texel_binding(binding: u32) -> bool {
    matches!(binding, 3 | 6)
}

fn reachable_texel_slots(arm: Arm, layout: Layout) -> Vec<u32> {
    match arm {
        Arm::Table { k, entry } => vec![layout.live_slot(k, entry as u32)],
        Arm::TableDynamic(k) => (0..TABLE_ENTRIES).map(|e| layout.live_slot(k, e)).collect(),
        Arm::Direct(c) if layout.direct > 0 && c >= 1 && c < layout.first_live() => (1..=c.min(layout.direct)).collect(),
        Arm::Direct(_) | Arm::Absolute(_) | Arm::Ambiguous | Arm::UnknownDirect => Vec::new(),
    }
}

fn single_texel_format(tys: &BTreeSet<ImageTy>) -> Result<vk::Format, String> {
    let mut numeric = None;
    let mut format = None;
    for t in tys {
        let f = view_format(t, false);
        if let Some(prev) = numeric
            && prev != t.numeric
        {
            return Err(format!("F113: conflicting numeric classes on the same texel slot ({tys:?})"));
        }
        if let Some(prev) = format
            && prev != f
        {
            return Err(format!("F113: conflicting texel formats on the same texel slot ({tys:?})"));
        }
        numeric = Some(t.numeric);
        format = Some(f);
    }
    format.ok_or_else(|| "empty texel view type set".into())
}

fn has_numeric_conflict(view: &BTreeSet<VarTy>, read: &BTreeSet<VarTy>) -> bool {
    read.iter().any(|r| {
        let VarTy::Image(ri) = r else { return false };
        !view.iter().any(|v| matches!(v, VarTy::Image(vi) if vi.numeric == ri.numeric))
    })
}

/// The one image type a texel binding's descriptors are made for, as `set0_bindings` makes them; `None` binds `Null` descriptors.
fn texel_view(types: &BTreeSet<VarTy>) -> Option<ImageTy> {
    match types.iter().collect::<Vec<_>>()[..] {
        [VarTy::Image(t)] => Some(*t),
        _ => None,
    }
}

/// Why a bound module's reads of an occupied binding or slot cannot share the view the view-defining modules made there: a type it reads that no view type is compatible with.
pub fn view_conflict(view: &BTreeSet<VarTy>, read: &BTreeSet<VarTy>, filtered: bool) -> Option<String> {
    read.iter().find(|r| !view.iter().any(|v| view_compatible(v, r, filtered))).map(|r| format!("the replacement reads {r:?}, which no view type of its translation ({view:?}) is compatible with"))
}

/// The fixture `shaders` share, each defining the views it reads.
pub(crate) fn build_fixture(spec: &Spec, resources: &[UsedResource], shaders: &[&SpirvShader], seed: u64, variant: usize) -> Result<Fixture, String> {
    let ext: Vec<FixtureShader<'_>> = shaders.iter().copied().map(FixtureShader::External).collect();
    build_fixture_with_provenance(spec, resources, &ext, seed, variant)
}

/// One fixture for `views` and `bound` external/synthetic modules.
pub(crate) fn build_fixture_bound(spec: &Spec, resources: &[UsedResource], views: &[&SpirvShader], bound: &[&SpirvShader], seed: u64, variant: usize) -> Result<Fixture, String> {
    let ext_views: Vec<FixtureShader<'_>> = views.iter().copied().map(FixtureShader::External).collect();
    let ext_bound: Vec<FixtureShader<'_>> = bound.iter().copied().map(FixtureShader::External).collect();
    build_fixture_bound_with_provenance(spec, resources, &ext_views, &ext_bound, seed, variant)
}

pub(crate) fn build_fixture_with_provenance(spec: &Spec, resources: &[UsedResource], shaders: &[FixtureShader<'_>], seed: u64, variant: usize) -> Result<Fixture, String> {
    build_fixture_bound_with_provenance(spec, resources, shaders, &[], seed, variant)
}

/// One fixture for `views` (the modules whose reads define each set-0 binding's and slot's view type, by union) and `bound` (modules bound to those same views, as a replacement is to its translation's: held to the same admission, adding only bindings and slot types no view module declares).
pub(crate) fn build_fixture_bound_with_provenance(
    spec: &Spec,
    resources: &[UsedResource],
    views: &[FixtureShader<'_>],
    bound: &[FixtureShader<'_>],
    seed: u64,
    variant: usize,
) -> Result<Fixture, String> {
    let shader_views: Vec<FixtureShader<'_>> = views.iter().chain(bound).copied().collect();
    let shaders_vec: Vec<&SpirvShader> = shader_views.iter().map(|fs| fs.shader()).collect();
    let shaders = &shaders_vec[..];
    let layout = spec.layout;
    let samples = shaders.iter().any(|s| !s.static_samplers.is_empty());
    let tables = table_slots(shaders);
    if tables.len() > MAX_TABLES as usize {
        return Err(format!("{} descriptor tables (the harness heap holds {MAX_TABLES})", tables.len()));
    }
    check_declared(resources)?;
    let mut regions = Vec::new();
    let mut at = 0;
    for (k, &t) in tables.iter().enumerate() {
        for e in 0..TABLE_ENTRIES {
            let declared = declared_at(resources, t, e);
            let len = region_len(spec, declared.as_ref(), t, e);
            regions.push(Region { table: t, entry: e, slot: layout.live_slot(k, e), offset: at, len, declared });
            at += len;
        }
    }
    for slot in layout.direct_slots() {
        regions.push(Region { table: DIRECT_TABLE, entry: slot, slot, offset: at, len: RAW_REGION, declared: None });
        at += RAW_REGION;
    }
    let mut arena = fill(seed, 0, at);
    for patch in (spec.patches)() {
        let r = regions.iter().find(|r| r.table == patch.table && r.entry == patch.entry).ok_or_else(|| format!("patch for table {} entry {}: no such table", patch.table, patch.entry))?;
        if patch.at + 4 * patch.words.len() > r.len {
            return Err(format!("patch at table {} entry {} +{:#x} runs past its {}-byte region", patch.table, patch.entry, patch.at, r.len));
        }
        let dst = &mut arena[r.offset + patch.at..r.offset + patch.at + 4 * patch.words.len()];
        dst.copy_from_slice(&patch.words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>());
    }
    let mut set0 = BTreeMap::<u32, BTreeSet<VarTy>>::new();
    for fs in views {
        for ((set, binding), tys) in reflect_bindings(&fs.shader().spirv) {
            if set == 0 {
                set0.entry(binding).or_default().extend(tys);
            }
        }
    }
    let views_set0 = set0.clone();
    for fs in bound {
        for ((set, binding), tys) in reflect_bindings(&fs.shader().spirv) {
            if set != 0 {
                continue;
            }
            match set0.get(&binding) {
                Some(_) if is_texel_binding(binding) => {}
                Some(view) => {
                    if let Some(why) = view_conflict(view, &tys, binding == 0 && samples) {
                        let tag = if has_numeric_conflict(view, &tys) { " [F113]" } else { "" };
                        return Err(format!("set-0 binding {binding}: {why}{tag}"));
                    }
                }
                None => {
                    set0.insert(binding, tys);
                }
            }
        }
    }
    let mut constants = BTreeMap::new();
    for s in shaders {
        for u in title_words(s).iter().filter(|u| u.root == RootType::Constants) {
            let given = spec.constants.iter().find(|c| c.0 == u.slot && c.1 == u.dword).map(|c| c.2[variant % c.2.len()]);
            constants.insert((u.slot, u.dword), given.unwrap_or_else(|| word(seed ^ 0xc0, u64::from(u.slot) << 16 | u64::from(u.dword)) % 16));
        }
    }
    let mut typed = BTreeMap::<(u32, u32), BTreeSet<ImageTy>>::new();
    let mut view_texel_slots = BTreeMap::<(u32, u32), BTreeSet<ImageTy>>::new();
    let mut bound_texel_slots = BTreeMap::<(u32, u32), BTreeSet<ImageTy>>::new();
    let mut view_unindexed_texels = BTreeMap::<u32, BTreeSet<VarTy>>::new();
    let mut bound_unindexed_texels = BTreeMap::<u32, BTreeSet<VarTy>>::new();
    let mut indexed_texel_bindings = BTreeSet::<u32>::new();
    for (i, &fs) in shader_views.iter().enumerate() {
        let s = fs.shader();
        let is_view = i < views.len();
        let accesses = match fs {
            FixtureShader::V2(s, prov) => set0_accesses_from_provenance(prov, &tables, resources, &s.spirv, layout)?,
            FixtureShader::External(s) => {
                let push = |dword: u32| {
                    let index = dword.checked_sub((PC_USER_DATA / 4) as u32).filter(|&i| i < INLINE_USER_DATA);
                    match index.and_then(|i| s.user_data.iter().find(|u| u.index == i)) {
                        Some(u) if u.root == RootType::Table => tables.iter().position(|&t| t == u.slot).map_or(Sym::Invalid, Sym::table),
                        Some(u) if u.root == RootType::Constants => Sym::Const(ud_word(&tables, &constants, u.root, u.slot, u.dword)),
                        _ => Sym::Dynamic,
                    }
                };
                set0_accesses(&s.spirv, &push, layout)
            }
        };
        check_isolation(&tables, &accesses, layout)?;
        let mut own = BTreeMap::<(u32, u32), BTreeSet<ImageTy>>::new();
        let mut seen_texel_bindings = BTreeSet::<u32>::new();
        for a in accesses {
            let VarTy::Image(t) = a.ty else {
                continue;
            };
            if is_texel_binding(a.binding) {
                seen_texel_bindings.insert(a.binding);
                indexed_texel_bindings.insert(a.binding);
                let dst = if is_view { &mut view_texel_slots } else { &mut bound_texel_slots };
                for arm in a.arms {
                    for slot in reachable_texel_slots(arm, layout) {
                        dst.entry((a.binding, slot)).or_default().insert(t);
                    }
                }
                continue;
            }
            for arm in a.arms {
                if let Arm::Table { k, entry } = arm {
                    own.entry((a.binding, layout.live_slot(k, entry as u32))).or_default().insert(t);
                }
            }
        }
        for ((set, binding), tys) in reflect_bindings(&s.spirv) {
            if set == 0 && is_texel_binding(binding) && !seen_texel_bindings.contains(&binding) {
                let dst = if is_view { &mut view_unindexed_texels } else { &mut bound_unindexed_texels };
                dst.entry(binding).or_default().extend(tys);
            }
        }
        for (key, tys) in own {
            match typed.entry(key) {
                std::collections::btree_map::Entry::Occupied(mut e) if is_view => e.get_mut().extend(tys),
                std::collections::btree_map::Entry::Occupied(e) => {
                    let view: BTreeSet<VarTy> = e.get().iter().copied().map(VarTy::Image).collect();
                    let read: BTreeSet<VarTy> = tys.iter().copied().map(VarTy::Image).collect();
                    if let Some(why) = view_conflict(&view, &read, key.0 == 0 && samples) {
                        let tag = if has_numeric_conflict(&view, &read) { " [F113]" } else { "" };
                        return Err(format!("set-0 binding {} slot {}: {why}{tag}", key.0, key.1));
                    }
                }
                std::collections::btree_map::Entry::Vacant(e) => {
                    e.insert(tys);
                }
            }
        }
    }
    for (&(binding, slot), view_tys) in &view_texel_slots {
        single_texel_format(view_tys).map_err(|e| format!("set-0 binding {binding} slot {slot}: {e}"))?;
    }
    for (&(binding, slot), read_tys) in &bound_texel_slots {
        single_texel_format(read_tys).map_err(|e| format!("set-0 binding {binding} slot {slot}: {e}"))?;
        let read_set: BTreeSet<VarTy> = read_tys.iter().copied().map(VarTy::Image).collect();
        if let Some(view_tys) = view_texel_slots.get(&(binding, slot)) {
            let view_set: BTreeSet<VarTy> = view_tys.iter().copied().map(VarTy::Image).collect();
            if let Some(why) = view_conflict(&view_set, &read_set, false) {
                let tag = if has_numeric_conflict(&view_set, &read_set) { " [F113]" } else { "" };
                return Err(format!("set-0 binding {binding} slot {slot}: {why}{tag}"));
            }
        } else if let Some(unidx_view) = view_unindexed_texels.get(&binding) {
            let Some(t) = texel_view(unidx_view) else {
                return Err(format!("set-0 binding {binding} slot {slot}: its translations bind a Null texel descriptor there (no single view type in {unidx_view:?}), which the replacement's {read_tys:?} cannot read"));
            };
            let view_set = BTreeSet::from([VarTy::Image(t)]);
            if let Some(why) = view_conflict(&view_set, &read_set, false) {
                let tag = if has_numeric_conflict(&view_set, &read_set) { " [F113]" } else { "" };
                return Err(format!("set-0 binding {binding} slot {slot}: {why}{tag}"));
            }
        }
    }
    for (&binding, read_tys) in &bound_unindexed_texels {
        let Some(view) = views_set0.get(&binding) else {
            continue;
        };
        let Some(t) = texel_view(view) else {
            return Err(format!("set-0 binding {binding}: its translations bind a Null texel descriptor there (no single view type in {view:?}), which the replacement's {read_tys:?} cannot read"));
        };
        let view_set = BTreeSet::from([VarTy::Image(t)]);
        if let Some(why) = view_conflict(&view_set, read_tys, false) {
            let tag = if has_numeric_conflict(&view_set, read_tys) { " [F113]" } else { "" };
            return Err(format!("set-0 binding {binding}: {why}{tag}"));
        }
    }
    let mut set0_texels = BTreeMap::new();
    for (&binding, tys) in set0.iter().filter(|&(&b, _)| is_texel_binding(b)) {
        let unindexed_fallback = if !indexed_texel_bindings.contains(&binding) {
            texel_view(tys).map(|t| view_format(&t, false))
        } else {
            view_unindexed_texels.get(&binding).and_then(texel_view).map(|t| view_format(&t, false))
        };
        let mut per_slot = vec![None; layout.n_slots()];
        for r in &regions {
            if let Some(slot_tys) = view_texel_slots.get(&(binding, r.slot)).or_else(|| bound_texel_slots.get(&(binding, r.slot))) {
                let fmt = single_texel_format(slot_tys).map_err(|e| format!("set-0 binding {binding} slot {}: {e}", r.slot))?;
                per_slot[r.slot as usize] = Some(fmt);
            } else if let Some(fmt) = unindexed_fallback {
                per_slot[r.slot as usize] = Some(fmt);
            }
        }
        set0_texels.insert(binding, per_slot);
    }
    let mut images = Vec::new();
    let mut set0_images = BTreeMap::new();
    for (&binding, tys) in set0.iter().filter(|(b, _)| matches!(b, 0 | 1)) {
        let single = match tys.iter().collect::<Vec<_>>()[..] {
            [VarTy::Image(t)] => Some(*t),
            _ => None,
        };
        let slot_ty = |slot: u32| {
            single
                .or_else(|| match typed.get(&(binding, slot)).map(|t| t.iter().copied().collect::<Vec<_>>()).as_deref() {
                    Some([t]) => Some(*t),
                    _ => None,
                })
                .filter(|t| image_shape(t).is_some())
        };
        let mut per_slot = vec![None; layout.n_slots()];
        let mut shared = BTreeMap::<ImageTy, usize>::new();
        for r in &regions {
            let Some(t) = slot_ty(r.slot) else {
                continue;
            };
            if binding == 0 {
                if !shared.contains_key(&t) {
                    shared.insert(t, images.len());
                    for v in 0..2 {
                        images.push((job_image(&t, false, samples, seed, v).ok_or("sampled image shape")?, None));
                    }
                }
                per_slot[r.slot as usize] = Some(shared[&t] + r.slot as usize % 2);
            } else if r.declared.is_some_and(|u| u.kind == ResourceType::Uav) || typed.contains_key(&(1, r.slot)) || r.table == DIRECT_TABLE {
                per_slot[r.slot as usize] = Some(images.len());
                images.push((job_image(&t, true, false, seed, u64::from(r.slot)).ok_or("storage image shape")?, Some(r.slot as usize)));
            }
        }
        set0_images.insert(binding, per_slot);
    }
    for tp in spec.texels {
        let r = regions.iter().find(|r| r.table == tp.table && r.entry == tp.entry).ok_or_else(|| format!("texel patch for table {} entry {}: no such table", tp.table, tp.entry))?;
        let at = set0_images.get(&tp.binding).and_then(|v| v[r.slot as usize]).ok_or_else(|| format!("texel patch for table {} entry {}: no binding-{} image is bound there", tp.table, tp.entry, tp.binding))?;
        let mut im = images[at].0.clone();
        patch_texels(&mut im, tp.texel).map_err(|e| format!("table {} entry {}: {e}", tp.table, tp.entry))?;
        if tp.binding == 0 {
            set0_images.get_mut(&0).expect("binding 0")[r.slot as usize] = Some(images.len());
            images.push((im, None));
        } else {
            images[at].0 = im;
        }
    }
    let mut root_descs: Vec<RootBinding> = shaders.iter().flat_map(|s| root_bindings(s, resources)).collect();
    root_descs.sort_unstable();
    root_descs.dedup();
    let root_descs = root_descs
        .into_iter()
        .enumerate()
        .map(|(i, b)| (b, fill(seed, (1 << 40) + ((i as u64) << 20), ROOT_DESC_BYTES)))
        .collect();
    let samplers = shaders.iter().map(|s| s.static_samplers.len()).max().unwrap_or(0);
    let longest = shaders.iter().find(|s| s.static_samplers.len() == samplers).map(|s| s.static_samplers.clone()).unwrap_or_default();
    if shaders.iter().any(|s| s.static_samplers[..] != longest[..s.static_samplers.len()]) {
        return Err("the wave32 and wave64 modules disagree on static samplers".into());
    }
    Ok(Fixture {
        layout,
        groups: spec.groups,
        tables,
        regions,
        arena,
        root_descs,
        faults: false,
        set0,
        images,
        set0_images,
        set0_texels,
        samplers: longest.iter().map(sampler_of).collect(),
        constants,
    })
}

pub(crate) const B_GLOBALS: usize = 0;
pub(crate) const B_ROOT: usize = 1;
pub(crate) const B_ARENA: usize = 2;
pub(crate) const B_TABLES: usize = 3;
const B_SHIFTS: usize = 4;
const B_STRIDES: usize = 5;
const B_ZERO: usize = 6;
pub(crate) const B_SINK: usize = 7;
const B_FAULTS: usize = 8;
const B_USER: usize = 9;
pub(crate) const B_LOOP_REPORT: usize = 10;
pub(crate) const B_RT_INSTANCES: usize = 11;
pub(crate) const B_RT_POOL: usize = 12;
pub(crate) const B_ROOT_DESCS: usize = 13;
/// The loop report slot of the lists' layout under `CORPUS_HEAP`: set-0 binding 2 there is a zeroed buffer of every report entry, read back after each dispatch.
pub(crate) const LOOP_SLOT: u32 = Layout::TABLES.loop_slot();
pub(crate) const LOOP_REPORT_BYTES: usize = LOOP_REPORT_ENTRIES as usize * 16;

/// The regions as a shader on records finds them. One no console code declares may be written.
fn views_on_records(regions: &[Region]) -> Vec<BoundView> {
    let what = |r: &Region| match r.declared {
        Some(u) if u.dwords == 8 => Shows::Image,
        declared => Shows::Memory {
            buf: B_ARENA,
            offset: r.offset as u64,
            bytes: r.len as u64,
            kind: declared.map_or(ResourceType::Uav, |u| u.kind),
            stride: declared.map_or(4, |u| u.stride),
            title: 0x0000_1000_0000_0000 + r.offset as u64,
        },
    };
    regions.iter().filter(|r| r.table != DIRECT_TABLE).map(|r| BoundView { table: r.table, entry: r.entry, slot: r.slot, what: what(r) }).collect()
}

impl Fixture {
    fn image_note(&self) -> String {
        let aliased = |b: u32| self.set0.get(&b).map_or(0, BTreeSet::len);
        let bound = |b: u32| {
            let slots = self.set0_images.get(&b).into_iter().flat_map(|v| v.iter().enumerate().filter(|(_, i)| i.is_some()).map(|(s, _)| s as u32));
            let names: Vec<String> = slots.map(|s| self.regions.iter().find(|r| r.slot == s).map_or_else(|| format!("slot{s}"), |r| format!("t{}e{}", r.table, r.entry))).collect();
            match names.len() {
                0..=16 => names.join(","),
                n => format!("{} .. {} ({n} slots)", names[..8].join(","), names[n - 1]),
            }
        };
        format!("[sampled {} types: {}; storage {} types: {}]", aliased(0), bound(0), aliased(1), bound(1))
    }

    pub(crate) fn ud_value(&self, root: RootType, slot: u8, dword: u32) -> u32 {
        ud_word(&self.tables, &self.constants, root, slot, dword)
    }

    /// The job for a module of the lists; one on records is refused by the card unless its records lie at K 0.
    pub(crate) fn job<'a>(&self, s: &'a SpirvShader) -> CorpusJob<'a> {
        self.job_on(s, 0)
    }

    /// `k_high`: of the card whose module this is ([`super::gpu::GpuInfo::k_high`]).
    pub(crate) fn job_on<'a>(&self, s: &'a SpirvShader, k_high: u32) -> CorpusJob<'a> {
        let n_slots = self.layout.n_slots();
        let tables: Vec<u8> = self.layout.heap_table(self.tables.len()).iter().flat_map(|s| s.to_le_bytes()).collect();
        let mut strides = vec![0u8; n_slots * 4];
        for r in &self.regions {
            let stride = r.declared.map_or(4, |u| u.stride.max(1));
            strides[r.slot as usize * 4..r.slot as usize * 4 + 4].copy_from_slice(&stride.to_le_bytes());
        }
        let ud_words = s.user_data.iter().map(|u| u.index + 1).max().unwrap_or(0) as usize;
        let mut user = vec![0u8; (ud_words * 4).max(16)];
        let mut push = [0u8; PUSH_BYTES as usize];
        for u in &s.user_data {
            let v = self.ud_value(u.root, u.slot, u.dword).to_le_bytes();
            user[u.index as usize * 4..u.index as usize * 4 + 4].copy_from_slice(&v);
            if u.index < INLINE_USER_DATA {
                let at = PC_USER_DATA + 4 * u.index as usize;
                push[at..at + 4].copy_from_slice(&v);
            }
        }
        let mut root_buf = vec![0u8; ROOT_OFF_DESCS as usize + 16 * s.root_bindings.len().max(1)];
        if self.set0.contains_key(&5) {
            for k in 0..4usize {
                let at = ROOT_OFF_RTAS_SLOTS as usize + 4 * k;
                root_buf[at..at + 4].copy_from_slice(&1u32.to_le_bytes());
            }
        }
        let rt_instances: Vec<u8> = [0u32, u32::MAX, u32::MAX, u32::MAX].iter().flat_map(|w| w.to_le_bytes()).collect();
        let rt_pool_words: [u32; 12] = [
            1,
            0,
            1,
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            4.0f32.to_bits(),
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            4.0f32.to_bits(),
            0.0f32.to_bits(),
        ];
        let rt_pool: Vec<u8> = rt_pool_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut buffers = vec![
            vec![0u8; 128],
            root_buf,
            self.arena.clone(),
            tables,
            vec![0u8; n_slots * 4],
            strides,
            vec![0u8; SCRATCH],
            vec![0u8; SCRATCH],
            vec![0u8; SCRATCH],
            user,
            vec![0u8; LOOP_REPORT_BYTES],
            rt_instances,
            rt_pool,
        ];
        debug_assert_eq!(buffers.len(), B_ROOT_DESCS);
        buffers.extend(self.root_descs.iter().map(|(_, b)| b.clone()));
        let size = |i: usize, b: &[Vec<u8>]| Some(b[i].len() as u32);
        let mut ptrs = vec![
            JobPtr { buf: B_GLOBALS, at: 0, target: B_TABLES, offset: 0, size: size(B_TABLES, &buffers) },
            JobPtr { buf: B_GLOBALS, at: 16, target: B_SHIFTS, offset: 0, size: size(B_SHIFTS, &buffers) },
            JobPtr { buf: B_GLOBALS, at: 32, target: B_ZERO, offset: 0, size: size(B_ZERO, &buffers) },
            JobPtr { buf: B_GLOBALS, at: 48, target: B_STRIDES, offset: 0, size: size(B_STRIDES, &buffers) },
            JobPtr { buf: B_GLOBALS, at: GLOBAL_OFF_RT_COUNTS as usize, target: B_SINK, offset: 0, size: size(B_SINK, &buffers) },
            JobPtr { buf: B_GLOBALS, at: 80, target: if self.faults { B_FAULTS } else { B_ZERO }, offset: 0, size: size(B_FAULTS, &buffers) },
            JobPtr { buf: B_GLOBALS, at: GLOBAL_OFF_POOL as usize, target: B_RT_POOL, offset: 0, size: size(B_RT_POOL, &buffers) },
            JobPtr { buf: B_ROOT, at: ROOT_OFF_USER_DATA as usize, target: B_USER, offset: 0, size: size(B_USER, &buffers) },
        ];
        for k in 0..4usize {
            ptrs.push(JobPtr { buf: B_ROOT, at: ROOT_OFF_INSTANCES as usize + 16 * k, target: B_RT_INSTANCES, offset: 0, size: size(B_RT_INSTANCES, &buffers) });
        }
        for (i, b) in s.root_bindings.iter().enumerate() {
            let k = self.root_descs.iter().position(|(r, _)| r == b).expect("root binding");
            ptrs.push(JobPtr { buf: B_ROOT, at: ROOT_OFF_DESCS as usize + 16 * i, target: B_ROOT_DESCS + k, offset: 0, size: Some(ROOT_DESC_BYTES as u32) });
        }
        ptrs.push(JobPtr { buf: B_GLOBALS, at: 112, target: B_ZERO, offset: 0, size: None });
        ptrs.push(JobPtr { buf: B_GLOBALS, at: 120, target: B_SINK, offset: 0, size: None });
        let job = CorpusJob {
            spirv: s.spirv_bytes(),
            required_subgroup_size: s.required_subgroup_size,
            groups: self.groups,
            push,
            push_ptrs: vec![(PC_GLOBALS, B_GLOBALS, 0), (PC_ROOT, B_ROOT, 0)],
            buffers,
            ptrs,
            set0: self.set0_bindings(),
            images: self.images.iter().map(|(im, _)| im.clone()).collect(),
            samplers: self.samplers.clone(),
            records: None,
        };
        let Some(plan) = &s.push_plan else { return job };
        let bound = Bound {
            views: views_on_records(&self.regions),
            root_views: self.root_descs.iter().enumerate().map(|(i, (b, _))| (b.slot, (B_ROOT_DESCS + i, 0))).collect(),
            constant: &|slot, dword| self.constants.get(&(slot, dword)).copied(),
            quad_mask: None,
        };
        job.onto_records(Some(plan), None, k_high, self.layout.loop_slot(), &bound).unwrap_or_else(|e| panic!("a job on records: {e}"))
    }

    /// The format of the texel views the fixture binds at set-0 `binding`: one image type there, viewed as `view_format` gives it.
    pub(crate) fn texel_format(&self, binding: u32) -> Option<vk::Format> {
        texel_view(self.set0.get(&binding)?).map(|t| view_format(&t, false))
    }

    pub(crate) fn texel_format_at(&self, binding: u32, slot: u32) -> Option<vk::Format> {
        if let Some(per_slot) = self.set0_texels.get(&binding) {
            return per_slot.get(slot as usize).copied().flatten();
        }
        self.texel_format(binding)
    }

    /// `policy` with a list's element size resolved from the texel view the fixture binds at `slot`.
    pub(crate) fn resolve_policy(&self, policy: Policy, slot: u32) -> Policy {
        match policy {
            Policy::RadixRunsOf { binding, key_shift, count } => match self.texel_format_at(binding, slot) {
                Some(format) => Policy::RadixRuns { elem: JobImage::texel_bytes(format) as usize, key_shift, count },
                None => policy,
            },
            p => p,
        }
    }

    pub(crate) fn set0_bindings(&self) -> Vec<Set0Binding> {
        let mut set0 = Vec::new();
        for &binding in self.set0.keys() {
            if binding == 5 {
                let mut slots = vec![Set0Desc::Accel; TLAS_SLOTS];
                slots[NULL_SLOT as usize] = Set0Desc::Null;
                set0.push(Set0Binding { binding, ty: vk::DescriptorType::ACCELERATION_STRUCTURE_KHR, slots });
                continue;
            }
            let ty = match binding {
                0 => vk::DescriptorType::SAMPLED_IMAGE,
                1 => vk::DescriptorType::STORAGE_IMAGE,
                2 => vk::DescriptorType::STORAGE_BUFFER,
                3 => vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
                _ => vk::DescriptorType::STORAGE_TEXEL_BUFFER,
            };
            let mut slots = vec![Set0Desc::Null; self.layout.n_slots()];
            for r in &self.regions {
                slots[r.slot as usize] = match binding {
                    0 | 1 => self.set0_images.get(&binding).and_then(|v| v[r.slot as usize]).map_or(Set0Desc::Null, |image| Set0Desc::Image { image }),
                    2 => Set0Desc::Buffer { buf: B_ARENA, offset: r.offset as u64, range: r.len as u64 },
                    _ => self
                        .set0_texels
                        .get(&binding)
                        .and_then(|v| v[r.slot as usize])
                        .map_or(Set0Desc::Null, |format| Set0Desc::Texel { buf: B_ARENA, offset: r.offset as u64, range: r.len as u64, format }),
                };
            }
            if binding == 2 {
                slots[self.layout.loop_slot() as usize] = Set0Desc::Buffer { buf: B_LOOP_REPORT, offset: 0, range: LOOP_REPORT_BYTES as u64 };
            }
            debug_assert_eq!(slots[NULL_SLOT as usize], Set0Desc::Null);
            set0.push(Set0Binding { binding, ty, slots });
        }
        set0
    }
}

#[derive(Clone, Debug)]
pub(crate) struct OutRegion {
    pub(crate) name: String,
    pub(crate) source: Source,
    pub(crate) offset: usize,
    pub(crate) len: usize,
    pub(crate) policy: Policy,
    pub(crate) float: bool,
}

pub fn is_f32_format(format: vk::Format) -> bool {
    matches!(format, vk::Format::R32_SFLOAT | vk::Format::R32G32B32A32_SFLOAT | vk::Format::D32_SFLOAT)
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum Source {
    Buffer(usize),
    Image(usize),
}

pub(crate) fn out_regions(spec: &Spec, f: &Fixture) -> Vec<OutRegion> {
    let mut out = Vec::new();
    for r in &f.regions {
        let policy = f.resolve_policy(spec.policies.iter().find(|p| p.0 == r.table && p.1 == r.entry).map_or(Policy::Exact, |p| p.2), r.slot);
        let what = r.declared.map_or_else(|| "undeclared".to_string(), |u| format!("{:?} reg {} stride {}", u.kind, u.lower_bound, u.stride));
        out.push(OutRegion { name: format!("table {} entry {} (slot {}, {what})", r.table, r.entry, r.slot), source: Source::Buffer(B_ARENA), offset: r.offset, len: r.len, policy, float: false });
    }
    if f.faults {
        out.push(OutRegion { name: "fault log".into(), source: Source::Buffer(B_FAULTS), offset: 0, len: SCRATCH, policy: Policy::Exact, float: false });
    }
    for (i, (b, bytes)) in f.root_descs.iter().enumerate() {
        if b.kind == RootDescKind::Uav {
            out.push(OutRegion { name: format!("root UAV u{}", b.slot), source: Source::Buffer(B_ROOT_DESCS + i), offset: 0, len: bytes.len(), policy: Policy::Exact, float: false });
        }
    }
    for (i, (im, slot)) in f.images.iter().enumerate() {
        if let Some(slot) = slot {
            let float = is_f32_format(im.format);
            out.push(OutRegion { name: format!("storage image slot {slot} {:?} {:?}", im.view_type, im.format), source: Source::Image(i), offset: 0, len: im.byte_len() as usize, policy: Policy::Exact, float });
        }
    }
    out
}

/// Upper bound on the ULP distance the owner-approved vendor FP policy accepts between RTX wave32 and RADV.
pub const VENDOR_FP_MAX_ULP: u32 = 32;
pub const VENDOR_FP_TOLERATED: &str = "VENDOR FP TOLERATED";

/// The owner-approved RTX-wave32-vs-RADV float tolerance, applied only to f32 words of float outputs and only once RADV wave64 and wave32 agree bit for bit: finite same-sign values within `VENDOR_FP_MAX_ULP`, two NaNs of any payload, two signed zeros, or a signed zero against an FP32 denormal (one vendor flushing it). One NaN, an infinity against anything else, a sign flip, two nonzero denormals outside the same-sign ULP rule and larger distances never pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VendorFp {
    pub words: usize,
    pub max_ulp: u32,
    pub both_nan: usize,
    pub denorm_zero: usize,
}

impl VendorFp {
    /// Counts one word pair the policy accepts, or returns false; equal words are always accepted and not counted.
    pub fn admit(&mut self, rtx: u32, radv: u32) -> bool {
        if rtx == radv {
            return true;
        }
        let nan = |w: u32| w & 0x7fff_ffff > 0x7f80_0000;
        let inf = |w: u32| w & 0x7fff_ffff == 0x7f80_0000;
        let zero = |w: u32| w & 0x7fff_ffff == 0;
        let zero_exp = |w: u32| w & 0x7f80_0000 == 0;
        let ulp = rtx.abs_diff(radv);
        if nan(rtx) && nan(radv) {
            self.both_nan += 1;
        } else if nan(rtx) || nan(radv) || inf(rtx) || inf(radv) {
            return false;
        } else if (zero(rtx) && zero_exp(radv)) || (zero(radv) && zero_exp(rtx)) {
            self.denorm_zero += 1;
        } else if (rtx ^ radv) >> 31 == 0 && ulp <= VENDOR_FP_MAX_ULP {
            self.max_ulp = self.max_ulp.max(ulp);
        } else {
            return false;
        }
        self.words += 1;
        true
    }

    /// Admits two packed IEEE-754 f16 halves in one 32-bit word when each half is bit-equal, both f16 NaN, or both zero/f16-denorm.
    #[allow(dead_code)]
    pub fn admit_pack2_f16(&mut self, rtx: u32, radv: u32) -> bool {
        if rtx == radv {
            return true;
        }
        let is_nan = |h: u16| (h & 0x7fff) > 0x7c00;
        let is_zero_or_denorm = |h: u16| (h & 0x7fff) < 0x0400;
        let mut both_nan = 0usize;
        let mut denorm_zero = 0usize;
        for (a, b) in [
            ((rtx & 0xffff) as u16, (radv & 0xffff) as u16),
            ((rtx >> 16) as u16, (radv >> 16) as u16),
        ] {
            if a == b {
                continue;
            }
            if is_nan(a) && is_nan(b) {
                both_nan += 1;
            } else if is_zero_or_denorm(a) && is_zero_or_denorm(b) {
                denorm_zero += 1;
            } else {
                return false;
            }
        }
        self.both_nan += both_nan;
        self.denorm_zero += denorm_zero;
        self.words += 1;
        true
    }

    /// The policy over two equally long little-endian f32 regions, or None when any word falls outside it.
    pub fn region(rtx: &[u8], radv: &[u8]) -> Option<VendorFp> {
        if rtx.len() != radv.len() || rtx.len() % 4 != 0 {
            return None;
        }
        let mut fp = VendorFp::default();
        let word = |c: &[u8]| u32::from_le_bytes(c.try_into().expect("4 bytes"));
        rtx.chunks_exact(4).zip(radv.chunks_exact(4)).all(|(a, b)| fp.admit(word(a), word(b))).then_some(fp)
    }
}

impl std::fmt::Display for VendorFp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{VENDOR_FP_TOLERATED} (max_ulp={}, both_nan={}, denorm_zero={}, words={})", self.max_ulp, self.both_nan, self.denorm_zero, self.words)
    }
}

/// One translator loop-cap hit decoded from the loop report: the shader hash, the console offset and whether a per-dispatch step cap fired rather than a loop body cap.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct LoopHit {
    pub(crate) hash: u64,
    pub(crate) offset: u32,
    pub(crate) dispatch_step: bool,
}

impl std::fmt::Display for LoopHit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:016x}@{:#x} {}", self.hash, self.offset, if self.dispatch_step { "dispatch step" } else { "loop body" })
    }
}

/// The loop report one dispatch left in its zeroed buffer: decoded hits, and entries that are neither empty nor a valid report at the entry its own words hash to (a stray write through set-0 slot `LOOP_SLOT`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct LoopReport {
    pub(crate) hits: BTreeSet<LoopHit>,
    pub(crate) corrupt: usize,
}

pub(crate) const LOOP_REPORT_MISSING: &str = "loop report (set-0 slot 3)";

impl LoopReport {
    fn bytes(rb: &CorpusReadback) -> Option<&[u8]> {
        rb.buffers.get(B_LOOP_REPORT).map(Vec::as_slice).filter(|b| b.len() == LOOP_REPORT_BYTES)
    }

    pub(crate) fn read(rb: &CorpusReadback) -> Option<Self> {
        let mut out = LoopReport::default();
        for (at, entry) in Self::bytes(rb)?.chunks_exact(16).enumerate() {
            let d: [u32; 4] = std::array::from_fn(|i| u32::from_le_bytes(entry[4 * i..4 * i + 4].try_into().expect("4 bytes")));
            if d == [0; 4] {
                continue;
            }
            match loop_report_read_with_reason(d) {
                Some((hash, reason, offset)) if vesuvite_shader::emit::loop_report_entry(hash, d[2]) == (at as u32, d) => {
                    out.hits.insert(LoopHit { hash, offset, dispatch_step: reason == LoopReportReason::DispatchStep });
                }
                _ => out.corrupt += 1,
            }
        }
        Some(out)
    }
}

/// What every readable loop report holds, named by run, whatever else is wrong with the run set: invalid entries and decoded loop-cap hits.
fn loop_diagnostics<'a>(runs: impl IntoIterator<Item = (String, &'a CorpusReadback)>) -> Vec<String> {
    let mut out = Vec::new();
    for (id, report) in runs.into_iter().filter_map(|(id, rb)| LoopReport::read(rb).map(|r| (id, r))) {
        if report.corrupt > 0 {
            out.push(format!("LOOP REPORT CORRUPT: {id} left {} invalid loop report entries", report.corrupt));
        }
        if !report.hits.is_empty() {
            let shown: Vec<String> = report.hits.iter().take(SHOWN).map(ToString::to_string).collect();
            out.push(format!("LOOP CAP hit by {id}: {}", shown.join(", ")));
        }
    }
    out
}

/// The region's bytes, or None when the readback is missing or shorter than the region.
pub(crate) fn region_bytes<'a>(rb: &'a CorpusReadback, r: &OutRegion) -> Option<&'a [u8]> {
    let whole: &[u8] = match r.source {
        Source::Buffer(b) => rb.buffers.get(b)?,
        Source::Image(i) => rb.images.get(i)?.as_deref()?,
    };
    whole.get(r.offset..r.offset + r.len)
}

/// Every output region, and the loop report, that the readback lacks or holds short.
pub(crate) fn readback_gaps(rb: &CorpusReadback, regions: &[OutRegion]) -> Vec<String> {
    let mut gaps: Vec<String> = regions.iter().filter(|r| region_bytes(rb, r).is_none()).map(|r| r.name.clone()).collect();
    if LoopReport::bytes(rb).is_none() {
        gaps.push(LOOP_REPORT_MISSING.into());
    }
    gaps
}

/// Whether two outputs of one radix pass agree up to the order the pass leaves free. The list is the first `count` elements: their keys (`(!word >> key_shift) & 0xff` of each element's first dword) must match in order, words may trade places only inside a run of equal keys, as the same multiset, and every other byte, past the list or beside its words, must be identical.
pub fn radix_runs_agree(a: &[u8], b: &[u8], elem: usize, key_shift: u32, count: usize) -> bool {
    let word = |r: &[u8], k: usize| u32::from_le_bytes(r[k * elem..k * elem + 4].try_into().expect("4 bytes"));
    let key = |w: u32| (!w >> key_shift) & 0xff;
    if a[count * elem..] != b[count * elem..] || (0..count).any(|k| a[k * elem + 4..(k + 1) * elem] != b[k * elem + 4..(k + 1) * elem]) {
        return false;
    }
    if (0..count).any(|k| key(word(a, k)) != key(word(b, k))) {
        return false;
    }
    let mut at = 0;
    while at < count {
        let run_key = key(word(a, at));
        let end = (at..count).find(|&k| key(word(a, k)) != run_key).unwrap_or(count);
        let sorted = |r: &[u8]| {
            let mut v: Vec<u32> = (at..end).map(|k| word(r, k)).collect();
            v.sort_unstable();
            v
        };
        if sorted(a) != sorted(b) {
            return false;
        }
        at = end;
    }
    true
}

/// The append slots `region` wrote: the indices of the `record`-byte records that differ from the fixture's initial bytes.
fn written_records(region: &[u8], initial: &[u8], record: usize) -> Vec<usize> {
    region.chunks(record).zip(initial.chunks(record)).enumerate().filter(|(_, (r, i))| r != i).map(|(k, _)| k).collect()
}

fn sorted_records<'a>(region: &'a [u8], slots: &[usize], record: usize) -> Vec<&'a [u8]> {
    let mut v: Vec<&[u8]> = slots.iter().map(|&k| &region[k * record..(k + 1) * record]).collect();
    v.sort_unstable();
    v
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Agreement {
    Exact,
    OrderOnly,
    Differs,
}

/// Byte-exact unless a per-hash spec names the region an append list. Then both sides must write the same append slots (the records that differ from `initial`), hold the same multiset of whole records there, and leave every other byte as it was.
pub(crate) fn agree(a: &[u8], b: &[u8], policy: Policy, initial: &[u8]) -> Agreement {
    if a == b {
        return Agreement::Exact;
    }
    match policy {
        Policy::RadixRuns { elem, key_shift, count } if elem >= 4 && elem % 4 == 0 && key_shift < 32 && a.len() == b.len() && a.len() >= count * elem => {
            if radix_runs_agree(a, b, elem, key_shift, count) { Agreement::OrderOnly } else { Agreement::Differs }
        }
        Policy::Multiset(n) if n > 0 && a.len() == b.len() && a.len() == initial.len() && a.len() % n == 0 => {
            let slots = written_records(a, initial, n);
            if slots == written_records(b, initial, n) && sorted_records(a, &slots, n) == sorted_records(b, &slots, n) { Agreement::OrderOnly } else { Agreement::Differs }
        }
        _ => Agreement::Differs,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Class {
    Exact,
    OrderOnly,
    VendorFp(VendorFp),
    ControlDiffers,
    WaveLowering,
    VendorSplit,
    Mixed,
    Unstable([bool; 3]),
    LoopCap([bool; 3]),
}

impl Class {
    fn describe(self) -> String {
        let runs = |which: [bool; 3]| PRIMARY_RUNS.into_iter().zip(which).filter(|(_, u)| *u).map(|(n, _)| n).collect::<Vec<_>>().join(" and ");
        match self {
            Class::Exact => "every run agrees".into(),
            Class::OrderOnly => "every run holds the same append-list records".into(),
            Class::VendorFp(fp) => format!("{fp}: RADV wave64 and wave32 agree bit for bit; RTX wave32 differs only within the vendor float policy"),
            Class::LoopCap(hit) => format!("LOOP CAP: {} hit the translator's loop cap, so these outputs are truncated and no wave-lowering or vendor attribution holds here", runs(hit)),
            Class::ControlDiffers => "RADV WAVE32 CONTROL DIFFERS: RTX wave32 matches RADV wave64, but the same wave32 module differs on RADV".into(),
            Class::WaveLowering => "WAVE LOWERING: RTX wave32 matches RADV wave32; RADV wave64 differs on the same hardware".into(),
            Class::VendorSplit => "VENDOR SPLIT: RADV wave32 matches RADV wave64; RTX wave32 differs (vendor numerics or undefined behaviour)".into(),
            Class::Mixed => "MIXED: RTX wave32, RADV wave64 and RADV wave32 all differ (vendor and wave lowering at once)".into(),
            Class::Unstable(unstable) => format!("UNSTABLE: {} differs across identical dispatches, so no exact comparison or attribution holds here", runs(unstable)),
        }
    }
}

/// Judges one region from RTX wave32, RADV wave64 and RADV wave32, each given as identical repeated dispatches: any run that disagrees with its own repeats makes the region unstable, and only stable runs are compared pairwise, so wave lowering needs RTX wave32 == RADV wave32 != RADV wave64. RADV wave64 and wave32 must match byte for byte even in an append list, whose record order only RTX may change, and every RADV repeat must match its first byte for byte. With `tolerate` (an f32 region in a variant whose RADV dispatches are all byte-identical), a split of RTX wave32 alone may pass under the vendor float policy.
pub(crate) fn classify(samples: [&[&[u8]]; 3], policy: Policy, tolerate: bool, initial: &[u8]) -> Class {
    let repeat_policy = [policy, Policy::Exact, Policy::Exact];
    let unstable: [bool; 3] = std::array::from_fn(|m| samples[m].iter().any(|x| agree(samples[m][0], x, repeat_policy[m], initial) == Agreement::Differs));
    if unstable.contains(&true) {
        return Class::Unstable(unstable);
    }
    let [rtx32, radv64, radv32] = samples.map(|s| s[0]);
    let pairs = [agree(rtx32, radv64, policy, initial), agree(radv32, radv64, Policy::Exact, initial), agree(rtx32, radv32, policy, initial)];
    let repeats_reordered = samples[0].iter().any(|x| agree(rtx32, x, policy, initial) == Agreement::OrderOnly);
    match pairs.map(|a| a != Agreement::Differs) {
        [true, true, true] if repeats_reordered || pairs.contains(&Agreement::OrderOnly) => Class::OrderOnly,
        [true, true, true] => Class::Exact,
        [true, false, false] => Class::ControlDiffers,
        [_, false, true] => Class::WaveLowering,
        [false, true, false] if tolerate && radv64 == radv32 => VendorFp::region(rtx32, radv64).map_or(Class::VendorSplit, Class::VendorFp),
        [false, true, false] => Class::VendorSplit,
        _ => Class::Mixed,
    }
}

fn word_diffs(samples: [&[&[u8]]; 3]) -> Vec<String> {
    let w = |x: &[u8], i: usize| x.get(4 * i..4 * i + 4).map_or(0, |s| u32::from_le_bytes(s.try_into().expect("4 bytes")));
    let words = samples.iter().flat_map(|s| s.iter()).map(|r| r.len()).max().unwrap_or(0) / 4;
    let first = samples[0][0];
    let bad: Vec<usize> = (0..words).filter(|&i| samples.iter().flat_map(|s| s.iter()).any(|r| w(r, i) != w(first, i))).collect();
    let show = |s: &[&[u8]], i: usize| {
        let vals: Vec<u32> = s.iter().map(|r| w(r, i)).collect();
        if vals.iter().all(|&v| v == vals[0]) {
            format!("{:#010x}", vals[0])
        } else {
            format!("per repeat [{}]", vals.iter().map(|v| format!("{v:#010x}")).collect::<Vec<_>>().join(" "))
        }
    };
    let mut out: Vec<String> = bad
        .iter()
        .take(SHOWN)
        .map(|&i| format!("      +{:#06x}: RTX wave32 {}, RADV wave64 {}, RADV wave32 {}", 4 * i, show(samples[0], i), show(samples[1], i), show(samples[2], i)))
        .collect();
    if bad.len() > SHOWN {
        out.push(format!("      ... {} words differ in all", bad.len()));
    }
    out
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Verdict {
    Exact,
    OrderOnly(usize),
    /// Passes: every region agrees except float regions within the vendor float policy, each logged.
    Tolerated { order_only: usize, regions: Vec<String> },
    /// Fails; `tolerated` keeps the float regions that alone would have passed under the vendor float policy.
    Divergent { divergent: Vec<String>, unstable: Vec<String>, tolerated: Vec<String> },
    Incomplete(String),
}

pub struct Outcome {
    pub hash: u64,
    pub offset: usize,
    pub name: String,
    pub stratum: String,
    pub variant: usize,
    pub seed: u64,
    pub runs: Vec<String>,
    pub writes: String,
    pub verdict: Verdict,
    pub complete: Vec<RunId>,
}

/// One physical device by its place in the host list, its Vulkan device UUID and its name.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct DeviceId {
    pub index: usize,
    pub uuid: [u8; 16],
    pub name: String,
}

impl std::fmt::Display for DeviceId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "gpu{} {} [{}]", self.index, self.name, self.uuid[..8].iter().map(|b| format!("{b:02x}")).collect::<String>())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Mode {
    RtxW32,
    RadvW64,
    RadvW32,
}

impl Mode {
    pub(crate) const ALL: [Mode; 3] = [Mode::RtxW32, Mode::RadvW64, Mode::RadvW32];

    fn label(self) -> &'static str {
        PRIMARY_RUNS[self as usize]
    }

    const fn vendor(self) -> u32 {
        match self {
            Mode::RtxW32 => VENDOR_NVIDIA,
            Mode::RadvW64 | Mode::RadvW32 => VENDOR_AMD,
        }
    }

    const fn wave(self) -> u32 {
        match self {
            Mode::RtxW32 | Mode::RadvW32 => 32,
            Mode::RadvW64 => 64,
        }
    }
}

/// What the module of each mode is translated with. On lists the wave32 module is one for both cards; on records each card has its records at addresses of its own, which are compiled in.
pub(crate) fn caps_by_mode(caps: SpirvExtCaps, on_records: bool) -> [SpirvExtCaps; 3] {
    let own = on_records && caps.k_high == SpirvExtCaps::MANY_K;
    Mode::ALL.map(|mode| if own { SpirvExtCaps { k_high: k_high_of(mode.vendor()), ..caps } } else { caps })
}

/// One dispatch: the device, the module's wave mode and the repeat index.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct RunId {
    pub(crate) device: DeviceId,
    pub(crate) mode: Mode,
    pub(crate) repeat: usize,
}

impl std::fmt::Display for RunId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}#{} on {}", self.mode.label(), self.repeat, self.device)
    }
}

/// The one RTX wave32 device and the one RADV wave64 device a run dispatches on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct GpuPair {
    pub(crate) caps: SpirvExtCaps,
    pub(crate) rtx: DeviceId,
    pub(crate) radv: DeviceId,
}

impl GpuPair {
    pub(crate) fn device(&self, mode: Mode) -> &DeviceId {
        if mode == Mode::RtxW32 { &self.rtx } else { &self.radv }
    }

    /// Every run identity a judged entry needs, in `Mode::ALL` then repeat order.
    pub(crate) fn required(&self) -> Vec<RunId> {
        Mode::ALL.into_iter().flat_map(|mode| (0..REPEATS).map(move |repeat| RunId { device: self.device(mode).clone(), mode, repeat })).collect()
    }
}

/// Picks the lowest-indexed RTX wave32 device and the lowest-indexed RADV wave64 device; every other device is named as not targeted and never dispatched on.
pub(crate) fn select_pair(devices: &[(DeviceId, GpuInfo)]) -> Result<(GpuPair, Vec<String>), String> {
    let pick = |vendor: u32, wave: u32| devices.iter().filter(|(_, i)| i.vendor == vendor && i.host_wave() == wave).min_by_key(|(d, _)| d.index);
    let (Some((rtx, rtx_info)), Some((radv, radv_info))) = (pick(VENDOR_NVIDIA, 32), pick(VENDOR_AMD, 64)) else {
        return Err(format!("no RTX wave32 + RADV wave64 pair ({:?})", devices.iter().map(|(d, i)| format!("{d} {}", i.label())).collect::<Vec<_>>()));
    };
    let ignored = devices.iter().filter(|(d, _)| d != rtx && d != radv).map(|(d, _)| format!("{d} (not targeted)")).collect();
    let caps = SpirvExtCaps::common([rtx_info.spirv_caps(), radv_info.spirv_caps()]);
    Ok((GpuPair { rtx: rtx.clone(), radv: radv.clone(), caps }, ignored))
}

pub(crate) struct Run {
    pub(crate) id: RunId,
    pub(crate) out: Result<CorpusReadback, String>,
}

fn translate_checked(name: &str, bytes: &[u8], wave: u32, layout: Layout, caps: SpirvExtCaps) -> Result<(SpirvShader, VerifiedProvenance), String> {
    let (s, prov) = translate_container_in_heap_with_provenance(name, bytes, wave, Some(layout.heap()), caps)?;
    spirv_val(s.spirv_bytes()).map_err(|e| format!("spirv-val (wave{wave}): {e}"))?;
    verify_v2_provenance(&prov).map_err(|e| format!("provenance (wave{wave}): {e}"))?;
    admit(&s)?;
    Ok((s, prov))
}

fn output_digest(rb: &CorpusReadback, regions: &[OutRegion]) -> String {
    let mut h = blake3::Hasher::new();
    for r in regions {
        h.update(region_bytes(rb, r).unwrap_or(&[]));
    }
    h.finalize().to_hex()[..12].to_string()
}

fn execute(f: &Fixture, pr: &Prepared, pair: &GpuPair) -> Vec<Run> {
    let mut runs = Vec::new();
    for (device, modes) in [(&pair.rtx, &[Mode::RtxW32][..]), (&pair.radv, &[Mode::RadvW64, Mode::RadvW32][..])] {
        let gpu = host().gpus.get(device.index).map(|g| g.lock().unwrap_or_else(|e| e.into_inner()));
        let mismatch = match &gpu {
            None => Some(format!("{device} is not on this host")),
            Some(g) if g.device_uuid() != device.uuid || g.info.name != device.name => Some(format!("{device} no longer names the selected device ({} {:02x?})", g.info.name, &g.device_uuid()[..8])),
            Some(_) => None,
        };
        let mut gpu = gpu;
        for repeat in 0..REPEATS {
            for &mode in modes {
                let id = RunId { device: device.clone(), mode, repeat };
                let out = match (&mut gpu, &mismatch) {
                    // With the module's own K, not the card's: a card with its records elsewhere refuses it.
                    (Some(g), None) => g.run_corpus(&pr.job(f, mode)),
                    (_, why) => Err(why.clone().unwrap_or_default()),
                };
                runs.push(Run { id, out });
            }
        }
    }
    runs
}

pub(crate) struct Prepared {
    pub(crate) resources: Vec<UsedResource>,
    name: String,
    pub(crate) w32: SpirvShader,
    pub(crate) w32_provenance: VerifiedProvenance,
    pub(crate) w64: SpirvShader,
    pub(crate) w64_provenance: VerifiedProvenance,
    /// The wave32 module of the RADV control where it cannot be `w32`.
    pub(crate) control: Option<(SpirvShader, VerifiedProvenance)>,
    /// What each mode's module was translated with.
    k_high: [u32; 3],
}

impl Prepared {
    pub(crate) fn views(&self) -> Vec<FixtureShader<'_>> {
        let control = self.control.iter().map(|(s, provenance)| FixtureShader::V2(s, provenance));
        [FixtureShader::V2(&self.w32, &self.w32_provenance), FixtureShader::V2(&self.w64, &self.w64_provenance)].into_iter().chain(control).collect()
    }

    /// The job of `f` for the module of `mode`.
    pub(crate) fn job(&self, f: &Fixture, mode: Mode) -> CorpusJob<'_> {
        let module = match (mode, &self.control) {
            (Mode::RtxW32, _) | (Mode::RadvW32, None) => &self.w32,
            (Mode::RadvW32, Some((control, _))) => control,
            (Mode::RadvW64, _) => &self.w64,
        };
        f.job_on(module, self.k_high[mode as usize])
    }
}

pub(crate) fn prepare(corpus: &Corpus, rec: &Record, layout: Layout, caps: SpirvExtCaps) -> Result<Prepared, String> {
    let bytes = corpus.bytes(rec);
    let p = native(bytes).ok_or("no native program")?;
    let name = format!("{:016x}", rec.hash);
    let of = caps_by_mode(caps, on_records());
    let translated = |mode: Mode| translate_checked(&name, bytes, mode.wave(), layout, of[mode as usize]);
    let (w32, w32_provenance) = translated(Mode::RtxW32)?;
    let (w64, w64_provenance) = translated(Mode::RadvW64)?;
    let control = if of[Mode::RadvW32 as usize] == of[Mode::RtxW32 as usize] { None } else { Some(translated(Mode::RadvW32)?) };
    Ok(Prepared { resources: p.resources().copied().collect(), name, w32, w32_provenance, w64, w64_provenance, control, k_high: of.map(|caps| caps.k_high) })
}

fn coverage_search(spec: &Spec, pr: &Prepared, n: u64, pair: &GpuPair) -> Result<(), String> {
    let g = host().gpus.get(pair.radv.index).ok_or("coverage search runs on the selected RADV wave64 GPU")?;
    let mut ranked = Vec::new();
    for seed in 1..=n {
        let f = build_fixture_with_provenance(spec, &pr.resources, &pr.views(), seed, 0)?;
        let regions = out_regions(spec, &f);
        let initial = f.job_initial();
        let mut g = g.lock().unwrap_or_else(|e| e.into_inner());
        let job = pr.job(&f, Mode::RadvW64);
        let rb = g.run_corpus(&job)?;
        let written: Vec<&str> = regions.iter().filter(|r| region_bytes(&rb, r) != region_bytes(&initial, r)).map(|r| r.name.as_str()).collect();
        ranked.push((written.len(), seed, written.join("; ")));
    }
    ranked.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    for (n, seed, which) in ranked.iter().take(8) {
        eprintln!("corpus_diff search {}: seed {seed} writes {n} regions: {which}", pr.name);
    }
    Ok(())
}

/// The readbacks of exactly the `required` runs, grouped by mode in repeat order. Any run outside `required`, any required run that did not run or ran more than once, and any failed or truncated readback refuses the whole set.
pub(crate) fn gather<'a>(runs: &'a [Run], regions: &[OutRegion], required: &[RunId]) -> Result<[Vec<&'a CorpusReadback>; 3], String> {
    if let Some(stray) = runs.iter().find(|r| !required.contains(&r.id)) {
        return Err(format!("stray run {} outside the selected pair's run manifest", stray.id));
    }
    let mut out: [Vec<&CorpusReadback>; 3] = Default::default();
    for id in required {
        let matching: Vec<&Run> = runs.iter().filter(|r| r.id == *id).collect();
        let run = match matching[..] {
            [] => return Err(format!("{id} did not run")),
            [run] => run,
            _ => return Err(format!("{id} ran {} times", matching.len())),
        };
        let rb = run.out.as_ref().map_err(|e| format!("{id}: {e}"))?;
        let gaps = readback_gaps(rb, regions);
        if !gaps.is_empty() {
            return Err(format!("{id}: truncated readback for {}", gaps.join("; ")));
        }
        out[id.mode as usize].push(rb);
    }
    if out.iter().any(|s| s.len() != REPEATS) {
        return Err(format!("the run manifest does not hold {REPEATS} repeats of every mode"));
    }
    Ok(out)
}

/// Each run that read back every output region, duplicates kept.
pub(crate) fn complete_runs(runs: &[Run], regions: &[OutRegion]) -> Vec<RunId> {
    runs.iter().filter(|r| r.out.as_ref().is_ok_and(|rb| readback_gaps(rb, regions).is_empty())).map(|r| r.id.clone()).collect()
}

/// Judges every region, plus notes on loop-cap hits. Any decoded loop-cap hit fails the whole variant as LOOP CAP, since every output after a capped loop is truncated, and relabels each region that is not exact; a loop report holding anything but valid entries fails on its own. The vendor float policy applies only while every region's RADV wave64 and wave32 dispatches are byte-identical, and tolerated regions stay listed when the variant fails for another reason.
pub(crate) fn compare_runs(regions: &[OutRegion], rbs: &[Vec<&CorpusReadback>; 3], initial: &CorpusReadback) -> (Verdict, Vec<String>) {
    let Some(loops) = rbs.iter().map(|s| s.iter().map(|rb| LoopReport::read(rb)).collect::<Option<Vec<_>>>()).collect::<Option<Vec<_>>>() else {
        return (Verdict::Incomplete(format!("{LOOP_REPORT_MISSING} is missing from a readback")), Vec::new());
    };
    let hit: [bool; 3] = std::array::from_fn(|m| loops[m].iter().any(|r| !r.hits.is_empty()));
    let mut notes = Vec::new();
    let mut order_only = 0;
    let mut tolerated = Vec::new();
    let mut divergent = Vec::new();
    let mut unstable = Vec::new();
    for (m, reports) in loops.iter().enumerate() {
        let hits: BTreeSet<LoopHit> = reports.iter().flat_map(|r| r.hits.iter().copied()).collect();
        if !hits.is_empty() {
            let shown: Vec<String> = hits.iter().take(SHOWN).map(ToString::to_string).collect();
            let dispatches = reports.iter().filter(|r| !r.hits.is_empty()).count();
            notes.push(format!("LOOP CAP hit by {} in {dispatches} of {} dispatches: {}", PRIMARY_RUNS[m], reports.len(), shown.join(", ")));
        }
        let corrupt: usize = reports.iter().map(|r| r.corrupt).sum();
        if corrupt > 0 {
            let dispatches = reports.iter().filter(|r| r.corrupt > 0).count();
            divergent.push(format!("    {LOOP_REPORT_MISSING}: LOOP REPORT CORRUPT: {} left {corrupt} invalid entries in {dispatches} of {} dispatches", PRIMARY_RUNS[m], reports.len()));
        }
    }
    if hit.contains(&true) {
        divergent.push(format!("    {LOOP_REPORT_MISSING}: {}", Class::LoopCap(hit).describe()));
    }
    let mut samples = Vec::new();
    for r in regions {
        let Some(bytes) = rbs.iter().map(|s| s.iter().map(|rb| region_bytes(rb, r)).collect::<Option<Vec<&[u8]>>>()).collect::<Option<Vec<_>>>() else {
            return (Verdict::Incomplete(format!("{} is missing from a readback", r.name)), notes);
        };
        if bytes.iter().any(Vec::is_empty) {
            return (Verdict::Incomplete(format!("{}: a primary run has no readback", r.name)), notes);
        }
        samples.push(bytes);
    }
    let radv_exact = samples.iter().all(|b| b[1].iter().chain(&b[2]).all(|x| *x == b[1][0]));
    for (r, bytes) in regions.iter().zip(&samples) {
        let samples = [&bytes[0][..], &bytes[1][..], &bytes[2][..]];
        let mut class = classify(samples, r.policy, r.float && radv_exact, region_bytes(initial, r).unwrap_or(&[]));
        if hit.contains(&true) && !matches!(class, Class::Exact | Class::OrderOnly) {
            class = Class::LoopCap(hit);
        }
        let line = || format!("    {} ({:?}): {}\n{}", r.name, r.policy, class.describe(), word_diffs(samples).join("\n"));
        match class {
            Class::Exact => {}
            Class::OrderOnly => order_only += 1,
            Class::VendorFp(_) => tolerated.push(line()),
            Class::Unstable(_) => unstable.push(line()),
            Class::ControlDiffers | Class::WaveLowering | Class::VendorSplit | Class::Mixed | Class::LoopCap(_) => divergent.push(line()),
        }
    }
    let verdict = if !divergent.is_empty() || !unstable.is_empty() {
        Verdict::Divergent { divergent, unstable, tolerated }
    } else if !tolerated.is_empty() {
        Verdict::Tolerated { order_only, regions: tolerated }
    } else if order_only > 0 {
        Verdict::OrderOnly(order_only)
    } else {
        Verdict::Exact
    };
    (verdict, notes)
}

pub(crate) fn judge(spec: &Spec, f: &Fixture, runs: &[Run], required: &[RunId]) -> (Verdict, String, Vec<RunId>) {
    let regions = out_regions(spec, f);
    let initial = f.job_initial();
    let rb_of = |mode: Mode| runs.iter().find(|r| r.id.mode == mode && r.id.repeat == 0).and_then(|r| r.out.as_ref().ok());
    let writes = match rb_of(Mode::RadvW64).or_else(|| rb_of(Mode::RtxW32)) {
        Some(rb) => {
            let changed = regions.iter().filter(|r| region_bytes(rb, r) != region_bytes(&initial, r)).count();
            format!("{changed} of {} output regions written", regions.len())
        }
        None => "no readback".into(),
    };
    let (verdict, notes) = match gather(runs, &regions, required) {
        Ok(rbs) => compare_runs(&regions, &rbs, &initial),
        Err(e) => {
            let loops = loop_diagnostics(runs.iter().filter_map(|r| r.out.as_ref().ok().map(|rb| (r.id.to_string(), rb))));
            (Verdict::Incomplete(std::iter::once(e).chain(loops).collect::<Vec<_>>().join("; ")), Vec::new())
        }
    };
    let writes = notes.iter().fold(writes, |w, n| format!("{w}; {n}"));
    (verdict, writes, complete_runs(runs, &regions))
}

impl Fixture {
    pub(crate) fn job_initial(&self) -> CorpusReadback {
        let mut buffers = vec![Vec::new(); B_ROOT_DESCS];
        buffers[B_ARENA] = self.arena.clone();
        buffers[B_FAULTS] = vec![0u8; SCRATCH];
        buffers.extend(self.root_descs.iter().map(|(_, b)| b.clone()));
        CorpusReadback { buffers, images: self.images.iter().map(|(im, s)| s.map(|_| im.texels.clone())).collect() }
    }
}

fn run_variants(spec: &Spec, pr: &Prepared, rec: &Record, stratum: &str, pair: &GpuPair) -> Vec<Outcome> {
    let required = pair.required();
    let mut out = Vec::new();
    for (variant, &seed) in spec.seeds.iter().enumerate() {
        let describe = |fixture: String| format!("{} wg={:?} sub32={:?} sub64={:?} lds32={:?} seed={seed}{fixture}", spec.name, pr.w64.workgroup_size, pr.w32.required_subgroup_size, pr.w64.required_subgroup_size, pr.w32.lds_meetings);
        let mut o = Outcome {
            hash: rec.hash,
            offset: rec.offset,
            name: describe(String::new()),
            stratum: stratum.to_string(),
            variant,
            seed,
            runs: Vec::new(),
            writes: "not executed".into(),
            verdict: Verdict::Incomplete("not executed".into()),
            complete: Vec::new(),
        };
        match build_fixture_with_provenance(spec, &pr.resources, &pr.views(), seed, variant) {
            Err(e) => o.verdict = Verdict::Incomplete(format!("fixture refused: {e}")),
            Ok(f) => {
                let runs = execute(&f, pr, pair);
                let regions = out_regions(spec, &f);
                (o.verdict, o.writes, o.complete) = judge(spec, &f, &runs, &required);
                o.name = describe(format!(" groups={:?} images={}", f.groups, f.image_note()));
                o.runs = runs
                    .iter()
                    .map(|r| match &r.out {
                        Ok(rb) => format!("{}: read back {} buffers + {} images, output digest {}", r.id, rb.buffers.len(), rb.images.iter().flatten().count(), output_digest(rb, &regions)),
                        Err(e) => format!("{}: FAILED {e}", r.id),
                    })
                    .collect();
            }
        }
        out.push(o);
    }
    out
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Expected {
    hash: u64,
    variant: usize,
    seed: u64,
    what: String,
}

pub(crate) fn expected(spec: &Spec, hash: u64, what: &str) -> Vec<Expected> {
    spec.seeds.iter().enumerate().map(|(variant, &seed)| Expected { hash, variant, seed, what: what.to_string() }).collect()
}

/// Every manifest entry must have exactly one outcome, judged from exactly one complete readback of each required run identity and of nothing else.
pub(crate) fn enforce_manifest(manifest: &[Expected], outcomes: &[Outcome], required: &[RunId]) -> Vec<String> {
    let mut bad = Vec::new();
    let matches = |e: &Expected, o: &Outcome| o.hash == e.hash && o.variant == e.variant && o.seed == e.seed;
    for e in manifest {
        let tag = format!("{:016x} v{} seed {} ({})", e.hash, e.variant, e.seed, e.what);
        let found: Vec<&Outcome> = outcomes.iter().filter(|o| matches(e, o)).collect();
        let [o] = found[..] else {
            bad.push(if found.is_empty() { format!("{tag}: in the manifest but never executed") } else { format!("{tag}: executed {} times", found.len()) });
            continue;
        };
        if let Verdict::Incomplete(why) = &o.verdict {
            bad.push(format!("{tag}: skipped or incomplete: {why}"));
        }
        let count = |id: &RunId| o.complete.iter().filter(|c| *c == id).count();
        let missing: Vec<String> = required.iter().filter(|id| count(id) == 0).map(ToString::to_string).collect();
        if !missing.is_empty() {
            bad.push(format!("{tag}: no complete readback from {}", missing.join(", ")));
        }
        for id in required.iter().filter(|id| count(id) > 1) {
            bad.push(format!("{tag}: {} complete readbacks from {id}", count(id)));
        }
        for id in o.complete.iter().filter(|c| !required.contains(c)) {
            bad.push(format!("{tag}: readback from stray run {id}"));
        }
    }
    for o in outcomes.iter().filter(|o| !manifest.iter().any(|e| matches(e, o))) {
        bad.push(format!("{:016x} v{} seed {}: executed outside the manifest", o.hash, o.variant, o.seed));
    }
    bad
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RunConfig {
    pub(crate) strict: bool,
    pub(crate) search: Option<u64>,
    pub(crate) only: Option<BTreeSet<u64>>,
    pub(crate) sweep: usize,
}

pub(crate) fn run_config(get: &dyn Fn(&str) -> Option<String>) -> Result<RunConfig, String> {
    let strict = get("VSV_ORACLE_REQUIRE_CORPUS").is_some_and(|v| v == "1");
    let search = get("VSV_ORACLE_CORPUS_SEARCH").map(|v| v.trim().parse::<u64>().map_err(|e| format!("VSV_ORACLE_CORPUS_SEARCH={v}: {e}"))).transpose()?;
    let only = get("VSV_ORACLE_CORPUS_ONLY")
        .map(|v| v.split(',').map(|h| u64::from_str_radix(h.trim(), 16).map_err(|e| format!("VSV_ORACLE_CORPUS_ONLY: {h}: {e}"))).collect::<Result<BTreeSet<u64>, String>>())
        .transpose()?;
    let sweep = get("VSV_ORACLE_CORPUS_SWEEP").map_or(Ok(DEFAULT_SWEEP_PER_STRATUM), |v| v.trim().parse::<usize>().map_err(|e| format!("VSV_ORACLE_CORPUS_SWEEP={v}: {e}")))?;
    if strict {
        if search.is_some() {
            return Err("VSV_ORACLE_CORPUS_SEARCH replaces the differential with a seed search; a strict run (VSV_ORACLE_REQUIRE_CORPUS=1) must judge every seed".into());
        }
        if only.is_some() {
            return Err("VSV_ORACLE_CORPUS_ONLY narrows the run; a strict run (VSV_ORACLE_REQUIRE_CORPUS=1) covers every seed and the whole sweep".into());
        }
        if sweep < DEFAULT_SWEEP_PER_STRATUM {
            return Err(format!("VSV_ORACLE_CORPUS_SWEEP={sweep} disables or narrows the sweep below {DEFAULT_SWEEP_PER_STRATUM} per stratum; a strict run (VSV_ORACLE_REQUIRE_CORPUS=1) keeps it"));
        }
    }
    Ok(RunConfig { strict, search, only, sweep })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Stratum {
    pub wave_ops: bool,
    pub lds: bool,
    pub wide: bool,
}

impl std::fmt::Display for Stratum {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}/{}/{}", if self.wave_ops { "waveops" } else { "nowaveops" }, if self.lds { "lds" } else { "nolds" }, if self.wide { "wg>64" } else { "wg<=64" })
    }
}

const WAVE_OPS: [&str; 9] = ["v_mbcnt", "s_bcnt1", "s_ff1", "readlane", "readfirstlane", "permlane", "swizzle", "bpermute", "ds_permute"];

pub fn prefilter(p: &NativeProgram) -> Result<(), &'static str> {
    if p.stage != HwStage::Cs {
        return Err("not a compute program");
    }
    if !p.wave64 {
        return Err("console wave32 program");
    }
    let ok = |r: RootType| matches!(r, RootType::Table | RootType::Constants | RootType::Descriptor | RootType::ImmediateSampler);
    if !p.layout.iter().all(|l| ok(l.root)) || !p.resources().all(|u| ok(u.root)) {
        return Err("heap-direct or unknown root parameters");
    }
    Ok(())
}

pub fn stratum_of(p: &NativeProgram) -> Stratum {
    let StageIo::Cs(cs) = &p.io else { unreachable!("prefiltered to compute") };
    let names: Vec<&str> = vesuvite_shader::gfx10::decode(&p.code).unwrap_or_default().iter().filter_map(|i| i.name()).collect();
    Stratum {
        wave_ops: names.iter().any(|n| WAVE_OPS.iter().any(|w| n.contains(w))),
        lds: cs.lds_bytes() > 0,
        wide: cs.threads.iter().product::<u32>() > 64,
    }
}

fn report(o: &Outcome) {
    let v = match &o.verdict {
        Verdict::Exact => "EXACT".to_string(),
        Verdict::OrderOnly(n) => format!("ORDER-ONLY in {n} append-list regions"),
        Verdict::Tolerated { order_only, regions } => format!("{VENDOR_FP_TOLERATED} in {} float regions (ORDER-ONLY in {order_only})\n{}", regions.len(), regions.join("\n")),
        Verdict::Divergent { divergent, unstable, tolerated } => {
            let mut parts = Vec::new();
            if !divergent.is_empty() {
                parts.push(format!("DIVERGENT in {} regions\n{}", divergent.len(), divergent.join("\n")));
            }
            if !unstable.is_empty() {
                parts.push(format!("UNSTABLE in {} exact regions\n{}", unstable.len(), unstable.join("\n")));
            }
            if !tolerated.is_empty() {
                parts.push(format!("{VENDOR_FP_TOLERATED} in {} float regions\n{}", tolerated.len(), tolerated.join("\n")));
            }
            parts.join("\n")
        }
        Verdict::Incomplete(e) => format!("INCOMPLETE: {e}"),
    };
    eprintln!("corpus_diff {:016x} @{:#x} [{}] v{} {}: {}; {v}", o.hash, o.offset, o.stratum, o.variant, o.name, o.writes);
    for r in &o.runs {
        eprintln!("    {r}");
    }
}

pub fn run_real_corpus_diff() {
    let cfg = run_config(&|name| std::env::var(name).ok()).unwrap_or_else(|e| panic!("corpus_diff: {e}"));
    let path = corpus_path();
    let data = match std::fs::read(&path) {
        Ok(d) => d,
        Err(e) => {
            assert!(!cfg.strict, "VSV_ORACLE_REQUIRE_CORPUS=1: cannot read the corpus at {}: {e}", path.display());
            eprintln!("corpus_diff: skipped, no corpus at {} ({e})", path.display());
            return;
        }
    };
    let corpus = parse_corpus(data).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let devices: Vec<(DeviceId, GpuInfo)> = host()
        .gpus
        .iter()
        .enumerate()
        .map(|(index, g)| {
            let g = g.lock().unwrap_or_else(|e| e.into_inner());
            (DeviceId { index, uuid: g.device_uuid(), name: g.info.name.clone() }, g.info.clone())
        })
        .collect();
    let pair = match select_pair(&devices) {
        Ok((pair, ignored)) => {
            eprintln!("corpus_diff: RTX wave32 on {}, RADV wave64 + wave32 on {}; {REPEATS} dispatches per mode; other devices {ignored:?}", pair.rtx, pair.radv);
            pair
        }
        Err(e) => {
            assert!(!cfg.strict && !env_on("VSV_ORACLE_REQUIRE_DUAL_GPU"), "VSV_ORACLE_REQUIRE_CORPUS=1 or VSV_ORACLE_REQUIRE_DUAL_GPU=1: {e} (skipped {:?})", host().skipped);
            eprintln!("corpus_diff: skipped, {e}");
            return;
        }
    };
    let _flush = host().flush_guard();
    let required = pair.required();
    eprintln!("corpus_diff: {} unique records ({} duplicates) in {}; {cfg:?}", corpus.records.len(), corpus.duplicates, path.display());
    if !vesuvite_shader::emit::loop_report() {
        eprintln!("corpus_diff: loop report off (needs vesuvite-shader `diagnostics` and VSV_LOOP_REPORT=1); loop-cap hits cannot be told from wave lowering or vendor splits");
    }
    let wanted = |h: u64| cfg.only.as_ref().is_none_or(|o| o.contains(&h));
    let mut manifest = Vec::new();
    let mut outcomes = Vec::new();
    let mut failures = Vec::new();
    for spec in SEEDS.iter().filter(|s| wanted(s.hash)) {
        manifest.extend(expected(spec, spec.hash, spec.name));
        let Some(rec) = corpus.find(spec.hash) else {
            failures.push(format!("required seed {:016x} ({}) is not in the corpus", spec.hash, spec.name));
            continue;
        };
        match prepare(&corpus, &rec, spec.layout, pair.caps) {
            Ok(pr) => match cfg.search {
                Some(n) => {
                    if let Err(e) = coverage_search(spec, &pr, n, &pair) {
                        failures.push(format!("seed search on {:016x} ({}): {e}", spec.hash, spec.name));
                    }
                }
                None => outcomes.extend(run_variants(spec, &pr, &rec, "seed", &pair)),
            },
            Err(e) => failures.push(format!("required seed {:016x} ({}) @{:#x} was not admitted: {e}", spec.hash, spec.name, rec.offset)),
        }
    }
    let per = cfg.sweep;
    let mut census = BTreeMap::<String, usize>::new();
    let mut candidates = Vec::new();
    for rec in &corpus.records {
        let key = match native(corpus.bytes(rec)) {
            None => "unparsable container".to_string(),
            Some(p) => match prefilter(&p) {
                Err(why) => why.to_string(),
                Ok(()) if SEEDS.iter().any(|s| s.hash == rec.hash) => "required seed".into(),
                Ok(()) if !wanted(rec.hash) => "filtered out by VSV_ORACLE_CORPUS_ONLY".into(),
                Ok(()) => {
                    candidates.push(*rec);
                    "wave64 compute candidate".into()
                }
            },
        };
        *census.entry(key).or_default() += 1;
    }
    candidates.sort_by_key(|r| r.hash);
    let mut admitted = BTreeMap::<Stratum, usize>::new();
    let mut tried = BTreeMap::<Stratum, usize>::new();
    let mut exclusions = BTreeMap::<String, usize>::new();
    let mut examined = 0;
    let all_strata = 8;
    for rec in &candidates {
        if per == 0 || (tried.len() == all_strata && tried.keys().all(|s| admitted.get(s).is_some_and(|&n| n >= per) || tried[s] >= 4 * per)) {
            break;
        }
        let p = native(corpus.bytes(rec)).expect("parsed in the census");
        let st = stratum_of(&p);
        if admitted.get(&st).is_some_and(|&n| n >= per) || tried.get(&st).is_some_and(|&n| n >= 4 * per) {
            continue;
        }
        *tried.entry(st).or_default() += 1;
        examined += 1;
        match prepare(&corpus, rec, SWEEP_SPEC.layout, pair.caps) {
            Ok(pr) => {
                *admitted.entry(st).or_default() += 1;
                match cfg.search {
                    Some(n) => {
                        if let Err(e) = coverage_search(&SWEEP_SPEC, &pr, n, &pair) {
                            failures.push(format!("seed search on {:016x}: {e}", rec.hash));
                        }
                    }
                    None => {
                        manifest.extend(expected(&SWEEP_SPEC, rec.hash, &st.to_string()));
                        outcomes.extend(run_variants(&SWEEP_SPEC, &pr, rec, &st.to_string(), &pair));
                    }
                }
            }
            Err(e) => {
                let reason = e.split(" at ").next().unwrap_or(&e).chars().take(96).collect::<String>();
                *exclusions.entry(reason).or_default() += 1;
            }
        }
    }
    eprintln!("corpus_diff census: {census:?}");
    eprintln!("corpus_diff sweep: {per} per stratum; examined {examined} of {} candidates; admitted per stratum {:?}", candidates.len(), admitted.iter().map(|(s, n)| (s.to_string(), *n)).collect::<Vec<_>>());
    eprintln!("corpus_diff sweep exclusions: {exclusions:?}");
    if cfg.search.is_some() {
        eprintln!("corpus_diff: VSV_ORACLE_CORPUS_SEARCH ran a seed search; no differential was judged");
        assert!(failures.is_empty(), "real corpus seed search failed:\n{}", failures.join("\n"));
        return;
    }
    if cfg.strict && admitted.values().sum::<usize>() == 0 {
        failures.push("strict run: the sweep admitted no shader".into());
    }
    for o in &outcomes {
        report(o);
        if let Verdict::Divergent { divergent, unstable, .. } = &o.verdict {
            if !divergent.is_empty() {
                failures.push(format!("{:016x} @{:#x} v{} seed {} diverges across RTX wave32, RADV wave64 and RADV wave32 in {} regions", o.hash, o.offset, o.variant, o.seed, divergent.len()));
            }
            if !unstable.is_empty() {
                failures.push(format!("{:016x} @{:#x} v{} seed {} is unstable across identical dispatches in {} exact regions", o.hash, o.offset, o.variant, o.seed, unstable.len()));
            }
        }
    }
    failures.extend(enforce_manifest(&manifest, &outcomes, &required));
    let sorted = |ids: &[RunId]| {
        let mut v = ids.to_vec();
        v.sort();
        v
    };
    let executed: BTreeSet<u64> = outcomes.iter().filter(|o| sorted(&o.complete) == sorted(&required)).map(|o| o.hash).collect();
    eprintln!("corpus_diff executed {} shaders ({} of {} manifest entries judged): {:x?}", executed.len(), outcomes.iter().filter(|o| !matches!(o.verdict, Verdict::Incomplete(_))).count(), manifest.len(), executed);
    assert!(failures.is_empty(), "real corpus differential failed:\n{}", failures.join("\n"));
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PlaytestLayout {
    pub direct: u32,
    pub max_tables: u32,
}

#[allow(dead_code)]
impl PlaytestLayout {
    pub const fn from_layout(layout: Layout) -> Self {
        Self { direct: layout.direct, max_tables: MAX_TABLES }
    }

    pub fn for_program(p: &NativeProgram) -> Self {
        let standard = |r: RootType| matches!(r, RootType::Table | RootType::Constants | RootType::Descriptor | RootType::ImmediateSampler);
        let direct = if p.layout.iter().all(|l| standard(l.root)) && p.resources().all(|u| standard(u.root)) { 0 } else { DIRECT_SLOTS };
        let mut tables = BTreeSet::new();
        for l in &p.layout {
            if l.root == RootType::Table {
                tables.insert(l.slot);
            }
        }
        for u in p.resources() {
            if u.root == RootType::Table {
                tables.insert(u.slot);
            }
        }
        Self { direct, max_tables: (tables.len() as u32).max(MAX_TABLES) }
    }

    pub const fn as_base_layout(self) -> Layout {
        Layout { direct: self.direct }
    }

    pub const fn title_null(self) -> u32 {
        1 + self.direct
    }

    pub const fn first_live(self) -> u32 {
        self.title_null() + 3
    }

    pub const fn heap_limit(self) -> u32 {
        self.first_live() + self.max_tables * TABLE_ENTRIES
    }

    pub const fn n_slots(self) -> usize {
        self.heap_limit() as usize + 1
    }

    pub const fn loop_slot(self) -> u32 {
        self.title_null() + 2
    }

    pub const fn heap(self) -> HeapLimits {
        HeapLimits { view: self.heap_limit(), title: self.title_null() }
    }

    pub fn direct_slots(self) -> std::ops::RangeInclusive<u32> {
        1..=self.direct
    }

    pub(crate) const fn live_slot(self, k: usize, e: u32) -> u32 {
        self.first_live() + k as u32 * TABLE_ENTRIES + e
    }

    pub(crate) fn slot_of_heap(self, n_tables: usize, h: u32) -> Option<u32> {
        let q = h / TABLE_ENTRIES;
        let k = (q.checked_sub(1)? / 2) as usize;
        (q % 2 == 1 && k < n_tables).then(|| self.live_slot(k, h % TABLE_ENTRIES))
    }

    pub(crate) fn heap_table(self, n_tables: usize) -> Vec<u32> {
        let mut words: Vec<u32> = (0..heap_entries(n_tables)).map(|h| self.slot_of_heap(n_tables, h).unwrap_or(self.title_null())).collect();
        words[0] = table_header(0);
        for k in 0..n_tables {
            words[table_base(k) as usize - 1] = table_header(TABLE_ENTRIES);
        }
        words
    }
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SamplerHeapMode {
    Unused,
    NonCompareOnly,
    CompareOnly,
    Mixed,
}

#[allow(dead_code)]
const DREF_IMAGE_OPS: [u16; 10] = [
    spv_op::IMAGE_SAMPLE_DREF_IMPLICIT_LOD,
    spv_op::IMAGE_SAMPLE_DREF_EXPLICIT_LOD,
    spv_op::IMAGE_SAMPLE_PROJ_DREF_IMPLICIT_LOD,
    spv_op::IMAGE_SAMPLE_PROJ_DREF_EXPLICIT_LOD,
    spv_op::IMAGE_DREF_GATHER,
    307,
    308,
    311,
    312,
    315,
];

#[allow(dead_code)]
const NON_DREF_SAMPLED_OPS: [u16; 11] = [
    spv_op::IMAGE_SAMPLE_IMPLICIT_LOD,
    spv_op::IMAGE_SAMPLE_EXPLICIT_LOD,
    spv_op::IMAGE_SAMPLE_PROJ_IMPLICIT_LOD,
    spv_op::IMAGE_SAMPLE_PROJ_EXPLICIT_LOD,
    spv_op::IMAGE_GATHER,
    spv_op::IMAGE_QUERY_LOD,
    305,
    306,
    309,
    310,
    314,
];

#[allow(dead_code)]
fn trace_sampler_heap_provenance(
    start: u32,
    defs: &BTreeMap<u32, (u16, &[u32])>,
    param_of: &BTreeMap<u32, (u32, usize)>,
    call_args: &BTreeMap<u32, Vec<&[u32]>>,
    var_bindings: &BTreeMap<u32, ((u32, u32), VarTy)>,
) -> bool {
    const OP_PTR_ACCESS_CHAIN: u16 = 67;
    let mut stack = vec![start];
    let mut visited = BTreeSet::new();
    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        match defs.get(&id).copied() {
            Some((spv_op::SAMPLED_IMAGE, [_, _, _img, samp])) => stack.push(*samp),
            Some((spv_op::LOAD, [_, _, ptr, ..])) => stack.push(*ptr),
            Some((spv_op::ACCESS_CHAIN | spv_op::IN_BOUNDS_ACCESS_CHAIN | OP_PTR_ACCESS_CHAIN, [_, _, base, ..])) => stack.push(*base),
            Some((spv_op::COPY_OBJECT, [_, _, src])) | Some((spv_op::GROUP_NON_UNIFORM_QUAD_BROADCAST, [_, _, _, src, _])) => stack.push(*src),
            Some((spv_op::SELECT, [_, _, _cond, a, b])) => {
                stack.push(*a);
                stack.push(*b);
            }
            Some((spv_op::PHI, args)) => {
                for k in (2..args.len()).step_by(2) {
                    stack.push(args[k]);
                }
            }
            Some((spv_op::FUNCTION_PARAMETER, _)) => {
                if let Some(&(func, pidx)) = param_of.get(&id)
                    && let Some(calls) = call_args.get(&func)
                {
                    for args in calls {
                        if let Some(&arg) = args.get(pidx) {
                            stack.push(arg);
                        }
                    }
                }
            }
            Some((spv_op::VARIABLE, _)) => {
                if matches!(var_bindings.get(&id), Some(&((0, BIND_SAMPLER_HEAP), _))) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

#[allow(dead_code)]
pub fn sampler_heap_mode(words: &[u32]) -> Result<SamplerHeapMode, String> {
    const OP_PTR_ACCESS_CHAIN: u16 = 67;
    if words.len() < 5 {
        return Err("truncated SPIR-V header".into());
    }
    let var_bindings = reflect_vars(words);
    if !var_bindings.values().any(|&((s, b), _)| s == 0 && b == BIND_SAMPLER_HEAP) {
        return Ok(SamplerHeapMode::Unused);
    }
    let mut defs: BTreeMap<u32, (u16, &[u32])> = BTreeMap::new();
    let mut param_of: BTreeMap<u32, (u32, usize)> = BTreeMap::new();
    let mut call_args: BTreeMap<u32, Vec<&[u32]>> = BTreeMap::new();
    let mut dref_sis = Vec::new();
    let mut non_dref_sis = Vec::new();
    let mut cur_func: Option<u32> = None;
    let mut param_idx = 0usize;
    let mut at = 5;
    while let Some(&w) = words.get(at) {
        let len = (w >> 16) as usize;
        if len == 0 || at + len > words.len() {
            return Err("malformed SPIR-V while inspecting sampler heap".into());
        }
        let opc = (w & 0xffff) as u16;
        let args = &words[at + 1..at + len];
        match opc {
            spv_op::FUNCTION if args.len() >= 2 => {
                cur_func = Some(args[1]);
                param_idx = 0;
            }
            spv_op::FUNCTION_END => cur_func = None,
            spv_op::FUNCTION_PARAMETER if args.len() >= 2 => {
                defs.insert(args[1], (opc, args));
                if let Some(f) = cur_func {
                    param_of.insert(args[1], (f, param_idx));
                    param_idx += 1;
                }
            }
            spv_op::FUNCTION_CALL if args.len() >= 3 => {
                call_args.entry(args[2]).or_default().push(&args[3..]);
            }
            spv_op::SAMPLED_IMAGE
            | spv_op::LOAD
            | spv_op::ACCESS_CHAIN
            | spv_op::IN_BOUNDS_ACCESS_CHAIN
            | OP_PTR_ACCESS_CHAIN
            | spv_op::COPY_OBJECT
            | spv_op::GROUP_NON_UNIFORM_QUAD_BROADCAST
            | spv_op::SELECT
            | spv_op::PHI
            | spv_op::VARIABLE
                if args.len() >= 2 =>
            {
                defs.insert(args[1], (opc, args));
            }
            _ => {}
        }
        if DREF_IMAGE_OPS.contains(&opc)
            && let Some(&si) = args.get(2)
        {
            dref_sis.push(si);
        } else if NON_DREF_SAMPLED_OPS.contains(&opc)
            && let Some(&si) = args.get(2)
        {
            non_dref_sis.push(si);
        }
        at += len;
    }
    let uses_dref = dref_sis.iter().any(|&si| trace_sampler_heap_provenance(si, &defs, &param_of, &call_args, &var_bindings));
    let uses_non_dref = non_dref_sis.iter().any(|&si| trace_sampler_heap_provenance(si, &defs, &param_of, &call_args, &var_bindings));
    Ok(match (uses_non_dref, uses_dref) {
        (true, true) => SamplerHeapMode::Mixed,
        (false, true) => SamplerHeapMode::CompareOnly,
        (true, false) => SamplerHeapMode::NonCompareOnly,
        (false, false) => SamplerHeapMode::NonCompareOnly,
    })
}

/// Rewrites Dref sampling operations that source their sampler from `(0, 4)` to use a dedicated compare-enabled sampler at `(set=1, binding=cmp_binding)`.
#[allow(dead_code)]
pub fn rewrite_mixed_dref_sampler_heap(words: &[u32], cmp_binding: u32) -> Result<Vec<u32>, String> {
    const OP_PTR_ACCESS_CHAIN: u16 = 67;
    const OP_ENTRY_POINT: u16 = 15;
    const OP_TYPE_SAMPLER: u16 = 26;
    const OP_TYPE_POINTER: u16 = 32;
    const STORAGE_UNIFORM_CONSTANT: u32 = 0;
    const DECO_BINDING: u32 = 33;
    const DECO_DESCRIPTOR_SET: u32 = 34;
    if words.len() < 5 {
        return Err("truncated SPIR-V header".into());
    }
    let var_bindings = reflect_vars(words);
    let mut defs: BTreeMap<u32, (u16, &[u32])> = BTreeMap::new();
    let mut param_of: BTreeMap<u32, (u32, usize)> = BTreeMap::new();
    let mut call_args: BTreeMap<u32, Vec<&[u32]>> = BTreeMap::new();
    let mut si_defs: BTreeMap<u32, (u32, u32, u32)> = BTreeMap::new();
    let mut dref_roots = Vec::new();
    let mut non_dref_roots = Vec::new();
    let mut type_sampler: Option<u32> = None;
    let mut ptr_type_sampler: Option<u32> = None;
    let mut cur_func: Option<u32> = None;
    let mut param_idx = 0usize;
    let mut at = 5;
    while let Some(&w) = words.get(at) {
        let len = (w >> 16) as usize;
        if len == 0 || at + len > words.len() {
            return Err("malformed SPIR-V while rewriting mixed Dref sampler heap".into());
        }
        let opc = (w & 0xffff) as u16;
        let args = &words[at + 1..at + len];
        match opc {
            OP_TYPE_SAMPLER if !args.is_empty() => {
                type_sampler = Some(args[0]);
            }
            OP_TYPE_POINTER if args.len() >= 3 && args[1] == STORAGE_UNIFORM_CONSTANT && Some(args[2]) == type_sampler => {
                ptr_type_sampler = Some(args[0]);
            }
            spv_op::FUNCTION if args.len() >= 2 => {
                cur_func = Some(args[1]);
                param_idx = 0;
            }
            spv_op::FUNCTION_END => cur_func = None,
            spv_op::FUNCTION_PARAMETER if args.len() >= 2 => {
                defs.insert(args[1], (opc, args));
                if let Some(f) = cur_func {
                    param_of.insert(args[1], (f, param_idx));
                    param_idx += 1;
                }
            }
            spv_op::FUNCTION_CALL if args.len() >= 3 => {
                call_args.entry(args[2]).or_default().push(&args[3..]);
            }
            spv_op::SAMPLED_IMAGE if args.len() >= 4 => {
                defs.insert(args[1], (opc, args));
                si_defs.insert(args[1], (args[0], args[2], args[3]));
            }
            spv_op::LOAD
            | spv_op::ACCESS_CHAIN
            | spv_op::IN_BOUNDS_ACCESS_CHAIN
            | OP_PTR_ACCESS_CHAIN
            | spv_op::COPY_OBJECT
            | spv_op::GROUP_NON_UNIFORM_QUAD_BROADCAST
            | spv_op::SELECT
            | spv_op::PHI
            | spv_op::VARIABLE
                if args.len() >= 2 =>
            {
                defs.insert(args[1], (opc, args));
            }
            _ => {}
        }
        if DREF_IMAGE_OPS.contains(&opc)
            && let Some(&si) = args.get(2)
        {
            dref_roots.push(si);
        } else if NON_DREF_SAMPLED_OPS.contains(&opc)
            && let Some(&si) = args.get(2)
        {
            non_dref_roots.push(si);
        }
        at += len;
    }
    let Some(ts) = type_sampler else {
        return Err("mixed Dref rewrite: module has no OpTypeSampler".into());
    };
    let collect_sis = |roots: &[u32]| -> BTreeSet<u32> {
        let mut sis = BTreeSet::new();
        let mut stack: Vec<u32> = roots.to_vec();
        let mut visited = BTreeSet::new();
        while let Some(id) = stack.pop() {
            if !visited.insert(id) {
                continue;
            }
            if si_defs.contains_key(&id) {
                sis.insert(id);
                continue;
            }
            match defs.get(&id).copied() {
                Some((spv_op::COPY_OBJECT, [_, _, src])) | Some((spv_op::GROUP_NON_UNIFORM_QUAD_BROADCAST, [_, _, _, src, _])) => stack.push(*src),
                Some((spv_op::SELECT, [_, _, _cond, a, b])) => {
                    stack.push(*a);
                    stack.push(*b);
                }
                Some((spv_op::PHI, args)) => {
                    for k in (2..args.len()).step_by(2) {
                        stack.push(args[k]);
                    }
                }
                Some((spv_op::FUNCTION_PARAMETER, _)) => {
                    if let Some(&(func, pidx)) = param_of.get(&id)
                        && let Some(calls) = call_args.get(&func)
                    {
                        for args in calls {
                            if let Some(&arg) = args.get(pidx) {
                                stack.push(arg);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        sis
    };
    let dref_sis = collect_sis(&dref_roots);
    let non_dref_sis = collect_sis(&non_dref_roots);
    let heap_si = |id: &u32| si_defs.get(id).is_some_and(|&(_, _, samp)| trace_sampler_heap_provenance(samp, &defs, &param_of, &call_args, &var_bindings));
    let rewrite_in_place: BTreeSet<u32> = dref_sis.difference(&non_dref_sis).copied().filter(heap_si).collect();
    let shared_dref_sis: BTreeSet<u32> = dref_sis.intersection(&non_dref_sis).copied().filter(heap_si).collect();
    if rewrite_in_place.is_empty() && shared_dref_sis.is_empty() {
        return Ok(words.to_vec());
    }

    let mut next_id = words[3].max(1);
    let mut alloc_id = || {
        let id = next_id;
        next_id += 1;
        id
    };
    let need_ptr_ty = ptr_type_sampler.is_none();
    let ptr_ts = ptr_type_sampler.unwrap_or_else(&mut alloc_id);
    let cmp_var = alloc_id();

    let mut out = Vec::with_capacity(words.len() + 64);
    out.extend_from_slice(&words[..5]);
    let mut decos_emitted = false;
    let mut globals_emitted = false;
    let mut at = 5;
    while let Some(&w) = words.get(at) {
        let len = (w >> 16) as usize;
        if len == 0 || at + len > words.len() {
            return Err("malformed SPIR-V during rewrite emission".into());
        }
        let opc = (w & 0xffff) as u16;
        let inst = &words[at..at + len];
        let is_type_or_global_or_fn = matches!(opc, 19..=59 | 4472 | 5341);
        if !decos_emitted && is_type_or_global_or_fn {
            out.extend_from_slice(&[(4 << 16) | OP_DECORATE, cmp_var, DECO_DESCRIPTOR_SET, 1]);
            out.extend_from_slice(&[(4 << 16) | OP_DECORATE, cmp_var, DECO_BINDING, cmp_binding]);
            decos_emitted = true;
        }
        if !globals_emitted && opc == spv_op::FUNCTION {
            if need_ptr_ty {
                out.extend_from_slice(&[(4 << 16) | u32::from(OP_TYPE_POINTER), ptr_ts, STORAGE_UNIFORM_CONSTANT, ts]);
            }
            out.extend_from_slice(&[(4 << 16) | OP_VARIABLE, ptr_ts, cmp_var, STORAGE_UNIFORM_CONSTANT]);
            globals_emitted = true;
        }
        if opc == OP_ENTRY_POINT && words[1] >= 0x0001_0400 {
            let new_len = (len + 1) as u32;
            out.push((new_len << 16) | u32::from(OP_ENTRY_POINT));
            out.extend_from_slice(&inst[1..]);
            out.push(cmp_var);
        } else if opc == spv_op::SAMPLED_IMAGE && len >= 5 && rewrite_in_place.contains(&inst[2]) {
            let cmp_load = alloc_id();
            out.extend_from_slice(&[(4 << 16) | OP_LOAD, ts, cmp_load, cmp_var]);
            out.extend_from_slice(&[inst[0], inst[1], inst[2], inst[3], cmp_load]);
            if len > 5 {
                out.extend_from_slice(&inst[5..]);
            }
        } else if DREF_IMAGE_OPS.contains(&opc) && len >= 4 && shared_dref_sis.contains(&inst[3]) {
            let (si_ty, orig_img, _) = si_defs[&inst[3]];
            let cmp_load = alloc_id();
            let new_si = alloc_id();
            out.extend_from_slice(&[(4 << 16) | OP_LOAD, ts, cmp_load, cmp_var]);
            out.extend_from_slice(&[(5 << 16) | u32::from(spv_op::SAMPLED_IMAGE), si_ty, new_si, orig_img, cmp_load]);
            out.extend_from_slice(&inst[..3]);
            out.push(new_si);
            out.extend_from_slice(&inst[4..]);
        } else {
            out.extend_from_slice(inst);
        }
        at += len;
    }
    out[3] = next_id;
    Ok(out)
}

#[allow(dead_code)]
pub(crate) fn admit_playtest(s: &SpirvShader) -> Result<(), String> {
    if s.stage != HwStage::Cs {
        return Err(format!("stage {:?}", s.stage));
    }
    if s.workgroup_size.is_none() {
        return Err("no workgroup size".into());
    }
    if s.push_plan.is_some() && reflect_bindings(&s.spirv).contains_key(&(0, 5)) {
        return Err("ray structures: a fixture has none on records".into());
    }
    for u in &s.user_data {
        match u.root {
            RootType::Table
            | RootType::Constants
            | RootType::Descriptor
            | RootType::ImmediateSampler
            | RootType::ResourceHeap
            | RootType::SamplerHeap => {}
            RootType::Other(o)
                if o == USER_MEMORY_BASE
                    || o == USER_VIEW_ADDRESS
                    || o == USER_VIEW_ADDRESS + 1
                    || o == USER_VIEW_BIAS
                    || o == USER_GROUP_BASE
                    || (USER_RTAS_FIRST..=USER_RTAS_LAST).contains(&o)
                    || o == USER_QUAD_MASK => {}
            r => return Err(format!("user data {} from unsupported root {r:?}", u.index)),
        }
    }
    for &(set, binding) in reflect_bindings(&s.spirv).keys() {
        match (set, binding) {
            (0, 0..=6) => {}
            (1, _) => {}
            _ => return Err(format!("descriptor set {set} binding {binding}")),
        }
    }
    Ok(())
}

#[allow(dead_code)]
fn sampler_heap_palette(compare: bool) -> Vec<JobSampler> {
    let cmp = compare.then_some(vk::CompareOp::LESS_OR_EQUAL);
    let modes = [
        (vk::Filter::NEAREST, vk::SamplerMipmapMode::NEAREST, vk::SamplerAddressMode::CLAMP_TO_EDGE),
        (vk::Filter::LINEAR, vk::SamplerMipmapMode::LINEAR, vk::SamplerAddressMode::CLAMP_TO_EDGE),
        (vk::Filter::NEAREST, vk::SamplerMipmapMode::NEAREST, vk::SamplerAddressMode::REPEAT),
        (vk::Filter::LINEAR, vk::SamplerMipmapMode::LINEAR, vk::SamplerAddressMode::REPEAT),
        (vk::Filter::LINEAR, vk::SamplerMipmapMode::NEAREST, vk::SamplerAddressMode::MIRRORED_REPEAT),
        (vk::Filter::NEAREST, vk::SamplerMipmapMode::LINEAR, vk::SamplerAddressMode::CLAMP_TO_BORDER),
        (vk::Filter::LINEAR, vk::SamplerMipmapMode::LINEAR, vk::SamplerAddressMode::CLAMP_TO_BORDER),
        (vk::Filter::NEAREST, vk::SamplerMipmapMode::NEAREST, vk::SamplerAddressMode::MIRRORED_REPEAT),
    ];
    modes
        .into_iter()
        .map(|(f, mip, addr)| JobSampler {
            mag: f,
            min: f,
            mip,
            address: [addr; 3],
            compare: cmp,
            reduction: None,
            border: vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
            mip_lod_bias: 0.0,
            min_lod: 0.0,
            max_lod: 16.0,
            anisotropy: None,
        })
        .collect()
}

#[allow(dead_code)]
pub(crate) fn compare_sampler_default() -> JobSampler {
    JobSampler {
        mag: vk::Filter::LINEAR,
        min: vk::Filter::LINEAR,
        mip: vk::SamplerMipmapMode::NEAREST,
        address: [vk::SamplerAddressMode::CLAMP_TO_EDGE; 3],
        compare: Some(vk::CompareOp::LESS_OR_EQUAL),
        reduction: None,
        border: vk::BorderColor::FLOAT_OPAQUE_WHITE,
        mip_lod_bias: 0.0,
        min_lod: 0.0,
        max_lod: 16.0,
        anisotropy: None,
    }
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
struct MsImageEntry {
    format: vk::Format,
    extent: [u32; 2],
    layers: u32,
    samples: vk::SampleCountFlags,
    arrayed: bool,
    clear: [u32; 4],
}

#[allow(dead_code)]
pub(crate) struct PlaytestFixture {
    pub(crate) layout: PlaytestLayout,
    pub(crate) groups: [u32; 3],
    pub(crate) tables: Vec<u8>,
    pub(crate) regions: Vec<Region>,
    pub(crate) arena: Vec<u8>,
    pub(crate) root_descs: Vec<(RootBinding, Vec<u8>)>,
    pub(crate) faults: bool,
    pub(crate) set0: BTreeMap<u32, BTreeSet<VarTy>>,
    pub(crate) images: Vec<(JobImage, Option<usize>)>,
    pub(crate) set0_images: BTreeMap<u32, Vec<Option<usize>>>,
    set0_ms_images: Vec<Option<MsImageEntry>>,
    pub(crate) set0_texels: BTreeMap<u32, Vec<Option<vk::Format>>>,
    sampler_heap_palette: Option<(usize, usize)>,
    pub(crate) samplers: Vec<JobSampler>,
    pub(crate) constants: BTreeMap<(u8, u32), u32>,
    heap_image_dims: bool,
    buffer_slots: BTreeSet<u32>,
}

#[allow(dead_code)]
fn hw_type_of_image(im: &JobImage) -> u32 {
    match im.view_type {
        vk::ImageViewType::TYPE_1D => HeapImageDims::HW_TYPE_1D,
        vk::ImageViewType::TYPE_1D_ARRAY => HeapImageDims::HW_TYPE_1D_ARRAY,
        vk::ImageViewType::TYPE_2D => HeapImageDims::HW_TYPE_2D,
        vk::ImageViewType::TYPE_2D_ARRAY => HeapImageDims::HW_TYPE_2D_ARRAY,
        vk::ImageViewType::TYPE_3D => HeapImageDims::HW_TYPE_3D,
        vk::ImageViewType::CUBE | vk::ImageViewType::CUBE_ARRAY => HeapImageDims::HW_TYPE_CUBE,
        _ => HeapImageDims::HW_TYPE_2D,
    }
}

#[allow(dead_code)]
fn ms_clear_for(format: vk::Format, seed: u64, slot: u32) -> [u32; 4] {
    let salt = u64::from(slot);
    match format {
        vk::Format::D32_SFLOAT => {
            let d = 0.25 + ((word(seed ^ 0x51a7, salt) % 64) as f32) / 128.0;
            [d.to_bits(), 0, 0, 0]
        }
        vk::Format::R32G32B32A32_UINT | vk::Format::R32_UINT | vk::Format::R32G32B32A32_SINT | vk::Format::R32_SINT => {
            std::array::from_fn(|c| word(seed ^ 0x51a7, salt * 4 + c as u64) & 0xff)
        }
        _ => std::array::from_fn(|c| {
            let w = word(seed ^ 0x51a7, salt * 4 + c as u64);
            let f = FLOATS[w as usize % FLOATS.len()];
            f.to_bits()
        }),
    }
}

#[allow(dead_code, clippy::too_many_arguments)]
pub(crate) fn build_fixture_playtest(
    spec: &Spec,
    layout: PlaytestLayout,
    resources: &[UsedResource],
    views: &[FixtureShader<'_>],
    bound: &[FixtureShader<'_>],
    seed: u64,
    variant: usize,
    heap_image_dims: bool,
) -> Result<PlaytestFixture, String> {
    let shader_views: Vec<FixtureShader<'_>> = views.iter().chain(bound).copied().collect();
    let shaders_vec: Vec<&SpirvShader> = shader_views.iter().map(|fs| fs.shader()).collect();
    let shaders = &shaders_vec[..];
    let tables = table_slots(shaders);
    let layout = PlaytestLayout { direct: layout.direct, max_tables: layout.max_tables.max(tables.len() as u32) };
    let base_layout = layout.as_base_layout();
    let has_sampler_heap = shaders.iter().any(|s| reflect_bindings(&s.spirv).contains_key(&(0, BIND_SAMPLER_HEAP)));
    let samples = has_sampler_heap || shaders.iter().any(|s| !s.static_samplers.is_empty());

    let mut constants = BTreeMap::new();
    for s in shaders {
        for u in title_words(s).iter().filter(|u| u.root == RootType::Constants) {
            let given = spec.constants.iter().find(|c| c.0 == u.slot && c.1 == u.dword).map(|c| c.2[variant % c.2.len()]);
            constants.insert((u.slot, u.dword), given.unwrap_or_else(|| word(seed ^ 0xc0, u64::from(u.slot) << 16 | u64::from(u.dword)) % 16));
        }
    }

    let mut active_entries: Vec<BTreeSet<u32>> = (0..tables.len()).map(|_| (0..16).collect()).collect();
    let mut dynamic_tables: Vec<bool> = vec![false; tables.len()];
    let entry_dwords = ENTRY_BYTES / 4;
    for (k, &t) in tables.iter().enumerate() {
        for u in resources.iter().filter(|u| u.root == RootType::Table && u.slot == t) {
            let e = u.table_offset_dwords / entry_dwords;
            if e < TABLE_ENTRIES {
                active_entries[k].insert(e);
            }
        }
    }
    let patches = (spec.patches)();
    for p in &patches {
        if let Some(k) = tables.iter().position(|&t| t == p.table)
            && p.entry < TABLE_ENTRIES
        {
            active_entries[k].insert(p.entry);
        }
    }
    for &(t, e, _) in spec.records {
        if let Some(k) = tables.iter().position(|&slot| slot == t)
            && e < TABLE_ENTRIES
        {
            active_entries[k].insert(e);
        }
    }
    for tp in spec.texels {
        if let Some(k) = tables.iter().position(|&slot| slot == tp.table)
            && tp.entry < TABLE_ENTRIES
        {
            active_entries[k].insert(tp.entry);
        }
    }
    for &(t, e, _) in spec.policies {
        if let Some(k) = tables.iter().position(|&slot| slot == t)
            && e < TABLE_ENTRIES
        {
            active_entries[k].insert(e);
        }
    }
    for s in shaders {
        for u in &s.user_data {
            if let RootType::Other(kind) = u.root
                && (kind == USER_VIEW_ADDRESS || kind == USER_VIEW_ADDRESS + 1)
                && let Some(k) = tables.iter().position(|&slot| slot == u.slot)
            {
                let e = u.dword / entry_dwords;
                if e < TABLE_ENTRIES {
                    active_entries[k].insert(e);
                }
            }
        }
    }

    let mut set0 = BTreeMap::<u32, BTreeSet<VarTy>>::new();
    for fs in views {
        for ((set, binding), tys) in reflect_bindings(&fs.shader().spirv) {
            if set == 0 {
                set0.entry(binding).or_default().extend(tys);
            }
        }
    }
    for fs in bound {
        for ((set, binding), tys) in reflect_bindings(&fs.shader().spirv) {
            if set != 0 {
                continue;
            }
            match set0.get(&binding) {
                Some(_) if is_texel_binding(binding) || binding == BIND_SAMPLER_HEAP => {}
                Some(view) => {
                    if let Some(why) = view_conflict(view, &tys, binding == 0 && samples) {
                        return Err(format!("set-0 binding {binding}: {why}"));
                    }
                }
                None => {
                    set0.insert(binding, tys);
                }
            }
        }
    }

    let mut static_typed_img = BTreeMap::<(u32, u32), BTreeSet<ImageTy>>::new();
    let mut static_texel_slots = BTreeMap::<(u32, u32), BTreeSet<ImageTy>>::new();
    let mut dyn_texel_slots = BTreeMap::<(u32, u32), BTreeSet<ImageTy>>::new();
    let mut unindexed_texels = BTreeMap::<u32, BTreeSet<VarTy>>::new();
    let mut indexed_texel_bindings = BTreeSet::<u32>::new();
    let mut buffer_slots = BTreeSet::<u32>::new();
    let mut dynamic_buffer_access = false;

    for &fs in &shader_views {
        let s = fs.shader();
        let accesses = match fs {
            FixtureShader::V2(s, prov) => set0_accesses_from_provenance(prov, &tables, resources, &s.spirv, base_layout)?,
            FixtureShader::External(s) => {
                let push = |dword: u32| {
                    let index = dword.checked_sub((PC_USER_DATA / 4) as u32).filter(|&i| i < INLINE_USER_DATA);
                    match index.and_then(|i| s.user_data.iter().find(|u| u.index == i)) {
                        Some(u) if u.root == RootType::Table => tables.iter().position(|&t| t == u.slot).map_or(Sym::Invalid, Sym::table),
                        Some(u) if u.root == RootType::Constants => Sym::Const(ud_word(&tables, &constants, u.root, u.slot, u.dword)),
                        _ => Sym::Dynamic,
                    }
                };
                set0_accesses(&s.spirv, &push, base_layout)
            }
        };
        let mut seen_texel_bindings = BTreeSet::<u32>::new();
        for a in accesses {
            if a.binding == 2 {
                for arm in &a.arms {
                    match *arm {
                        Arm::Table { k, entry } if k < tables.len() && (0..i64::from(TABLE_ENTRIES)).contains(&entry) => {
                            active_entries[k].insert(entry as u32);
                            buffer_slots.insert(layout.live_slot(k, entry as u32));
                        }
                        Arm::TableDynamic(k) if k < tables.len() => {
                            dynamic_tables[k] = true;
                            dynamic_buffer_access = true;
                        }
                        Arm::Direct(c) if layout.direct > 0 && c >= 1 && c <= layout.direct => {
                            buffer_slots.insert(c);
                        }
                        _ => {
                            dynamic_buffer_access = true;
                        }
                    }
                }
                continue;
            }
            for arm in &a.arms {
                match *arm {
                    Arm::Table { k, entry } if k < tables.len() && (0..i64::from(TABLE_ENTRIES)).contains(&entry) => {
                        active_entries[k].insert(entry as u32);
                    }
                    Arm::TableDynamic(k) if k < tables.len() => {
                        dynamic_tables[k] = true;
                    }
                    _ => {}
                }
            }
            let VarTy::Image(t) = a.ty else {
                continue;
            };
            if is_texel_binding(a.binding) {
                seen_texel_bindings.insert(a.binding);
                indexed_texel_bindings.insert(a.binding);
                for arm in a.arms {
                    match arm {
                        Arm::Table { k, entry } if k < tables.len() && (0..i64::from(TABLE_ENTRIES)).contains(&entry) => {
                            static_texel_slots.entry((a.binding, layout.live_slot(k, entry as u32))).or_default().insert(t);
                        }
                        Arm::Direct(c) if layout.direct > 0 && c >= 1 && c < layout.first_live() => {
                            for slot in 1..=c.min(layout.direct) {
                                static_texel_slots.entry((a.binding, slot)).or_default().insert(t);
                            }
                        }
                        Arm::TableDynamic(k) if k < tables.len() => {
                            for e in 0..64 {
                                dyn_texel_slots.entry((a.binding, layout.live_slot(k, e))).or_default().insert(t);
                            }
                        }
                        _ => {}
                    }
                }
            } else if matches!(a.binding, 0 | 1) {
                for arm in a.arms {
                    match arm {
                        Arm::Table { k, entry } if k < tables.len() && (0..i64::from(TABLE_ENTRIES)).contains(&entry) => {
                            static_typed_img.entry((a.binding, layout.live_slot(k, entry as u32))).or_default().insert(t);
                        }
                        Arm::Direct(c) if layout.direct > 0 && c >= 1 && c <= layout.direct => {
                            static_typed_img.entry((a.binding, c)).or_default().insert(t);
                        }
                        _ => {}
                    }
                }
            }
        }
        for ((set, binding), tys) in reflect_bindings(&s.spirv) {
            if set == 0 && is_texel_binding(binding) && !seen_texel_bindings.contains(&binding) {
                unindexed_texels.entry(binding).or_default().extend(tys);
            }
        }
    }
    for (k, is_dyn) in dynamic_tables.iter().enumerate() {
        if *is_dyn {
            active_entries[k].extend(0..64);
        }
    }

    let mut regions = Vec::new();
    let mut at = 0usize;
    for (k, &t) in tables.iter().enumerate() {
        for &e in &active_entries[k] {
            let declared = declared_at(resources, t, e);
            let len = region_len(spec, declared.as_ref(), t, e);
            regions.push(Region { table: t, entry: e, slot: layout.live_slot(k, e), offset: at, len, declared });
            at += len;
        }
    }
    for slot in layout.direct_slots() {
        regions.push(Region { table: DIRECT_TABLE, entry: slot, slot, offset: at, len: RAW_REGION, declared: None });
        at += RAW_REGION;
    }
    if dynamic_buffer_access {
        for r in &regions {
            buffer_slots.insert(r.slot);
        }
    }

    let mut arena = fill(seed, 0, at.max(256));
    for patch in patches {
        if let Some(r) = regions.iter().find(|r| r.table == patch.table && r.entry == patch.entry) {
            if patch.at + 4 * patch.words.len() > r.len {
                return Err(format!("patch at table {} entry {} +{:#x} runs past its {}-byte region", patch.table, patch.entry, patch.at, r.len));
            }
            let dst = &mut arena[r.offset + patch.at..r.offset + patch.at + 4 * patch.words.len()];
            dst.copy_from_slice(&patch.words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>());
        }
    }

    let mut set0_texels = BTreeMap::new();
    for (&binding, tys) in set0.iter().filter(|&(&b, _)| is_texel_binding(b)) {
        let fallback = if !indexed_texel_bindings.contains(&binding) {
            texel_view(tys).map(|t| view_format(&t, false))
        } else {
            unindexed_texels.get(&binding).and_then(texel_view).map(|t| view_format(&t, false))
        };
        let mut per_slot = vec![None; layout.n_slots()];
        for r in &regions {
            let chosen = static_texel_slots
                .get(&(binding, r.slot))
                .and_then(|s| single_texel_format(s).ok())
                .or_else(|| dyn_texel_slots.get(&(binding, r.slot)).and_then(|s| single_texel_format(s).ok()))
                .or(fallback);
            per_slot[r.slot as usize] = chosen;
        }
        set0_texels.insert(binding, per_slot);
    }

    let mut images = Vec::new();
    let mut set0_images = BTreeMap::new();
    let mut set0_ms_images = vec![None; layout.n_slots()];
    let has_static_b1 = static_typed_img.keys().any(|&(b, _)| b == 1);
    for (&binding, tys) in set0.iter().filter(|(b, _)| matches!(b, 0 | 1)) {
        let single = match tys.iter().collect::<Vec<_>>()[..] {
            [VarTy::Image(t)] => Some(*t),
            _ => None,
        };
        let slot_ty = |slot: u32| -> Option<ImageTy> {
            single.or_else(|| match static_typed_img.get(&(binding, slot)).map(|t| t.iter().copied().collect::<Vec<_>>()).as_deref() {
                Some([t]) => Some(*t),
                _ => None,
            })
        };
        let mut per_slot = vec![None; layout.n_slots()];
        let mut shared = BTreeMap::<ImageTy, usize>::new();
        for r in &regions {
            let Some(t) = slot_ty(r.slot) else {
                continue;
            };
            if t.ms {
                if binding == 0 && t.dim == 1 {
                    let format = view_format(&t, false);
                    let layers = if t.arrayed { 2 } else { 1 };
                    let clear = ms_clear_for(format, seed, r.slot % 2);
                    set0_ms_images[r.slot as usize] = Some(MsImageEntry {
                        format,
                        extent: [16, 16],
                        layers,
                        samples: vk::SampleCountFlags::TYPE_4,
                        arrayed: t.arrayed,
                        clear,
                    });
                }
                continue;
            }
            if image_shape(&t).is_none() {
                continue;
            }
            if binding == 0 {
                if !shared.contains_key(&t) {
                    shared.insert(t, images.len());
                    for v in 0..2 {
                        if let Some(im) = job_image(&t, false, samples, seed, v) {
                            images.push((im, None));
                        }
                    }
                }
                if let Some(&base) = shared.get(&t) {
                    per_slot[r.slot as usize] = Some(base + r.slot as usize % 2);
                }
            } else if r.declared.is_some_and(|u| u.kind == ResourceType::Uav)
                || static_typed_img.contains_key(&(1, r.slot))
                || r.table == DIRECT_TABLE
                || (!has_static_b1 && r.entry < 16)
            {
                if let Some(im) = job_image(&t, true, false, seed, u64::from(r.slot)) {
                    per_slot[r.slot as usize] = Some(images.len());
                    images.push((im, Some(r.slot as usize)));
                }
            }
        }
        set0_images.insert(binding, per_slot);
    }

    for tp in spec.texels {
        if let Some(r) = regions.iter().find(|r| r.table == tp.table && r.entry == tp.entry)
            && let Some(at) = set0_images.get(&tp.binding).and_then(|v| v[r.slot as usize])
        {
            let mut im = images[at].0.clone();
            patch_texels(&mut im, tp.texel).map_err(|e| format!("table {} entry {}: {e}", tp.table, tp.entry))?;
            if tp.binding == 0 {
                set0_images.get_mut(&0).expect("binding 0")[r.slot as usize] = Some(images.len());
                images.push((im, None));
            } else {
                images[at].0 = im;
            }
        }
    }

    let mut root_descs: Vec<RootBinding> = shaders.iter().flat_map(|s| root_bindings(s, resources)).collect();
    root_descs.sort_unstable();
    root_descs.dedup();
    let root_descs = root_descs
        .into_iter()
        .enumerate()
        .map(|(i, b)| (b, fill(seed, (1 << 40) + ((i as u64) << 20), ROOT_DESC_BYTES)))
        .collect();

    let max_static = shaders.iter().map(|s| s.static_samplers.len()).max().unwrap_or(0);
    let longest = shaders.iter().find(|s| s.static_samplers.len() == max_static).map(|s| s.static_samplers.clone()).unwrap_or_default();
    let mut samplers: Vec<JobSampler> = longest.iter().map(sampler_of).collect();
    let max_set1_binding = shaders
        .iter()
        .flat_map(|s| reflect_bindings(&s.spirv).into_keys())
        .filter_map(|(set, b)| (set == 1).then_some(b as usize + 1))
        .max()
        .unwrap_or(0);
    while samplers.len() < max_set1_binding {
        samplers.push(compare_sampler_default());
    }

    let sampler_heap_palette = if set0.contains_key(&BIND_SAMPLER_HEAP) {
        let modes: Vec<SamplerHeapMode> = shaders.iter().filter_map(|s| sampler_heap_mode(&s.spirv).ok()).collect();
        let compare_only = modes.iter().any(|&m| m == SamplerHeapMode::CompareOnly) && !modes.iter().any(|&m| matches!(m, SamplerHeapMode::NonCompareOnly | SamplerHeapMode::Mixed));
        let start = samplers.len();
        let palette = sampler_heap_palette(compare_only);
        let len = palette.len();
        samplers.extend(palette);
        Some((start, len))
    } else {
        None
    };

    Ok(PlaytestFixture {
        layout,
        groups: spec.groups,
        tables,
        regions,
        arena,
        root_descs,
        faults: false,
        set0,
        images,
        set0_images,
        set0_ms_images,
        set0_texels,
        sampler_heap_palette,
        samplers,
        constants,
        heap_image_dims,
        buffer_slots,
    })
}

#[allow(dead_code)]
impl PlaytestFixture {
    pub(crate) fn ud_value(&self, root: RootType, slot: u8, dword: u32) -> u32 {
        match root {
            RootType::Table => self.tables.iter().position(|&t| t == slot).map_or(0, |k| table_base(k) * ENTRY_BYTES),
            RootType::Constants => self.constants.get(&(slot, dword)).copied().unwrap_or(0),
            RootType::Other(kind) if kind == USER_VIEW_ADDRESS || kind == USER_VIEW_ADDRESS + 1 => {
                let entry = dword / (ENTRY_BYTES / 4);
                let off = self
                    .regions
                    .iter()
                    .find(|r| r.table == slot && r.entry == entry)
                    .map_or_else(|| u64::from(slot) * 0x10_0000 + u64::from(dword) * 4, |r| r.offset as u64);
                let addr = 0x0000_1000_0000_0000u64 + off;
                if kind == USER_VIEW_ADDRESS { addr as u32 } else { (addr >> 32) as u32 }
            }
            RootType::Other(kind) if kind == USER_QUAD_MASK => 0xf,
            RootType::Other(_) | RootType::ResourceHeap | RootType::SamplerHeap | RootType::Descriptor | RootType::ImmediateSampler => 0,
        }
    }

    pub(crate) fn texel_format_at(&self, binding: u32, slot: u32) -> Option<vk::Format> {
        self.set0_texels.get(&binding).and_then(|v| v.get(slot as usize).copied().flatten())
    }

    pub(crate) fn resolve_policy(&self, policy: Policy, slot: u32) -> Policy {
        match policy {
            Policy::RadixRunsOf { binding, key_shift, count } => match self.texel_format_at(binding, slot) {
                Some(format) => Policy::RadixRuns { elem: JobImage::texel_bytes(format) as usize, key_shift, count },
                None => policy,
            },
            p => p,
        }
    }

    /// The job for a module of the lists; one on records is refused by the card unless its records lie at K 0.
    pub(crate) fn job<'a>(&self, s: &'a SpirvShader) -> CorpusJob<'a> {
        self.job_on(s, 0)
    }

    /// `k_high`: of the card whose module this is ([`super::gpu::GpuInfo::k_high`]).
    pub(crate) fn job_on<'a>(&self, s: &'a SpirvShader, k_high: u32) -> CorpusJob<'a> {
        let n_slots = self.layout.n_slots();
        let tables: Vec<u8> = self.layout.heap_table(self.tables.len()).iter().flat_map(|s| s.to_le_bytes()).collect();
        let mut shifts = vec![0u8; n_slots * 4];
        let mut strides = vec![0u8; n_slots * 4];
        for r in &self.regions {
            let stride = r.declared.map_or(4, |u| u.stride.max(1));
            strides[r.slot as usize * 4..r.slot as usize * 4 + 4].copy_from_slice(&stride.to_le_bytes());
            if self.heap_image_dims && !self.buffer_slots.contains(&r.slot) {
                let packed = self
                    .set0_images
                    .get(&0)
                    .and_then(|v| v[r.slot as usize])
                    .or_else(|| self.set0_images.get(&1).and_then(|v| v[r.slot as usize]))
                    .map(|idx| {
                        let im = &self.images[idx].0;
                        let depth = if im.view_type == vk::ImageViewType::TYPE_3D { im.extent[2] } else { im.layers };
                        HeapImageDims::pack_or_null(im.extent[0], im.extent[1], depth, im.mips, hw_type_of_image(im))
                    })
                    .or_else(|| {
                        self.set0_ms_images[r.slot as usize].map(|ms| {
                            let hw = if ms.arrayed { HeapImageDims::HW_TYPE_2D_MSAA_ARRAY } else { HeapImageDims::HW_TYPE_2D_MSAA };
                            HeapImageDims::pack_or_null(ms.extent[0], ms.extent[1], ms.layers, 1, hw)
                        })
                    });
                if let Some([w0, w1]) = packed {
                    shifts[r.slot as usize * 4..r.slot as usize * 4 + 4].copy_from_slice(&w0.to_le_bytes());
                    strides[r.slot as usize * 4..r.slot as usize * 4 + 4].copy_from_slice(&w1.to_le_bytes());
                }
            }
        }
        let ud_words = s.user_data.iter().map(|u| u.index + 1).max().unwrap_or(0) as usize;
        let mut user = vec![0u8; (ud_words * 4).max(16)];
        let mut push = [0u8; PUSH_BYTES as usize];
        for u in &s.user_data {
            let v = self.ud_value(u.root, u.slot, u.dword).to_le_bytes();
            user[u.index as usize * 4..u.index as usize * 4 + 4].copy_from_slice(&v);
            if u.index < INLINE_USER_DATA {
                let at = PC_USER_DATA + 4 * u.index as usize;
                push[at..at + 4].copy_from_slice(&v);
            }
        }
        let mut root_buf = vec![0u8; ROOT_OFF_DESCS as usize + 16 * s.root_bindings.len().max(1)];
        if self.set0.contains_key(&5) {
            for k in 0..4usize {
                let at = ROOT_OFF_RTAS_SLOTS as usize + 4 * k;
                root_buf[at..at + 4].copy_from_slice(&1u32.to_le_bytes());
            }
        }
        let rt_instances: Vec<u8> = [0u32, u32::MAX, u32::MAX, u32::MAX].iter().flat_map(|w| w.to_le_bytes()).collect();
        let rt_pool_words: [u32; 12] = [
            1,
            0,
            1,
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            4.0f32.to_bits(),
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            4.0f32.to_bits(),
            0.0f32.to_bits(),
        ];
        let rt_pool: Vec<u8> = rt_pool_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut buffers = vec![
            vec![0u8; 128],
            root_buf,
            self.arena.clone(),
            tables,
            shifts,
            strides,
            vec![0u8; SCRATCH],
            vec![0u8; SCRATCH],
            vec![0u8; SCRATCH],
            user,
            vec![0u8; LOOP_REPORT_BYTES],
            rt_instances,
            rt_pool,
        ];
        debug_assert_eq!(buffers.len(), B_ROOT_DESCS);
        buffers.extend(self.root_descs.iter().map(|(_, b)| b.clone()));
        let size = |i: usize, b: &[Vec<u8>]| Some(b[i].len() as u32);
        let mut ptrs = vec![
            JobPtr { buf: B_GLOBALS, at: 0, target: B_TABLES, offset: 0, size: size(B_TABLES, &buffers) },
            JobPtr { buf: B_GLOBALS, at: 16, target: B_SHIFTS, offset: 0, size: size(B_SHIFTS, &buffers) },
            JobPtr { buf: B_GLOBALS, at: 32, target: B_ZERO, offset: 0, size: size(B_ZERO, &buffers) },
            JobPtr { buf: B_GLOBALS, at: 48, target: B_STRIDES, offset: 0, size: size(B_STRIDES, &buffers) },
            JobPtr { buf: B_GLOBALS, at: GLOBAL_OFF_RT_COUNTS as usize, target: B_SINK, offset: 0, size: size(B_SINK, &buffers) },
            JobPtr { buf: B_GLOBALS, at: 80, target: if self.faults { B_FAULTS } else { B_ZERO }, offset: 0, size: size(B_FAULTS, &buffers) },
            JobPtr { buf: B_GLOBALS, at: GLOBAL_OFF_POOL as usize, target: B_RT_POOL, offset: 0, size: size(B_RT_POOL, &buffers) },
            JobPtr { buf: B_ROOT, at: ROOT_OFF_USER_DATA as usize, target: B_USER, offset: 0, size: size(B_USER, &buffers) },
        ];
        for k in 0..4usize {
            ptrs.push(JobPtr { buf: B_ROOT, at: ROOT_OFF_INSTANCES as usize + 16 * k, target: B_RT_INSTANCES, offset: 0, size: size(B_RT_INSTANCES, &buffers) });
        }
        for (i, b) in s.root_bindings.iter().enumerate() {
            let k = self.root_descs.iter().position(|(r, _)| r == b).expect("root binding");
            ptrs.push(JobPtr { buf: B_ROOT, at: ROOT_OFF_DESCS as usize + 16 * i, target: B_ROOT_DESCS + k, offset: 0, size: Some(ROOT_DESC_BYTES as u32) });
        }
        ptrs.push(JobPtr { buf: B_GLOBALS, at: 112, target: B_ZERO, offset: 0, size: None });
        ptrs.push(JobPtr { buf: B_GLOBALS, at: 120, target: B_SINK, offset: 0, size: None });
        let job = CorpusJob {
            spirv: s.spirv_bytes(),
            required_subgroup_size: s.required_subgroup_size,
            groups: self.groups,
            push,
            push_ptrs: vec![(PC_GLOBALS, B_GLOBALS, 0), (PC_ROOT, B_ROOT, 0)],
            buffers,
            ptrs,
            set0: self.set0_bindings(),
            images: self.images.iter().map(|(im, _)| im.clone()).collect(),
            samplers: self.samplers.clone(),
            records: None,
        };
        let Some(plan) = &s.push_plan else { return job };
        let bound = Bound {
            views: views_on_records(&self.regions),
            root_views: self.root_descs.iter().enumerate().map(|(i, (b, _))| (b.slot, (B_ROOT_DESCS + i, 0))).collect(),
            constant: &|slot, dword| self.constants.get(&(slot, dword)).copied(),
            quad_mask: None,
        };
        job.onto_records(Some(plan), None, k_high, self.layout.loop_slot(), &bound).unwrap_or_else(|e| panic!("a job on records: {e}"))
    }

    pub(crate) fn job_initial(&self) -> CorpusReadback {
        let mut buffers = vec![Vec::new(); B_ROOT_DESCS];
        buffers[B_ARENA] = self.arena.clone();
        buffers[B_FAULTS] = vec![0u8; SCRATCH];
        buffers.extend(self.root_descs.iter().map(|(_, b)| b.clone()));
        CorpusReadback { buffers, images: self.images.iter().map(|(im, s)| s.map(|_| im.texels.clone())).collect() }
    }

    pub(crate) fn set0_bindings(&self) -> Vec<Set0Binding> {
        let mut set0 = Vec::new();
        for &binding in self.set0.keys() {
            if binding == BIND_SAMPLER_HEAP {
                let slots = match self.sampler_heap_palette {
                    Some((start, len)) if len > 0 => (0..SAMPLER_HEAP_SLOTS).map(|i| Set0Desc::Sampler { sampler: start + (i % len) }).collect(),
                    _ => vec![Set0Desc::Null; SAMPLER_HEAP_SLOTS],
                };
                set0.push(Set0Binding { binding, ty: vk::DescriptorType::SAMPLER, slots });
                continue;
            }
            if binding == 5 {
                let mut slots = vec![Set0Desc::Accel; TLAS_SLOTS];
                slots[NULL_SLOT as usize] = Set0Desc::Null;
                set0.push(Set0Binding { binding, ty: vk::DescriptorType::ACCELERATION_STRUCTURE_KHR, slots });
                continue;
            }
            let ty = match binding {
                0 => vk::DescriptorType::SAMPLED_IMAGE,
                1 => vk::DescriptorType::STORAGE_IMAGE,
                2 => vk::DescriptorType::STORAGE_BUFFER,
                3 => vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
                _ => vk::DescriptorType::STORAGE_TEXEL_BUFFER,
            };
            let mut slots = vec![Set0Desc::Null; self.layout.n_slots()];
            for r in &self.regions {
                slots[r.slot as usize] = match binding {
                    0 => {
                        if let Some(image) = self.set0_images.get(&0).and_then(|v| v[r.slot as usize]) {
                            Set0Desc::Image { image }
                        } else if let Some(ms) = self.set0_ms_images[r.slot as usize] {
                            Set0Desc::MsImage {
                                format: ms.format,
                                extent: ms.extent,
                                layers: ms.layers,
                                samples: ms.samples,
                                arrayed: ms.arrayed,
                                clear: ms.clear,
                            }
                        } else {
                            Set0Desc::Null
                        }
                    }
                    1 => self.set0_images.get(&1).and_then(|v| v[r.slot as usize]).map_or(Set0Desc::Null, |image| Set0Desc::Image { image }),
                    2 => Set0Desc::Buffer { buf: B_ARENA, offset: r.offset as u64, range: r.len as u64 },
                    _ => self
                        .set0_texels
                        .get(&binding)
                        .and_then(|v| v[r.slot as usize])
                        .map_or(Set0Desc::Null, |format| Set0Desc::Texel { buf: B_ARENA, offset: r.offset as u64, range: r.len as u64, format }),
                };
            }
            if binding == 2 {
                slots[self.layout.loop_slot() as usize] = Set0Desc::Buffer { buf: B_LOOP_REPORT, offset: 0, range: LOOP_REPORT_BYTES as u64 };
            }
            debug_assert_eq!(slots[NULL_SLOT as usize], Set0Desc::Null);
            set0.push(Set0Binding { binding, ty, slots });
        }
        set0
    }

    pub(crate) fn out_regions(&self, spec: &Spec) -> Vec<OutRegion> {
        let mut out = Vec::new();
        for r in &self.regions {
            let policy = self.resolve_policy(spec.policies.iter().find(|p| p.0 == r.table && p.1 == r.entry).map_or(Policy::Exact, |p| p.2), r.slot);
            let what = r.declared.map_or_else(|| "undeclared".to_string(), |u| format!("{:?} reg {} stride {}", u.kind, u.lower_bound, u.stride));
            out.push(OutRegion { name: format!("table {} entry {} (slot {}, {what})", r.table, r.entry, r.slot), source: Source::Buffer(B_ARENA), offset: r.offset, len: r.len, policy, float: false });
        }
        if self.faults {
            out.push(OutRegion { name: "fault log".into(), source: Source::Buffer(B_FAULTS), offset: 0, len: SCRATCH, policy: Policy::Exact, float: false });
        }
        for (i, (b, bytes)) in self.root_descs.iter().enumerate() {
            if b.kind == RootDescKind::Uav {
                out.push(OutRegion { name: format!("root UAV u{}", b.slot), source: Source::Buffer(B_ROOT_DESCS + i), offset: 0, len: bytes.len(), policy: Policy::Exact, float: false });
            }
        }
        for (i, (im, slot)) in self.images.iter().enumerate() {
            if let Some(slot) = slot {
                let float = is_f32_format(im.format);
                out.push(OutRegion { name: format!("storage image slot {slot} {:?} {:?}", im.view_type, im.format), source: Source::Image(i), offset: 0, len: im.byte_len() as usize, policy: Policy::Exact, float });
            }
        }
        out
    }
}
