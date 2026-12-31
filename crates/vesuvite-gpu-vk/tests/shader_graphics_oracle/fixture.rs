use crate::corpus_diff::{
    Arm, FixtureShader, ImageTy, Layout, Numeric, Set0Access, Sym, VarTy, reflect_bindings,
    reflect_vars, set0_accesses, set0_accesses_from_provenance,
};
use crate::gpu::records_host::bound::{Bound, BoundView, Shows, root_bindings, title_words};
use crate::gpu::{CorpusJob, JobImage, JobPtr, JobSampler, PUSH_BYTES, Set0Binding, Set0Desc};
use crate::judge::ledger::{Admission, PrepError, SkipReason};
use crate::oracle::HeapLimits;
use ash::vk;
use vesuvite_shader::emit::{
    LOOP_REPORT_ENTRIES, StaticSampler, USER_GROUP_BASE, USER_MEMORY_BASE,
    USER_QUAD_MASK, USER_VIEW_ADDRESS, USER_VIEW_BIAS, sites::USER_RTAS,
};
use vesuvite_shader::emit_spirv::{
    BIND_TLAS, GLOBAL_OFF_POOL, GLOBAL_OFF_RT_COUNTS, HeapImageDims, INLINE_USER_DATA_GFX,
    PC_OFF_PS_ROOT_BDA, PC_OFF_PS_UD, PC_OFF_STAGE0_ROOT_BDA, PC_OFF_STAGE0_UD,
    ROOT_OFF_INSTANCES, ROOT_OFF_RTAS_SLOTS, RootBinding, RootDescKind, SpirvShader, types::op,
};
use vesuvite_shader::{
    HwStage, ResourceType, RootType, TABLE_HEADER_LEN_MASK, TABLE_HEADER_TAG, UsedResource,
};
use std::collections::{BTreeMap, BTreeSet};

const TABLE_ENTRIES: u32 = 2048;
const ENTRY_BYTES: u32 = 32;
const MAX_TABLES: u32 = 4;
pub const PLAYTEST_MAX_TABLES: u32 = 16;
const NULL_SLOT: u32 = 0;
const TITLE_NULL: u32 = 1;
pub const LOOP_SLOT: u32 = TITLE_NULL + 2;
const FIRST_LIVE: u32 = TITLE_NULL + 3;
const HEAP_LIMIT: u32 = FIRST_LIVE + MAX_TABLES * TABLE_ENTRIES;
pub const PLAYTEST_HEAP_LIMIT: u32 = FIRST_LIVE + PLAYTEST_MAX_TABLES * TABLE_ENTRIES;
const N_SLOTS: usize = HEAP_LIMIT as usize + 1;
pub const LOOP_REPORT_BYTES: usize = LOOP_REPORT_ENTRIES as usize * 16;
const TLAS_SLOTS: usize = 8;

/// The sampler heap (set-0 binding 4): its own array of `SAMPLER_HEAP_CLAMP + 1` samplers, every one backed (`sampler_palette`), which the translator's index clamp never leaves; no view slot is reachable through it, so table isolation does not apply.
const BIND_SAMPLER_HEAP: u32 = vesuvite_shader::emit_spirv::BIND_SAMPLER_HEAP;
pub const SAMPLER_HEAP_SLOTS: usize = vesuvite_shader::emit_spirv::SAMPLER_HEAP_CLAMP as usize + 1;
const REGION_ALIGN: usize = 256;
const SMALL_REGION: usize = 256;
const RAW_REGION: usize = 4096;
const MAX_REGION: usize = 64 << 10;
const DEFAULT_RECORDS: usize = 16;
const ROOT_DESC_BYTES: usize = 4096;
const SCRATCH: usize = 64 << 10;
const PC_GLOBALS: usize = 0;
const ROOT_OFF_USER_DATA: usize = 80;
const ROOT_OFF_DESCS: usize = 96;
const FLOATS: [f32; 16] = [
    0.0,
    1.0,
    -1.0,
    0.5,
    2.0,
    -0.25,
    3.0,
    0.125,
    16.0,
    -8.0,
    100.0,
    1024.0,
    0.000_976_562_5,
    -0.0,
    65504.0,
    0.75,
];

pub const HEAP: HeapLimits = HeapLimits {
    view: HEAP_LIMIT,
    title: TITLE_NULL,
};
pub const PLAYTEST_HEAP: HeapLimits = HeapLimits {
    view: PLAYTEST_HEAP_LIMIT,
    title: TITLE_NULL,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SamplerHeapMode {
    #[default]
    NonCompare,
    CompareOnly,
    SplitCompareAtSet3,
}
fn ud_offset(stage: HwStage) -> usize {
    (if stage == HwStage::Ps {
        PC_OFF_PS_UD
    } else {
        PC_OFF_STAGE0_UD
    }) as usize
}
// Each table is separated from the next by a full table of null entries.
fn table_base(k: usize) -> u32 {
    (2 * k as u32 + 1) * TABLE_ENTRIES
}

fn heap_entries(n: usize) -> u32 {
    table_base(n) + TABLE_ENTRIES
}

// Reserve slots 0 through 3 and the heap limit for non-live indices.
fn live_slot(k: usize, e: u32) -> u32 {
    FIRST_LIVE + k as u32 * TABLE_ENTRIES + e
}

fn is_live(slot: u32) -> bool {
    (FIRST_LIVE..HEAP_LIMIT).contains(&slot)
}

fn slot_of_heap(n_tables: usize, h: u32) -> Option<u32> {
    let q = h / TABLE_ENTRIES;
    let k = (q.checked_sub(1)? / 2) as usize;
    (q % 2 == 1 && k < n_tables).then(|| live_slot(k, h % TABLE_ENTRIES))
}

fn table_header(len: u32) -> u32 {
    TABLE_HEADER_TAG | (len & TABLE_HEADER_LEN_MASK)
}

// B_TABLES per the table ABI: word 0 heads the reserved empty table and word `table_base(k) - 1` heads table k.
fn heap_table(n_tables: usize) -> Vec<u32> {
    let mut words: Vec<u32> = (0..heap_entries(n_tables))
        .map(|h| slot_of_heap(n_tables, h).unwrap_or(TITLE_NULL))
        .collect();
    words[0] = table_header(0);
    for k in 0..n_tables {
        words[table_base(k) as usize - 1] = table_header(TABLE_ENTRIES);
    }
    words
}

fn resolve_heap(table: &[u32], h: u32) -> u32 {
    table.get(h as usize).copied().unwrap_or(NULL_SLOT)
}

fn word(seed: u64, i: u64) -> u32 {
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
    (0..n / 4)
        .flat_map(|i| word(seed, base + i as u64).to_le_bytes())
        .collect()
}

#[derive(Clone, Debug)]
struct Region {
    table: u8,
    entry: u32,
    slot: u32,
    offset: usize,
    len: usize,
    declared: Option<UsedResource>,
}

fn ud_word(
    tables: &[u8],
    constants: &BTreeMap<(u8, u32), u32>,
    root: RootType,
    slot: u8,
    dword: u32,
) -> u32 {
    match root {
        RootType::Table => {
            let k = tables.iter().position(|&t| t == slot).expect("table slot");
            table_base(k) * ENTRY_BYTES
        }
        RootType::Constants => constants.get(&(slot, dword)).copied().unwrap_or(0),
        _ => 0,
    }
}
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum IsolationEvidence {
    DynamicBinding { binding: u32, table: u8 },
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct IsolationReport {
    failures: Vec<String>,
    evidence: BTreeMap<IsolationEvidence, String>,
}

impl IsolationReport {
    fn into_result(self) -> Result<(), PrepError> {
        if !self.failures.is_empty() {
            return Err(PrepError::failed(self.failures.join("; ")));
        }
        if !self.evidence.is_empty() {
            let details: Vec<&str> = self.evidence.values().map(String::as_str).collect();
            return Err(PrepError::excluded(
                SkipReason::TableIsolationUnproven,
                details.join("; "),
            ));
        }
        Ok(())
    }
}

fn check_isolation_report(
    tables: &[u8],
    accesses: &[Set0Access],
) -> IsolationReport {
    let n = tables.len();
    let heap = heap_table(n);
    let mut rep = IsolationReport::default();
    for a in accesses.iter().filter(|a| a.binding != BIND_SAMPLER_HEAP) {
        let b = a.binding;
        for arm in &a.arms {
            match *arm {
                Arm::Table { k, entry } if !(0..i64::from(TABLE_ENTRIES)).contains(&entry) => {
                    rep.failures.push(format!(
                        "set-0 binding {b} reads table {} entry {entry}, outside its own {TABLE_ENTRIES}-entry table",
                        tables.get(k).copied().unwrap_or(u8::MAX)
                    ));
                }
                Arm::Table { k, .. } if k >= n => rep.failures.push("absent table".into()),
                Arm::Table { .. } => {}
                Arm::Direct(slot) if slot < FIRST_LIVE || slot == HEAP_LIMIT => {}
                Arm::Direct(slot) => {
                    rep.failures.push(format!("set-0 binding {b} invalid direct slot {slot}"));
                }
                Arm::TableDynamic(k) if k >= n => {
                    rep.failures.push(format!("set-0 binding {b} absent dynamic table {k}"));
                }
                Arm::TableDynamic(k) if n > 1 => {
                    let table = tables[k];
                    rep.evidence.insert(
                        IsolationEvidence::DynamicBinding { binding: b, table },
                        format!(
                            "set-0 binding {b} has a dynamic table index on table {table} with {n} tables bound; table isolation is unproven"
                        ),
                    );
                }
                Arm::TableDynamic(_) => {}
                Arm::Absolute(h) if is_live(resolve_heap(&heap, h)) => {
                    rep.failures.push(format!(
                        "set-0 binding {b} reads heap entry {h}, which no single bound table's base reaches"
                    ));
                }
                Arm::Absolute(_) => {}
                Arm::Ambiguous => {
                    rep.failures.push(format!(
                        "set-0 binding {b} reads the tables global at an offset not affine in exactly one bound table's base"
                    ));
                }
                Arm::UnknownDirect => {
                    rep.failures.push(format!(
                        "set-0 binding {b} has a direct set-0 index not proven below the first live slot {FIRST_LIVE}"
                    ));
                }
            }
        }
    }
    rep
}

/// Provenance of a module that picks buffers from table `slot` by a number nobody knows before it runs.
#[cfg(test)]
pub fn dynamic_table_pick(slot: u8) -> vesuvite_shader::VerifiedProvenance {
    use vesuvite_shader::v2::ir::{AccessRole, DescKind};
    vesuvite_shader::VerifiedProvenance {
        compiler_verified: true,
        accesses: Some(vec![vesuvite_shader::AccessProvenance {
            offset: 0,
            kind: DescKind::Buffer,
            role: AccessRole::Read,
            arms: vec![vesuvite_shader::ProvenanceArm::TableDynamic { slot }],
            bounds_verified: true,
            non_uniform: false,
            storage: false,
            texel: None,
            depth: false,
            title_limit: None,
        }]),
        loop_caps: Vec::new(),
        loop_cap_guards: Some(Vec::new()),
        has_loop_back_edges: false,
        has_loop_report: false,
    }
}

#[cfg(test)]
fn check_isolation(
    tables: &[u8],
    accesses: &[Set0Access],
) -> Result<(), PrepError> {
    check_isolation_report(tables, accesses).into_result()
}

/// Every declared table descriptor must start, end and stay within one entry of its own table.
fn check_declared(resources: &[UsedResource]) -> Result<(), String> {
    let entry_dwords = ENTRY_BYTES / 4;
    for u in resources.iter().filter(|u| u.root == RootType::Table) {
        let start = u.table_offset_dwords;
        let end = start
            .checked_add(u32::from(u.dwords.max(1)))
            .ok_or("a declared descriptor offset overflows")?;
        if end > TABLE_ENTRIES * entry_dwords {
            return Err(format!(
                "{:?} reg {} spans table {} dwords {start}..{end}, past the {TABLE_ENTRIES}-entry table",
                u.kind, u.lower_bound, u.slot
            ));
        }
        if start / entry_dwords != (end - 1) / entry_dwords {
            return Err(format!(
                "{:?} reg {} spans table {} dwords {start}..{end}, across an entry boundary",
                u.kind, u.lower_bound, u.slot
            ));
        }
    }
    Ok(())
}

pub struct Fixture {
    tables: Vec<u8>,
    regions: Vec<Region>,
    arena: Vec<u8>,
    root_descs: Vec<(RootBinding, Vec<u8>)>,
    faults: bool,
    faults_as_output: bool,
    playtest: bool,
    heap_limit: u32,
    seed: u64,
    sampler_heap_mode: SamplerHeapMode,
    set0: BTreeMap<u32, BTreeSet<VarTy>>,
    images: Vec<(JobImage, Option<usize>)>,
    set0_images: BTreeMap<u32, Vec<Option<usize>>>,
    set0_texels: BTreeMap<u32, Vec<Option<vk::Format>>>,
    samplers: Vec<(HwStage, Vec<JobSampler>)>,
    constants: BTreeMap<(u8, u32), u32>,
}

pub fn admit_playtest_stage(s: &SpirvShader) -> Result<(), String> {
    for u in &s.user_data {
        match u.root {
            RootType::Table
            | RootType::Constants
            | RootType::Descriptor
            | RootType::ImmediateSampler
            | RootType::ResourceHeap
            | RootType::SamplerHeap => {}
            RootType::Other(o)
                if o == USER_GROUP_BASE
                    || o == USER_QUAD_MASK
                    || o == USER_VIEW_BIAS
                    || o == USER_MEMORY_BASE
                    || o == USER_VIEW_ADDRESS
                    || o == USER_VIEW_ADDRESS + 1
                    || (USER_RTAS..=USER_RTAS + 3).contains(&o) => {}
            r => return Err(format!("user data {} from unsupported root {r:?}", u.index)),
        }
    }
    for (set, binding) in reflect_bindings(&s.spirv).keys() {
        match (set, binding) {
            (0, 0..=6) => {}
            (1, _) if s.stage != HwStage::Ps => {}
            (2, _) if s.stage == HwStage::Ps => {}
            (3, 0 | 1) => {}
            _ => return Err(format!("unexpected descriptor set {set} binding {binding}")),
        }
    }
    Ok(())
}

#[cfg(test)]
pub fn admit_paired(s: &SpirvShader) -> Result<(), PrepError> {
    admit_report(s, true).into_result()
}

/// Whether any depth-compare image instruction (`OpImage*Dref*`) actually sources its sampler from the sampler heap `(0, BIND_SAMPLER_HEAP)`.
pub fn compare_samples_use_sampler_heap(words: &[u32]) -> Result<bool, String> {
    const OP_PTR_ACCESS_CHAIN: u16 = 67;
    const DREF_OPS: [u16; 10] = [
        op::IMAGE_SAMPLE_DREF_IMPLICIT_LOD,
        op::IMAGE_SAMPLE_DREF_EXPLICIT_LOD,
        op::IMAGE_SAMPLE_PROJ_DREF_IMPLICIT_LOD,
        op::IMAGE_SAMPLE_PROJ_DREF_EXPLICIT_LOD,
        op::IMAGE_DREF_GATHER,
        307,
        308,
        311,
        312,
        315,
    ];
    if words.len() < 5 {
        return Err("truncated SPIR-V header while inspecting depth-compare samplers".into());
    }
    let var_bindings = reflect_vars(words);
    let mut defs: BTreeMap<u32, (u16, &[u32])> = BTreeMap::new();
    let mut param_of: BTreeMap<u32, (u32, usize)> = BTreeMap::new();
    let mut call_args: BTreeMap<u32, Vec<&[u32]>> = BTreeMap::new();
    let mut dref_sampled_images: Vec<u32> = Vec::new();
    let mut cur_func: Option<u32> = None;
    let mut param_idx = 0usize;
    let mut at = 5;
    while let Some(&w) = words.get(at) {
        let len = (w >> 16) as usize;
        if len == 0 || at + len > words.len() {
            return Err("malformed SPIR-V while inspecting depth-compare samplers".into());
        }
        let opc = (w & 0xffff) as u16;
        let args = &words[at + 1..at + len];
        match opc {
            op::FUNCTION if args.len() >= 2 => {
                cur_func = Some(args[1]);
                param_idx = 0;
            }
            op::FUNCTION_END => {
                cur_func = None;
            }
            op::FUNCTION_PARAMETER if args.len() >= 2 => {
                defs.insert(args[1], (opc, args));
                if let Some(f) = cur_func {
                    param_of.insert(args[1], (f, param_idx));
                    param_idx += 1;
                }
            }
            op::FUNCTION_CALL if args.len() >= 3 => {
                call_args.entry(args[2]).or_default().push(&args[3..]);
            }
            op::SAMPLED_IMAGE
            | op::LOAD
            | op::ACCESS_CHAIN
            | op::IN_BOUNDS_ACCESS_CHAIN
            | OP_PTR_ACCESS_CHAIN
            | op::COPY_OBJECT
            | op::GROUP_NON_UNIFORM_QUAD_BROADCAST
            | op::SELECT
            | op::PHI
            | op::VARIABLE
                if args.len() >= 2 =>
            {
                defs.insert(args[1], (opc, args));
            }
            _ => {}
        }
        if DREF_OPS.contains(&opc) {
            let Some(&si) = args.get(2) else {
                return Err("malformed depth-compare instruction missing sampled image".into());
            };
            dref_sampled_images.push(si);
        }
        at += len;
    }
    for si in dref_sampled_images {
        let mut stack = vec![si];
        let mut visited = BTreeSet::new();
        while let Some(id) = stack.pop() {
            if !visited.insert(id) {
                continue;
            }
            match defs.get(&id).copied() {
                Some((op::SAMPLED_IMAGE, [_, _, _img, samp])) => stack.push(*samp),
                Some((op::LOAD, [_, _, ptr, ..])) => stack.push(*ptr),
                Some((
                    op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN | OP_PTR_ACCESS_CHAIN,
                    [_, _, base, ..],
                )) => stack.push(*base),
                Some((op::COPY_OBJECT, [_, _, src]))
                | Some((op::GROUP_NON_UNIFORM_QUAD_BROADCAST, [_, _, _, src, _])) => stack.push(*src),
                Some((op::SELECT, [_, _, _cond, a, b])) => {
                    stack.push(*a);
                    stack.push(*b);
                }
                Some((op::PHI, args)) => {
                    for k in (2..args.len()).step_by(2) {
                        stack.push(args[k]);
                    }
                }
                Some((op::FUNCTION_PARAMETER, _)) => {
                    let Some(&(func, pidx)) = param_of.get(&id) else {
                        return Err(format!("unresolved depth-compare sampler parameter %{id}"));
                    };
                    let Some(calls) = call_args.get(&func) else {
                        return Err(format!(
                            "depth-compare sampler parameter %{id} in uncalled function %{func}"
                        ));
                    };
                    for args in calls {
                        let Some(&arg) = args.get(pidx) else {
                            return Err(format!(
                                "depth-compare call to %{func} missing arg {pidx}"
                            ));
                        };
                        stack.push(arg);
                    }
                }
                Some((op::VARIABLE, _)) => match var_bindings.get(&id) {
                    Some(&((0, BIND_SAMPLER_HEAP), _)) => return Ok(true),
                    Some(_) => {}
                    None => {
                        return Err(format!(
                            "depth-compare sampler variable %{id} lacks descriptor binding"
                        ));
                    }
                },
                _ => {
                    return Err(format!(
                        "unresolved depth-compare sampler provenance at %{id}"
                    ));
                }
            }
        }
    }
    Ok(false)
}

#[cfg(test)]
pub fn admit(s: &SpirvShader) -> Result<(), PrepError> {
    admit_report(s, false).into_result()
}

pub fn admit_report(s: &SpirvShader, sampler_heap: bool) -> Admission {
    let mut adm = Admission::default();
    for u in &s.user_data {
        match u.root {
            RootType::Table | RootType::Constants => {}
            RootType::Other(o) if o == USER_GROUP_BASE => {}
            RootType::Other(o) if o == USER_VIEW_ADDRESS || o == USER_VIEW_ADDRESS + 1 => {
                if u.dword >= TABLE_ENTRIES * (ENTRY_BYTES / 4)
                    || u.dword % (ENTRY_BYTES / 4) != 0
                    || !s
                        .user_data
                        .iter()
                        .any(|t| t.root == RootType::Table && t.slot == u.slot)
                {
                    adm.fail(format!("invalid view address slot {} dword {}", u.slot, u.dword));
                }
            }
            r => adm.fail(format!("user data {} from root {r:?}", u.index)),
        }
    }
    for (set, binding) in reflect_bindings(&s.spirv).keys() {
        match (set, binding) {
            (0, 5) if s.push_plan.is_some() => adm.exclude(SkipReason::RayTracingStructures, "ray structures: a fixture has none on records"),
            (0, 0..=3 | 6) => {}
            (0, 4) if !sampler_heap => {
                adm.exclude(
                    SkipReason::NonStaticSampler,
                    "descriptor set 0 binding 4 (sampler heap in single-stage sweep)",
                );
            }
            (0, 4) => match compare_samples_use_sampler_heap(&s.spirv) {
                Ok(true) => adm.exclude(
                    SkipReason::DepthCompareSamplerHeap,
                    "depth-compare sampling with a sampler-heap sampler, which the non-comparing palette cannot back",
                ),
                Ok(false) => {}
                Err(e) => adm.fail(e),
            },
            (1, _) if s.stage != HwStage::Ps => {}
            (2, _) if s.stage == HwStage::Ps => {}
            _ => adm.fail(format!("descriptor set {set} binding {binding}")),
        }
    }
    adm
}

fn table_slots(shaders: &[&SpirvShader]) -> Vec<u8> {
    let mut t: Vec<u8> = shaders
        .iter()
        .flat_map(|s| title_words(s).into_owned())
        .filter(|u| u.root == RootType::Table)
        .map(|u| u.slot)
        .collect();
    t.sort_unstable();
    t.dedup();
    t
}

fn view_format(t: &ImageTy, sampled_with_filter: bool) -> vk::Format {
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

fn job_image(t: &ImageTy, storage: bool, filtered: bool, seed: u64, salt: u64) -> Option<JobImage> {
    let (view_type, extent, layers, mips) = image_shape(t)?;
    let format = view_format(t, filtered);
    let constant = filtered && t.numeric == Numeric::Float;
    let mut im = JobImage {
        view_type,
        format,
        extent,
        layers,
        mips,
        storage,
        texels: Vec::new(),
    };
    let texel = JobImage::texel_bytes(format) as usize;
    let len = im.byte_len() as usize;
    let lane = |i: u64| -> [u8; 4] {
        let w = word(
            seed ^ 0x1a6e,
            if constant {
                salt
            } else {
                salt.wrapping_mul(1 << 32) + i
            },
        );
        let f = if w < 256 {
            w as f32 / 16.0
        } else {
            f32::from_bits(w)
        };
        match format {
            vk::Format::R16G16B16A16_SFLOAT => {
                let h = f16_bits(f);
                [h as u8, (h >> 8) as u8, 0, 0]
            }
            vk::Format::R32G32B32A32_UINT
            | vk::Format::R32G32B32A32_SINT
            | vk::Format::R32_UINT
            | vk::Format::R32_SINT => (w & 0xff).to_le_bytes(),
            vk::Format::D32_SFLOAT => (f.abs().min(1.0)).to_le_bytes(),
            _ => f.to_le_bytes(),
        }
    };
    let comp = if format == vk::Format::R16G16B16A16_SFLOAT {
        2
    } else {
        4
    };
    im.texels = (0..len / comp)
        .flat_map(|i| lane(i as u64)[..comp].to_vec())
        .collect();
    debug_assert_eq!(im.texels.len() % texel, 0);
    Some(im)
}

fn f16_bits(f: f32) -> u16 {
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
    let lin = |b: u32| {
        if b != 0 {
            vk::Filter::LINEAR
        } else {
            vk::Filter::NEAREST
        }
    };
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
    let compare = ((s.filter >> 7) & 3 == 1)
        .then(|| vk::CompareOp::from_raw(s.comparison.saturating_sub(1) as i32));
    let aniso = s.filter & 0x40 != 0;
    JobSampler {
        mag: if aniso {
            vk::Filter::LINEAR
        } else {
            lin(s.filter >> 2 & 1)
        },
        min: if aniso {
            vk::Filter::LINEAR
        } else {
            lin(s.filter >> 4 & 1)
        },
        mip: if aniso || s.filter & 1 != 0 {
            vk::SamplerMipmapMode::LINEAR
        } else {
            vk::SamplerMipmapMode::NEAREST
        },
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
    resources.iter().copied().find(|u| {
        u.root == RootType::Table
            && u.slot == table
            && u.table_offset_dwords / (ENTRY_BYTES / 4) == entry
    })
}

fn region_len(d: Option<&UsedResource>) -> usize {
    let n = match d {
        None => SMALL_REGION,
        Some(u) if u.kind == ResourceType::Cbv => RAW_REGION,
        Some(u) if u.stride > 4 => {
            (u.stride as usize * DEFAULT_RECORDS).clamp(SMALL_REGION, MAX_REGION)
        }
        Some(_) => RAW_REGION,
    };
    n.next_multiple_of(REGION_ALIGN)
}

#[allow(dead_code)]
pub fn build_fixture(
    resources: &[UsedResource],
    stages: &[(&SpirvShader, &SpirvShader)],
    seed: u64,
) -> Result<Fixture, PrepError> {
    let ext: Vec<(FixtureShader<'_>, FixtureShader<'_>)> = stages
        .iter()
        .map(|&(w32, w64)| (FixtureShader::External(w32), FixtureShader::External(w64)))
        .collect();
    build_fixture_with_provenance(resources, &ext, seed)
}

pub fn build_fixture_with_provenance(
    resources: &[UsedResource],
    stages: &[(FixtureShader<'_>, FixtureShader<'_>)],
    seed: u64,
) -> Result<Fixture, PrepError> {
    let shaders: Vec<&SpirvShader> = stages
        .iter()
        .flat_map(|&(w32, w64)| [w32.shader(), w64.shader()])
        .collect();
    let tables = table_slots(&shaders);
    let mut admission = Admission::default();
    if tables.len() > MAX_TABLES as usize {
        admission.fail(format!(
            "{} descriptor tables (the harness heap holds {MAX_TABLES})",
            tables.len()
        ));
    }
    if let Err(err) = check_declared(resources) {
        admission.fail(err);
    }

    let mut set0 = BTreeMap::<u32, BTreeSet<VarTy>>::new();
    for s in &shaders {
        for ((set, binding), tys) in reflect_bindings(&s.spirv) {
            if set == 0 {
                set0.entry(binding).or_default().extend(tys);
            }
        }
    }
    let mut constants = BTreeMap::new();
    for s in &shaders {
        for u in title_words(s).iter().filter(|u| u.root == RootType::Constants) {
            constants.insert(
                (u.slot, u.dword),
                word(seed ^ 0xc0, u64::from(u.slot) << 16 | u64::from(u.dword)) % 16,
            );
        }
    }
    let mut typed = BTreeMap::<(u32, u32), BTreeSet<ImageTy>>::new();
    let mut samplers = Vec::new();
    for &(w32_fs, w64_fs) in stages {
        let (w32, w64) = (w32_fs.shader(), w64_fs.shader());
        if w32.stage != w64.stage {
            admission.fail(format!(
                "wave stage mismatch: wave32={:?} wave64={:?}",
                w32.stage, w64.stage
            ));
        }
        let stage = w32.stage;
        let eval_wave = |fs: FixtureShader<'_>| {
            let s = fs.shader();
            let accesses = match fs {
                FixtureShader::V2(s, prov) => {
                    match set0_accesses_from_provenance(
                        prov,
                        &tables,
                        resources,
                        &s.spirv,
                        Layout::TABLES,
                    ) {
                        Ok(a) => a,
                        Err(e) => {
                            return (
                                Vec::new(),
                                IsolationReport {
                                    failures: vec![e],
                                    evidence: BTreeMap::new(),
                                },
                            );
                        }
                    }
                }
                FixtureShader::External(s) => {
                    let push = |dword: u32| {
                        let index = dword
                            .checked_sub((ud_offset(s.stage) / 4) as u32)
                            .filter(|&i| i < INLINE_USER_DATA_GFX);
                        match index.and_then(|i| s.user_data.iter().find(|u| u.index == i)) {
                            Some(u) if u.root == RootType::Table => tables
                                .iter()
                                .position(|&t| t == u.slot)
                                .map_or(Sym::Invalid, |k| Sym::Table {
                                    k,
                                    base: i64::from(table_base(k)),
                                    scale: i64::from(ENTRY_BYTES),
                                    off: Some(0),
                                }),
                            Some(u) if u.root == RootType::Constants => {
                                Sym::Const(ud_word(&tables, &constants, u.root, u.slot, u.dword))
                            }
                            _ => Sym::Dynamic,
                        }
                    };
                    set0_accesses(&s.spirv, &push, Layout::TABLES)
                }
            };
            let rep = check_isolation_report(&tables, &accesses);
            (accesses, rep)
        };
        let (acc32, rep32) = eval_wave(w32_fs);
        let (acc64, rep64) = eval_wave(w64_fs);
        if !rep32.failures.is_empty() || !rep64.failures.is_empty() {
            for f in rep32.failures {
                admission.fail(format!("{stage:?} wave32: {f}"));
            }
            for f in rep64.failures {
                admission.fail(format!("{stage:?} wave64: {f}"));
            }
        } else {
            let ev32: Vec<&IsolationEvidence> = rep32.evidence.keys().collect();
            let ev64: Vec<&IsolationEvidence> = rep64.evidence.keys().collect();
            if ev32 != ev64 {
                admission.fail(format!(
                    "{stage:?} asymmetric wave fixture exclusion: wave32={ev32:?} vs wave64={ev64:?}"
                ));
            } else if !rep32.evidence.is_empty() {
                for detail in rep32.evidence.values() {
                    admission.exclude(
                        SkipReason::TableIsolationUnproven,
                        format!("{stage:?}: {detail}"),
                    );
                }
            }
        }
        for accesses in [acc32, acc64] {
            for a in accesses {
                let VarTy::Image(t) = a.ty else {
                    continue;
                };
                for arm in a.arms {
                    if let Arm::Table { k, entry } = arm
                        && k < tables.len()
                        && (0..i64::from(TABLE_ENTRIES)).contains(&entry)
                    {
                        typed
                            .entry((a.binding, live_slot(k, entry as u32)))
                            .or_default()
                            .insert(t);
                    }
                }
            }
        }
        if !samplers.iter().any(|(st, _)| *st == stage) {
            let same: Vec<&&SpirvShader> = shaders.iter().filter(|s| s.stage == stage).collect();
            let longest = same
                .iter()
                .max_by_key(|s| s.static_samplers.len())
                .map(|s| s.static_samplers.clone())
                .unwrap_or_default();
            if same
                .iter()
                .any(|s| s.static_samplers[..] != longest[..s.static_samplers.len()])
            {
                admission.fail(format!(
                    "the wave32 and wave64 {stage:?} modules disagree on static samplers"
                ));
            } else {
                samplers.push((stage, longest.iter().map(sampler_of).collect()));
            }
        }
    }
    admission.into_result()?;

    let mut regions = Vec::new();
    let mut at = 0;
    for (k, &t) in tables.iter().enumerate() {
        for e in 0..TABLE_ENTRIES {
            let declared = declared_at(resources, t, e);
            let len = region_len(declared.as_ref());
            regions.push(Region {
                table: t,
                entry: e,
                slot: live_slot(k, e),
                offset: at,
                len,
                declared,
            });
            at += len;
        }
    }
    let arena = fill(seed, 0, at);
    let samples = shaders.iter().any(|s| !s.static_samplers.is_empty());
    let mut images = Vec::new();
    let mut set0_images = BTreeMap::new();
    for (&binding, tys) in set0.iter().filter(|(b, _)| matches!(b, 0 | 1)) {
        let single = match tys.iter().collect::<Vec<_>>()[..] {
            [VarTy::Image(t)] => Some(*t),
            _ => None,
        };
        let slot_ty = |slot: u32| {
            single
                .or_else(|| {
                    match typed
                        .get(&(binding, slot))
                        .map(|t| t.iter().copied().collect::<Vec<_>>())
                        .as_deref()
                    {
                        Some([t]) => Some(*t),
                        _ => None,
                    }
                })
                .filter(|t| image_shape(t).is_some())
        };
        let mut per_slot = vec![None; N_SLOTS];
        let mut shared = BTreeMap::<ImageTy, usize>::new();
        for r in &regions {
            let Some(t) = slot_ty(r.slot) else {
                continue;
            };
            if binding == 0 {
                if let std::collections::btree_map::Entry::Vacant(e) = shared.entry(t) {
                    e.insert(images.len());
                    for v in 0..2 {
                        images.push((
                            job_image(&t, false, samples, seed, v)
                                .ok_or_else(|| PrepError::failed("sampled image shape"))?,
                            None,
                        ));
                    }
                }
                per_slot[r.slot as usize] = Some(shared[&t] + r.slot as usize % 2);
            } else if r.declared.is_some_and(|u| u.kind == ResourceType::Uav)
                || typed.contains_key(&(1, r.slot))
            {
                per_slot[r.slot as usize] = Some(images.len());
                images.push((
                    job_image(&t, true, false, seed, u64::from(r.slot))
                        .ok_or_else(|| PrepError::failed("storage image shape"))?,
                    Some(r.slot as usize),
                ));
            }
        }
        set0_images.insert(binding, per_slot);
    }
    let mut root_descs: Vec<RootBinding> = shaders
        .iter()
        .flat_map(|s| root_bindings(s, resources))
        .collect();
    root_descs.sort_unstable();
    root_descs.dedup();
    let root_descs = root_descs
        .into_iter()
        .enumerate()
        .map(|(i, b)| {
            (
                b,
                fill(seed, (1 << 40) + ((i as u64) << 20), ROOT_DESC_BYTES),
            )
        })
        .collect();
    Ok(Fixture {
        tables,
        regions,
        arena,
        root_descs,
        faults: false,
        faults_as_output: false,
        playtest: false,
        heap_limit: HEAP_LIMIT,
        seed,
        sampler_heap_mode: SamplerHeapMode::NonCompare,
        set0,
        images,
        set0_images,
        set0_texels: BTreeMap::new(),
        samplers,
        constants,
    })
}

pub fn build_playtest_fixture(
    resources: &[UsedResource],
    shader_views: &[FixtureShader<'_>],
    seed: u64,
    sampler_heap_mode: SamplerHeapMode,
) -> Result<Fixture, String> {
    let shaders_vec: Vec<&SpirvShader> = shader_views.iter().map(|fs| fs.shader()).collect();
    let shaders = &shaders_vec[..];
    let tables = table_slots(shaders);
    if tables.len() > PLAYTEST_MAX_TABLES as usize {
        return Err(format!(
            "{} descriptor tables (playtest heap holds {PLAYTEST_MAX_TABLES})",
            tables.len()
        ));
    }
    let n_slots = PLAYTEST_HEAP_LIMIT as usize + 1;
    let mut set0 = BTreeMap::<u32, BTreeSet<VarTy>>::new();
    for s in shaders {
        for ((set, binding), tys) in reflect_bindings(&s.spirv) {
            if set == 0 {
                set0.entry(binding).or_default().extend(tys);
            }
        }
    }
    let mut constants = BTreeMap::new();
    for s in shaders {
        for u in title_words(s).iter().filter(|u| u.root == RootType::Constants) {
            constants.insert(
                (u.slot, u.dword),
                word(seed ^ 0xc0, u64::from(u.slot) << 16 | u64::from(u.dword)) % 16,
            );
        }
    }
    let mut typed = BTreeMap::<(u32, u32), BTreeSet<ImageTy>>::new();
    let mut dyn_table_types = BTreeMap::<(u32, usize), BTreeSet<ImageTy>>::new();
    let mut samplers: Vec<(HwStage, Vec<JobSampler>)> = Vec::new();
    for &fs in shader_views {
        let s = fs.shader();
        let accesses = match fs {
            FixtureShader::V2(s, prov) => {
                set0_accesses_from_provenance(prov, &tables, resources, &s.spirv, Layout::TABLES)?
            }
            FixtureShader::External(s) => {
                let push = |dword: u32| {
                    let index = dword
                        .checked_sub((ud_offset(s.stage) / 4) as u32)
                        .filter(|&i| i < INLINE_USER_DATA_GFX);
                    match index.and_then(|i| s.user_data.iter().find(|u| u.index == i)) {
                        Some(u) if u.root == RootType::Table => tables
                            .iter()
                            .position(|&t| t == u.slot)
                            .map_or(Sym::Invalid, |k| Sym::Table {
                                k,
                                base: i64::from(table_base(k)),
                                scale: i64::from(ENTRY_BYTES),
                                off: Some(0),
                            }),
                        Some(u) if u.root == RootType::Constants => {
                            Sym::Const(ud_word(&tables, &constants, u.root, u.slot, u.dword))
                        }
                        _ => Sym::Dynamic,
                    }
                };
                set0_accesses(&s.spirv, &push, Layout::TABLES)
            }
        };
        for a in accesses {
            let VarTy::Image(t) = a.ty else {
                continue;
            };
            for arm in a.arms {
                match arm {
                    Arm::Table { k, entry }
                        if k < tables.len() && (0..i64::from(TABLE_ENTRIES)).contains(&entry) =>
                    {
                        typed
                            .entry((a.binding, live_slot(k, entry as u32)))
                            .or_default()
                            .insert(t);
                    }
                    Arm::TableDynamic(k) if k < tables.len() => {
                        dyn_table_types.entry((a.binding, k)).or_default().insert(t);
                    }
                    _ => {}
                }
            }
        }
        let stage = s.stage;
        if let Some((_, existing)) = samplers.iter_mut().find(|(st, _)| *st == stage) {
            if s.static_samplers.len() > existing.len() {
                *existing = s.static_samplers.iter().map(sampler_of).collect();
            }
        } else {
            samplers.push((stage, s.static_samplers.iter().map(sampler_of).collect()));
        }
    }
    let mut regions = Vec::new();
    let mut at = 0usize;
    let compact = tables.len() > MAX_TABLES as usize;
    for (k, &t) in tables.iter().enumerate() {
        for e in 0..TABLE_ENTRIES {
            let declared = declared_at(resources, t, e);
            let len = if compact && declared.is_none() {
                SMALL_REGION
            } else {
                region_len(declared.as_ref())
            };
            regions.push(Region {
                table: t,
                entry: e,
                slot: live_slot(k, e),
                offset: at,
                len,
                declared,
            });
            at += len;
        }
    }
    let arena = fill(seed, 0, at);
    let samples = shaders.iter().any(|s| {
        !s.static_samplers.is_empty() || set0.contains_key(&BIND_SAMPLER_HEAP)
    });
    let mut images = Vec::new();
    let mut set0_images = BTreeMap::new();
    const MAX_STORAGE_IMAGES: usize = 64;
    let mut storage_image_count = 0usize;
    for (&binding, tys) in set0.iter().filter(|(b, _)| matches!(b, 0 | 1)) {
        let fallback_ty = tys.iter().find_map(|v| match v {
            VarTy::Image(t) if image_shape(t).is_some() => Some(*t),
            _ => None,
        });
        let single = match tys.iter().collect::<Vec<_>>()[..] {
            [VarTy::Image(t)] if image_shape(t).is_some() => Some(*t),
            _ => None,
        };
        let slot_ty = |r: &Region, k: usize| -> Option<ImageTy> {
            if let Some(t) = single {
                return Some(t);
            }
            if let Some(set) = typed.get(&(binding, r.slot))
                && let Some(t) = set.iter().copied().find(|t| image_shape(t).is_some())
            {
                return Some(t);
            }
            if let Some(set) = dyn_table_types.get(&(binding, k))
                && let Some(t) = set.iter().copied().find(|t| image_shape(t).is_some())
            {
                return Some(t);
            }
            if binding == 0 {
                fallback_ty
            } else {
                None
            }
        };
        let mut per_slot = vec![None; n_slots];
        let mut shared = BTreeMap::<ImageTy, usize>::new();
        for r in &regions {
            let k = tables.iter().position(|&t| t == r.table).unwrap_or(0);
            let Some(t) = slot_ty(r, k) else {
                continue;
            };
            if binding == 0 {
                if let std::collections::btree_map::Entry::Vacant(e) = shared.entry(t) {
                    e.insert(images.len());
                    for v in 0..2 {
                        if let Some(im) = job_image(&t, false, samples, seed, v) {
                            images.push((im, None));
                        }
                    }
                }
                if let Some(&base) = shared.get(&t)
                    && base + 1 < images.len()
                {
                    per_slot[r.slot as usize] = Some(base + r.slot as usize % 2);
                }
            } else {
                let want = r.declared.is_some_and(|u| u.kind == ResourceType::Uav)
                    || typed.contains_key(&(1, r.slot))
                    || (dyn_table_types.contains_key(&(1, k)) && r.entry < 16);
                if want && storage_image_count < MAX_STORAGE_IMAGES {
                    if let Some(im) = job_image(&t, true, false, seed, u64::from(r.slot)) {
                        per_slot[r.slot as usize] = Some(images.len());
                        images.push((im, Some(r.slot as usize)));
                        storage_image_count += 1;
                    }
                }
            }
        }
        set0_images.insert(binding, per_slot);
    }
    let mut set0_texels = BTreeMap::new();
    for (&binding, tys) in set0.iter().filter(|(b, _)| matches!(b, 3 | 6)) {
        let fallback_fmt = tys.iter().find_map(|v| match v {
            VarTy::Image(t) => Some(view_format(t, false)),
            _ => None,
        });
        let mut per_slot = vec![None; n_slots];
        for r in &regions {
            let k = tables.iter().position(|&t| t == r.table).unwrap_or(0);
            let fmt = typed
                .get(&(binding, r.slot))
                .and_then(|s| s.iter().next())
                .or_else(|| {
                    dyn_table_types
                        .get(&(binding, k))
                        .and_then(|s| s.iter().next())
                })
                .map(|t| view_format(t, false))
                .or(fallback_fmt);
            per_slot[r.slot as usize] = fmt;
        }
        set0_texels.insert(binding, per_slot);
    }
    let mut root_descs: Vec<RootBinding> = shaders
        .iter()
        .flat_map(|s| root_bindings(s, resources))
        .collect();
    root_descs.sort_unstable();
    root_descs.dedup();
    let root_descs = root_descs
        .into_iter()
        .enumerate()
        .map(|(i, b)| {
            (
                b,
                fill(seed, (1 << 40) + ((i as u64) << 20), ROOT_DESC_BYTES),
            )
        })
        .collect();
    Ok(Fixture {
        tables,
        regions,
        arena,
        root_descs,
        faults: false,
        faults_as_output: false,
        playtest: true,
        heap_limit: PLAYTEST_HEAP_LIMIT,
        seed,
        sampler_heap_mode,
        set0,
        images,
        set0_images,
        set0_texels,
        samplers,
        constants,
    })
}

const B_GLOBALS: usize = 0;
const B_ROOT: usize = 1;
const B_ARENA: usize = 2;
const B_TABLES: usize = 3;
const B_SHIFTS: usize = 4;
const B_STRIDES: usize = 5;
const B_ZERO: usize = 6;
const B_SINK: usize = 7;
const B_FAULTS: usize = 8;
const B_USER: usize = 9;
const B_LOOP_REPORT: usize = 10;
const B_RT_INSTANCES: usize = 11;
const B_RT_POOL: usize = 12;
const B_ROOT_DESCS: usize = 13;

impl Fixture {
    pub fn image_note(&self) -> String {
        let aliased = |b: u32| self.set0.get(&b).map_or(0, BTreeSet::len);
        let bound = |b: u32| {
            let slots = self.set0_images.get(&b).into_iter().flat_map(|v| {
                v.iter()
                    .enumerate()
                    .filter(|(_, i)| i.is_some())
                    .map(|(s, _)| s as u32)
            });
            let names: Vec<String> = slots
                .map(|s| {
                    self.regions.iter().find(|r| r.slot == s).map_or_else(
                        || format!("slot{s}"),
                        |r| format!("t{}e{}", r.table, r.entry),
                    )
                })
                .collect();
            match names.len() {
                0..=16 => names.join(","),
                n => format!("{} .. {} ({n} slots)", names[..8].join(","), names[n - 1]),
            }
        };
        format!(
            "[sampled {} types: {}; storage {} types: {}]",
            aliased(0),
            bound(0),
            aliased(1),
            bound(1)
        )
    }

    fn ud_value(&self, root: RootType, slot: u8, dword: u32) -> u32 {
        if let RootType::Other(kind) = root
            && (kind == USER_VIEW_ADDRESS || kind == USER_VIEW_ADDRESS + 1)
        {
            let offset = self
                .regions
                .iter()
                .find(|r| r.table == slot && r.entry == dword / (ENTRY_BYTES / 4))
                .map_or(0u64, |r| r.offset as u64);
            // Guest addresses exposed to shader arithmetic must be identical on both devices.
            let address = 0x0000_1000_0000_0000u64 + offset;
            return if kind == USER_VIEW_ADDRESS {
                address as u32
            } else {
                (address >> 32) as u32
            };
        }
        ud_word(&self.tables, &self.constants, root, slot, dword)
    }

    /// The job for a module of the lists, or for a look at its buffers; one on records is refused by the card unless its records lie at K 0.
    pub fn job<'a>(&self, s: &'a SpirvShader) -> CorpusJob<'a> {
        self.job_on(s, 0)
    }

    /// `k_high`: of the card whose module this is ([`crate::gpu::GpuInfo::k_high`]).
    pub fn job_on<'a>(&self, s: &'a SpirvShader, k_high: u32) -> CorpusJob<'a> {
        let (first, pixel) = if s.stage == HwStage::Ps { (None, Some(s)) } else { (Some(s), None) };
        self.onto_records(self.lists_job(s), first, pixel, k_high)
    }

    /// `job` for the stages' plans, where they are on records. All stages of a pipeline are, or none.
    fn onto_records<'a>(&self, job: CorpusJob<'a>, first: Option<&SpirvShader>, pixel: Option<&SpirvShader>, k_high: u32) -> CorpusJob<'a> {
        let plan = |s: Option<&'_ SpirvShader>| s.and_then(|s| s.push_plan.clone());
        let plans = [plan(first), plan(pixel)];
        if plans.iter().all(Option::is_none) {
            return job;
        }
        assert_eq!(plans.iter().flatten().count(), first.iter().chain(&pixel).count(), "a stage on records beside one of the lists");
        let bound = Bound {
            views: self.views_on_records(),
            root_views: self.root_descs.iter().enumerate().map(|(i, (b, _))| (b.slot, (B_ROOT_DESCS + i, 0))).collect(),
            constant: &|slot, dword| self.constants.get(&(slot, dword)).copied(),
            quad_mask: self.playtest.then_some(0),
        };
        job.onto_records(plans[0].as_ref(), plans[1].as_ref(), k_high, LOOP_SLOT, &bound).unwrap_or_else(|e| panic!("a job on records: {e}"))
    }

    /// The regions as a shader on records finds them. One no console code declares may be written.
    fn views_on_records(&self) -> Vec<BoundView> {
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
        self.regions.iter().map(|r| BoundView { table: r.table, entry: r.entry, slot: r.slot, what: what(r) }).collect()
    }

    fn lists_job<'a>(&self, s: &'a SpirvShader) -> CorpusJob<'a> {
        let n_slots = self.heap_limit as usize + 1;
        let tables: Vec<u8> = heap_table(self.tables.len())
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        let mut shifts = vec![0u8; n_slots * 4];
        let mut strides = vec![0u8; n_slots * 4];
        for r in &self.regions {
            let stride = r.declared.map_or(4, |u| u.stride.max(1));
            strides[r.slot as usize * 4..r.slot as usize * 4 + 4]
                .copy_from_slice(&stride.to_le_bytes());
        }
        // Populate HeapImageDims when binding 2 (SSBO) is absent so image_get_resinfo sees real dims without clobbering buffer shifts.
        if self.playtest && !self.set0.contains_key(&2) {
            for binding in [0u32, 1u32] {
                if let Some(per_slot) = self.set0_images.get(&binding) {
                    for (slot, im_idx) in per_slot.iter().enumerate() {
                        let Some(&idx) = im_idx.as_ref() else {
                            continue;
                        };
                        let im = &self.images[idx].0;
                        let hw_type = match im.view_type {
                            vk::ImageViewType::TYPE_1D => HeapImageDims::HW_TYPE_1D,
                            vk::ImageViewType::TYPE_1D_ARRAY => HeapImageDims::HW_TYPE_1D_ARRAY,
                            vk::ImageViewType::TYPE_2D => HeapImageDims::HW_TYPE_2D,
                            vk::ImageViewType::TYPE_2D_ARRAY => HeapImageDims::HW_TYPE_2D_ARRAY,
                            vk::ImageViewType::TYPE_3D => HeapImageDims::HW_TYPE_3D,
                            vk::ImageViewType::CUBE | vk::ImageViewType::CUBE_ARRAY => {
                                HeapImageDims::HW_TYPE_CUBE
                            }
                            _ => continue,
                        };
                        let depth_or_layers = if im.view_type == vk::ImageViewType::TYPE_3D {
                            im.extent[2]
                        } else {
                            im.layers
                        };
                        if let Ok([w0, w1]) = HeapImageDims::pack(
                            im.extent[0],
                            im.extent[1],
                            depth_or_layers,
                            im.mips,
                            hw_type,
                        ) {
                            shifts[slot * 4..slot * 4 + 4].copy_from_slice(&w0.to_le_bytes());
                            strides[slot * 4..slot * 4 + 4].copy_from_slice(&w1.to_le_bytes());
                        }
                    }
                }
            }
        }
        let ud_words = s.user_data.iter().map(|u| u.index + 1).max().unwrap_or(0) as usize;
        let mut user = vec![0u8; (ud_words * 4).max(16)];
        let mut push = [0u8; PUSH_BYTES as usize];
        for u in &s.user_data {
            let v = self.ud_value(u.root, u.slot, u.dword).to_le_bytes();
            user[u.index as usize * 4..u.index as usize * 4 + 4].copy_from_slice(&v);
            if u.index < INLINE_USER_DATA_GFX {
                let at = ud_offset(s.stage) + 4 * u.index as usize;
                push[at..at + 4].copy_from_slice(&v);
            }
        }
        let mut root_buf = vec![0u8; ROOT_OFF_DESCS + 16 * s.root_bindings.len().max(1)];
        let has_rt = self.set0.contains_key(&BIND_TLAS);
        if has_rt {
            for k in 0..4usize {
                let at = ROOT_OFF_RTAS_SLOTS as usize + 4 * k;
                root_buf[at..at + 4].copy_from_slice(&1u32.to_le_bytes());
            }
        }
        let rt_instances: Vec<u8> = [0u32, u32::MAX, u32::MAX, u32::MAX]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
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
            vec![0u8; if self.playtest { LOOP_REPORT_BYTES } else { 16 }],
            rt_instances,
            rt_pool,
        ];
        debug_assert_eq!(buffers.len(), B_ROOT_DESCS);
        buffers.extend(self.root_descs.iter().map(|(_, b)| b.clone()));
        let size = |i: usize, b: &[Vec<u8>]| Some(b[i].len() as u32);
        let mut ptrs = vec![
            JobPtr {
                buf: B_GLOBALS,
                at: 0,
                target: B_TABLES,
                offset: 0,
                size: size(B_TABLES, &buffers),
            },
            JobPtr {
                buf: B_GLOBALS,
                at: 16,
                target: B_SHIFTS,
                offset: 0,
                size: size(B_SHIFTS, &buffers),
            },
            JobPtr {
                buf: B_GLOBALS,
                at: 32,
                target: B_ZERO,
                offset: 0,
                size: size(B_ZERO, &buffers),
            },
            JobPtr {
                buf: B_GLOBALS,
                at: 48,
                target: B_STRIDES,
                offset: 0,
                size: size(B_STRIDES, &buffers),
            },
            JobPtr {
                buf: B_GLOBALS,
                at: GLOBAL_OFF_RT_COUNTS as usize,
                target: if has_rt || self.playtest { B_SINK } else { B_ZERO },
                offset: 0,
                size: size(if has_rt || self.playtest { B_SINK } else { B_ZERO }, &buffers),
            },
            JobPtr {
                buf: B_GLOBALS,
                at: 80,
                target: if self.faults { B_FAULTS } else { B_ZERO },
                offset: 0,
                size: size(B_FAULTS, &buffers),
            },
            JobPtr {
                buf: B_GLOBALS,
                at: GLOBAL_OFF_POOL as usize,
                target: if has_rt || self.playtest { B_RT_POOL } else { B_ZERO },
                offset: 0,
                size: size(if has_rt || self.playtest { B_RT_POOL } else { B_ZERO }, &buffers),
            },
            JobPtr {
                buf: B_ROOT,
                at: ROOT_OFF_USER_DATA,
                target: B_USER,
                offset: 0,
                size: size(B_USER, &buffers),
            },
        ];
        if has_rt || self.playtest {
            for k in 0..4usize {
                ptrs.push(JobPtr {
                    buf: B_ROOT,
                    at: ROOT_OFF_INSTANCES as usize + 16 * k,
                    target: B_RT_INSTANCES,
                    offset: 0,
                    size: size(B_RT_INSTANCES, &buffers),
                });
            }
        }
        for (i, b) in s.root_bindings.iter().enumerate() {
            let k = self
                .root_descs
                .iter()
                .position(|(r, _)| r == b)
                .expect("root binding");
            ptrs.push(JobPtr {
                buf: B_ROOT,
                at: ROOT_OFF_DESCS + 16 * i,
                target: B_ROOT_DESCS + k,
                offset: 0,
                size: Some(ROOT_DESC_BYTES as u32),
            });
        }
        ptrs.push(JobPtr {
            buf: B_GLOBALS,
            at: 112,
            target: B_ZERO,
            offset: 0,
            size: None,
        });
        ptrs.push(JobPtr {
            buf: B_GLOBALS,
            at: 120,
            target: B_SINK,
            offset: 0,
            size: None,
        });
        CorpusJob {
            spirv: s.spirv_bytes(),
            required_subgroup_size: s.required_subgroup_size,
            groups: [1; 3],
            push,
            push_ptrs: vec![
                (PC_GLOBALS, B_GLOBALS, 0),
                (
                    (if s.stage == HwStage::Ps {
                        PC_OFF_PS_ROOT_BDA
                    } else {
                        PC_OFF_STAGE0_ROOT_BDA
                    }) as usize,
                    B_ROOT,
                    0,
                ),
            ],
            buffers,
            ptrs,
            set0: self.set0_bindings(),
            images: self.images.iter().map(|(im, _)| im.clone()).collect(),
            samplers: self.samplers_of(s.stage),
            records: None,
        }
    }

    fn set0_bindings(&self) -> Vec<Set0Binding> {
        let n_slots = self.heap_limit as usize + 1;
        let mut set0 = Vec::new();
        for (&binding, tys) in &self.set0 {
            if binding == BIND_SAMPLER_HEAP {
                set0.push(Set0Binding {
                    binding,
                    ty: vk::DescriptorType::SAMPLER,
                    slots: vec![Set0Desc::Null; SAMPLER_HEAP_SLOTS],
                });
                continue;
            }
            if binding == BIND_TLAS {
                let mut slots = vec![Set0Desc::Accel; TLAS_SLOTS];
                slots[NULL_SLOT as usize] = Set0Desc::Null;
                set0.push(Set0Binding {
                    binding,
                    ty: vk::DescriptorType::ACCELERATION_STRUCTURE_KHR,
                    slots,
                });
                continue;
            }
            let ty = match binding {
                0 => vk::DescriptorType::SAMPLED_IMAGE,
                1 => vk::DescriptorType::STORAGE_IMAGE,
                2 => vk::DescriptorType::STORAGE_BUFFER,
                3 => vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
                _ => vk::DescriptorType::STORAGE_TEXEL_BUFFER,
            };
            let texel = match tys.iter().collect::<Vec<_>>()[..] {
                [VarTy::Image(t)] => Some(view_format(t, false)),
                _ => None,
            };
            let mut slots = vec![Set0Desc::Null; n_slots];
            for r in &self.regions {
                slots[r.slot as usize] = match binding {
                    0 | 1 => self
                        .set0_images
                        .get(&binding)
                        .and_then(|v| v[r.slot as usize])
                        .map_or(Set0Desc::Null, |image| Set0Desc::Image { image }),
                    2 => Set0Desc::Buffer {
                        buf: B_ARENA,
                        offset: r.offset as u64,
                        range: r.len as u64,
                    },
                    _ => {
                        let fmt = self
                            .set0_texels
                            .get(&binding)
                            .and_then(|v| v[r.slot as usize])
                            .or(texel);
                        fmt.map_or(Set0Desc::Null, |format| Set0Desc::Texel {
                            buf: B_ARENA,
                            offset: r.offset as u64,
                            range: r.len as u64,
                            format,
                        })
                    }
                };
            }
            if binding == 2 && self.playtest {
                slots[LOOP_SLOT as usize] = Set0Desc::Buffer {
                    buf: B_LOOP_REPORT,
                    offset: 0,
                    range: LOOP_REPORT_BYTES as u64,
                };
            }
            if !self.playtest {
                assert!(
                    slots[..FIRST_LIVE as usize]
                        .iter()
                        .all(|v| *v == Set0Desc::Null)
                        && slots[self.heap_limit as usize] == Set0Desc::Null
                );
            } else {
                debug_assert_eq!(slots[NULL_SLOT as usize], Set0Desc::Null);
                debug_assert_eq!(slots[self.heap_limit as usize], Set0Desc::Null);
            }
            set0.push(Set0Binding { binding, ty, slots });
        }
        set0
    }
}

/// The samplers backing the sampler heap, entry `i` taking `palette[i % palette.len()]`: point and linear filters, wrap, mirror, clamp and border addressing; none compares, as no access knows which entry it reads.
pub fn sampler_palette() -> Vec<JobSampler> {
    let base = JobSampler {
        mag: vk::Filter::LINEAR,
        min: vk::Filter::LINEAR,
        mip: vk::SamplerMipmapMode::LINEAR,
        address: [vk::SamplerAddressMode::REPEAT; 3],
        compare: None,
        reduction: None,
        border: vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
        mip_lod_bias: 0.0,
        min_lod: 0.0,
        max_lod: 15.0,
        anisotropy: None,
    };
    vec![
        base,
        JobSampler { mag: vk::Filter::NEAREST, min: vk::Filter::NEAREST, mip: vk::SamplerMipmapMode::NEAREST, address: [vk::SamplerAddressMode::CLAMP_TO_EDGE; 3], ..base },
        JobSampler { address: [vk::SamplerAddressMode::MIRRORED_REPEAT; 3], ..base },
        JobSampler { address: [vk::SamplerAddressMode::CLAMP_TO_BORDER; 3], ..base },
    ]
}

/// Compare-enabled sampler palette (`LESS_OR_EQUAL`) backing `OpImage*Dref*` accesses from the sampler heap.
pub fn sampler_palette_compare() -> Vec<JobSampler> {
    sampler_palette()
        .into_iter()
        .map(|s| JobSampler {
            compare: Some(vk::CompareOp::LESS_OR_EQUAL),
            ..s
        })
        .collect()
}

impl Fixture {
    pub fn seed(&self) -> u64 {
        self.seed
    }

    pub fn sampler_heap_mode(&self) -> SamplerHeapMode {
        self.sampler_heap_mode
    }

    pub fn loop_report_buffer(&self) -> Option<usize> {
        self.playtest.then_some(B_LOOP_REPORT)
    }

    /// The static samplers of `stage`'s modules (set 1 for the first stage, set 2 for pixel).
    pub fn samplers_of(&self, stage: HwStage) -> Vec<JobSampler> {
        self.samplers
            .iter()
            .find(|(s, _)| *s == stage)
            .map(|(_, v)| v.clone())
            .unwrap_or_default()
    }

    /// One job for a mesh (or vertex) stage and the pixel stage drawn after it, as the host binds them: shared set 0 and globals, the first stage's user data and root block at the stage-0 push offsets, the pixel stage's at the PS offsets.
    pub fn pair_job<'a>(&self, first: &'a SpirvShader, pixel: &'a SpirvShader, k_high: u32) -> CorpusJob<'a> {
        let mut job = self.lists_job(first);
        let ps = self.lists_job(pixel);
        let ud = PC_OFF_PS_UD as usize..PC_OFF_PS_UD as usize + 4 * INLINE_USER_DATA_GFX as usize;
        job.push[ud.clone()].copy_from_slice(&ps.push[ud]);
        let (root, user) = (job.buffers.len(), job.buffers.len() + 1);
        job.buffers.push(ps.buffers[B_ROOT].clone());
        job.buffers.push(ps.buffers[B_USER].clone());
        for p in ps.ptrs.iter().filter(|p| p.buf == B_ROOT) {
            let target = if p.target == B_USER { user } else { p.target };
            job.ptrs.push(JobPtr { buf: root, target, ..*p });
        }
        job.push_ptrs.push((PC_OFF_PS_ROOT_BDA as usize, root, 0));
        self.onto_records(job, Some(first), Some(pixel), k_high)
    }

    pub fn fault_buffer(&self) -> Option<usize> {
        (self.faults && !self.faults_as_output).then_some(B_FAULTS)
    }

    pub fn output_buffers(&self) -> Vec<usize> {
        let mut out = vec![B_ARENA];
        for (i, (b, _)) in self.root_descs.iter().enumerate() {
            if b.kind == RootDescKind::Uav {
                out.push(B_ROOT_DESCS + i);
            }
        }
        if self.faults_as_output {
            out.push(B_FAULTS);
        }
        out
    }

    pub fn output_buffer_names(&self) -> Vec<String> {
        let mut out = vec!["arena".to_string()];
        for (i, (b, _)) in self.root_descs.iter().enumerate() {
            if b.kind == RootDescKind::Uav {
                out.push(format!("root_uav{i}"));
            }
        }
        if self.faults_as_output {
            out.push("faults".to_string());
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sampler_heap_module(dref_op: Option<(u16, bool)>, static_set: u32) -> Vec<u32> {
        let mut w = vec![0x0723_0203, 0x0001_0600, 0, 50, 0];
        let mut put = |code: u16, args: &[u32]| {
            w.push(((args.len() as u32 + 1) << 16) | u32::from(code));
            w.extend_from_slice(args);
        };
        put(op::DECORATE, &[10, 34, 0]);
        put(op::DECORATE, &[10, 33, BIND_SAMPLER_HEAP]);
        put(op::DECORATE, &[11, 34, static_set]);
        put(op::DECORATE, &[11, 33, 0]);
        put(op::TYPE_SAMPLER, &[1]);
        put(op::TYPE_RUNTIME_ARRAY, &[2, 1]);
        put(op::TYPE_POINTER, &[3, 0, 2]);
        put(op::TYPE_POINTER, &[4, 0, 1]);
        put(op::VARIABLE, &[3, 10, 0]);
        put(op::VARIABLE, &[4, 11, 0]);
        put(op::ACCESS_CHAIN, &[4, 20, 10, 30]);
        put(op::LOAD, &[1, 21, 20]);
        put(op::LOAD, &[1, 22, 11]);
        put(op::SAMPLED_IMAGE, &[5, 23, 31, 21]);
        put(op::SAMPLED_IMAGE, &[5, 24, 31, 22]);
        put(op::IMAGE_SAMPLE_IMPLICIT_LOD, &[6, 25, 23, 32]);
        if let Some((opc, use_heap)) = dref_op {
            let si = if use_heap { 23 } else { 24 };
            put(opc, &[6, 26, si, 32, 33]);
        }
        w
    }

    #[test]
    fn depth_compare_sampling_inspects_actual_sampler_provenance() {
        let mut s = crate::capture::test_vertex();
        s.spirv = sampler_heap_module(Some((op::IMAGE_SAMPLE_DREF_IMPLICIT_LOD, true)), 1);
        assert_eq!(compare_samples_use_sampler_heap(&s.spirv), Ok(true));
        assert!(matches!(
            admit_paired(&s),
            Err(PrepError::Excluded {
                reason: SkipReason::DepthCompareSamplerHeap,
                ..
            })
        ));
        assert!(
            sampler_palette().iter().all(|p| p.compare.is_none()),
            "the palette never compares"
        );

        s.spirv = sampler_heap_module(Some((op::IMAGE_SAMPLE_PROJ_DREF_EXPLICIT_LOD, true)), 1);
        assert_eq!(compare_samples_use_sampler_heap(&s.spirv), Ok(true));

        s.spirv = sampler_heap_module(Some((op::IMAGE_SAMPLE_DREF_EXPLICIT_LOD, false)), 1);
        assert_eq!(compare_samples_use_sampler_heap(&s.spirv), Ok(false));
        assert_eq!(
            admit_paired(&s),
            Ok(()),
            "static-sampler compare must not be falsely excluded when sampler heap is also bound"
        );

        s.spirv = sampler_heap_module(Some((op::IMAGE_SAMPLE_PROJ_IMPLICIT_LOD, true)), 1);
        assert_eq!(compare_samples_use_sampler_heap(&s.spirv), Ok(false));
        assert_eq!(
            admit_paired(&s),
            Ok(()),
            "non-dref projective sampling from sampler heap must be admitted"
        );

        s.spirv = sampler_heap_module(None, 1);
        assert_eq!(admit_paired(&s), Ok(()), "plain sampling from the backed heap");
        assert!(matches!(
            admit(&s),
            Err(PrepError::Excluded {
                reason: SkipReason::NonStaticSampler,
                ..
            })
        ));

        let mut unresolved = sampler_heap_module(None, 1);
        unresolved.extend([6 << 16 | u32::from(op::IMAGE_SAMPLE_DREF_IMPLICIT_LOD), 6, 40, 49, 32, 33]);
        s.spirv = unresolved;
        assert!(matches!(admit_paired(&s), Err(PrepError::Failed(_))));
    }
    fn accepts(tables: &[u8], arm: Arm) -> bool {
        check_isolation(
            tables,
            &[Set0Access {
                binding: 2,
                ty: VarTy::Block,
                arms: BTreeSet::from([arm]),
            }],
        )
        .is_ok()
    }
    #[test]
    fn table_guards_and_direct_constants_are_disjoint() {
        let heap = heap_table(2);
        assert_eq!(resolve_heap(&heap, u32::MAX), NULL_SLOT);
        assert_eq!(resolve_heap(&heap, table_base(0)), 4);
        assert_eq!(
            resolve_heap(&heap, table_base(0) + TABLE_ENTRIES),
            TITLE_NULL
        );
        for slot in [0, 1, 2, 3, HEAP_LIMIT] {
            assert!(accepts(&[1], Arm::Direct(slot)))
        }
        for slot in [4, HEAP_LIMIT - 1, HEAP_LIMIT + 1, u32::MAX] {
            assert!(!accepts(&[1], Arm::Direct(slot)))
        }
        for arm in [
            Arm::Ambiguous,
            Arm::UnknownDirect,
            Arm::Absolute(table_base(0)),
            Arm::Table { k: 0, entry: -1 },
            Arm::Table { k: 0, entry: 2048 },
            Arm::Table { k: 1, entry: 0 },
        ] {
            assert!(!accepts(&[1], arm), "{arm:?}")
        }
        assert!(accepts(&[1], Arm::Table { k: 0, entry: 2047 }));
        assert!(accepts(&[1], Arm::TableDynamic(0)));
        assert!(!accepts(&[1, 2], Arm::TableDynamic(0)));
        assert!(!accepts(&[1], Arm::TableDynamic(1)));
    }
    #[test]
    fn graphics_fixture_tables_follow_the_table_abi() {
        use vesuvite_shader::emit::UserData;
        use vesuvite_shader::{TABLE_EMPTY_ROOT, TABLE_HEADER_TAG_MASK};

        let header = |w: u32| (w & TABLE_HEADER_TAG_MASK, w & TABLE_HEADER_LEN_MASK);
        let empty = (TABLE_EMPTY_ROOT >> 5) as usize;
        for n in 0..=MAX_TABLES as usize {
            let words = heap_table(n);
            assert_eq!(words.len(), heap_entries(n) as usize);
            assert_eq!(header(words[empty - 1]), (TABLE_HEADER_TAG, 0), "empty table header");
            for k in 0..n {
                let root = ud_word(&(0..n as u8).collect::<Vec<_>>(), &BTreeMap::new(), RootType::Table, k as u8, 0);
                assert_eq!(root % 32, 0);
                let s = (root >> 5) as usize;
                assert_eq!(s, table_base(k) as usize);
                assert_eq!(header(words[s - 1]), (TABLE_HEADER_TAG, TABLE_ENTRIES), "table {k} header");
                for e in 0..TABLE_ENTRIES {
                    assert_eq!(words[s + e as usize], live_slot(k, e));
                }
                assert!(TABLE_ENTRIES <= 16_384);
            }
            let tagged = words.iter().filter(|&&w| w & TABLE_HEADER_TAG_MASK == TABLE_HEADER_TAG).count();
            assert_eq!(tagged, n + 1, "only the empty table and each list table carry a header");
        }

        let mut s = crate::capture::test_vertex();
        s.user_data = (0..2u8)
            .map(|slot| UserData { index: u32::from(slot), slot, root: RootType::Table, dword: 0 })
            .collect();
        let fx = build_fixture(&[], &[(&s, &s)], 1).unwrap();
        let words: Vec<u32> = fx.job(&s).buffers[B_TABLES]
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(words, heap_table(2), "the uploaded tables buffer is the ABI-tagged heap table");
    }

    #[test]
    fn declared_table_descriptors_stay_in_one_entry() {
        let valid = |start| {
            check_declared(&[UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: start,
                lower_bound: 0,
                stride: 4,
                dwords: 4,
                user_data: 0,
                slot: 0,
            }])
            .is_ok()
        };
        let end = TABLE_ENTRIES * 8;
        assert!(valid(end - 4));
        for start in [5, end - 3, end, u32::MAX] {
            assert!(!valid(start))
        }
    }

    #[test]
    fn view_address_requires_aligned_in_range_entry_in_matching_table() {
        use vesuvite_shader::emit::UserData;
        let mut s = crate::capture::test_vertex();
        let entry = ENTRY_BYTES / 4;
        let end = TABLE_ENTRIES * entry;
        for root in [USER_VIEW_ADDRESS, USER_VIEW_ADDRESS + 1] {
            s.user_data = vec![UserData {
                index: 0,
                slot: 3,
                root: RootType::Other(root),
                dword: 0,
            }];
            assert!(admit(&s).is_err());
            s.user_data.push(UserData {
                index: 1,
                slot: 4,
                root: RootType::Table,
                dword: 0,
            });
            assert!(admit(&s).is_err());
            s.user_data[1].slot = 3;
            for dword in [0, entry, end - entry] {
                s.user_data[0].dword = dword;
                admit(&s).unwrap();
            }
            for dword in [1, end - 1, end, u32::MAX] {
                s.user_data[0].dword = dword;
                assert!(admit(&s).is_err());
            }
        }
    }

    fn set0_direct_slot_module(slot: Option<u32>, quad: bool) -> Vec<u32> {
        let mut w = vec![0x0723_0203, 0x0001_0600, 0, 50, 0];
        let mut put = |code: u16, args: &[u32]| {
            w.push(((args.len() as u32 + 1) << 16) | u32::from(code));
            w.extend_from_slice(args);
        };
        put(op::DECORATE, &[10, 34, 0]);
        put(op::DECORATE, &[10, 33, 2]);
        put(op::TYPE_INT, &[1, 32, 0]);
        put(op::TYPE_RUNTIME_ARRAY, &[2, 1]);
        put(op::TYPE_STRUCT, &[3, 2]);
        put(op::TYPE_RUNTIME_ARRAY, &[4, 3]);
        put(op::TYPE_POINTER, &[5, 12, 4]);
        put(op::TYPE_POINTER, &[6, 12, 3]);
        match slot {
            Some(value) => put(op::CONSTANT, &[1, 7, value]),
            None => put(op::UNDEF, &[1, 7]),
        }
        put(op::VARIABLE, &[5, 10, 12]);
        let index = if quad {
            put(op::TYPE_BOOL, &[8]);
            put(op::UNDEF, &[8, 9]);
            put(op::CONSTANT, &[1, 12, 3]);
            put(op::CONSTANT, &[1, 13, 0]);
            put(op::GROUP_NON_UNIFORM_QUAD_BROADCAST, &[1, 14, 12, 7, 13]);
            put(op::SELECT, &[1, 15, 9, 14, 13]);
            15
        } else {
            7
        };
        put(op::ACCESS_CHAIN, &[6, 20, 10, index]);
        w
    }

    #[test]
    fn quad_waterfall_checks_the_broadcast_slot() {
        for (slot, bounded) in [(Some(FIRST_LIVE - 1), true), (Some(FIRST_LIVE), false), (None, false)] {
            let words = set0_direct_slot_module(slot, true);
            let accesses = set0_accesses(&words, &|_| Sym::Dynamic, Layout::TABLES);
            assert_eq!(accesses.len(), 1);
            assert_eq!(check_isolation(&[0], &accesses).is_ok(), bounded);
        }
    }

    #[test]
    fn fixture_admission_checks_all_stages_and_waves_before_returning_exclusions() {
        use vesuvite_shader::emit::UserData;

        let access = |arms: &[Arm]| Set0Access {
            binding: 2,
            ty: VarTy::Block,
            arms: arms.iter().copied().collect(),
        };
        assert!(matches!(
            check_isolation(&[0, 1], &[access(&[Arm::TableDynamic(0), Arm::Direct(FIRST_LIVE)])]),
            Err(PrepError::Failed(ref msg)) if msg.contains("invalid direct slot")
        ));
        assert!(matches!(
            check_isolation(&[0, 1], &[access(&[Arm::TableDynamic(0), Arm::Table { k: 0, entry: i64::from(TABLE_ENTRIES) }])]),
            Err(PrepError::Failed(ref msg)) if msg.contains("outside its own")
        ));
        assert!(matches!(
            check_isolation(&[], &[access(&[Arm::TableDynamic(0)])]),
            Err(PrepError::Failed(ref msg)) if msg.contains("absent dynamic table")
        ));
        assert!(matches!(
            check_isolation(&[0, 1], &[access(&[Arm::TableDynamic(2)])]),
            Err(PrepError::Failed(ref msg)) if msg.contains("absent dynamic table")
        ));

        let two_tables = vec![
            UserData { index: 0, slot: 0, root: RootType::Table, dword: 0 },
            UserData { index: 1, slot: 1, root: RootType::Table, dword: 0 },
        ];
        let mut w32_excl = crate::capture::test_vertex();
        w32_excl.user_data = two_tables.clone();
        // A module of the pair picks from table 0 or 1 by an unknown number, or reads what its words say.
        let picks = [0, 1].map(dynamic_table_pick);
        let by = |s, table: usize| FixtureShader::V2(s, &picks[table]);
        let plain = FixtureShader::External;
        let build = |stages: &[(FixtureShader<'_>, FixtureShader<'_>)]| build_fixture_with_provenance(&[], stages, 1);

        let mut w64_bad_slot = crate::capture::test_vertex();
        w64_bad_slot.user_data = two_tables.clone();
        w64_bad_slot.spirv = set0_direct_slot_module(Some(FIRST_LIVE), false);
        assert!(
            matches!(
                build(&[(by(&w32_excl, 0), plain(&w64_bad_slot))]),
                Err(PrepError::Failed(ref msg)) if msg.contains("wave64")
            ),
            "wave64 invalid direct slot must beat wave32 TableIsolationUnproven"
        );

        let mut w64_ok = crate::capture::test_vertex();
        w64_ok.user_data = two_tables.clone();
        assert!(
            matches!(
                build(&[(by(&w32_excl, 0), plain(&w64_ok))]),
                Err(PrepError::Failed(ref msg)) if msg.contains("asymmetric wave fixture exclusion")
            ),
            "asymmetric wave fixture exclusion must fail closed"
        );

        assert!(
            matches!(
                build(&[(by(&w32_excl, 0), by(&w32_excl, 1))]),
                Err(PrepError::Failed(ref msg)) if msg.contains("asymmetric wave fixture exclusion")
            ),
            "mismatched wave exclusion evidence must fail closed"
        );

        let w64_excl = w32_excl.clone();
        assert!(matches!(
            build(&[(by(&w32_excl, 0), by(&w64_excl, 0))]),
            Err(PrepError::Excluded { reason: SkipReason::TableIsolationUnproven, .. })
        ));

        let mut ps32_ok = w64_ok.clone();
        ps32_ok.stage = HwStage::Ps;
        let mut ps64_bad = w64_bad_slot.clone();
        ps64_bad.stage = HwStage::Ps;
        assert!(
            matches!(
                build(&[(by(&w32_excl, 0), by(&w64_excl, 0)), (plain(&ps32_ok), plain(&ps64_bad))]),
                Err(PrepError::Failed(ref msg)) if msg.contains("Ps wave64")
            ),
            "pixel stage fixture failure must beat first-stage matching TableIsolationUnproven"
        );

        let ps64_excl = ps32_ok.clone();
        assert!(
            matches!(
                build(&[(by(&w32_excl, 0), by(&w64_excl, 0)), (plain(&ps32_ok), by(&ps64_excl, 1))]),
                Err(PrepError::Failed(ref msg)) if msg.contains("Ps asymmetric wave fixture exclusion")
            ),
            "asymmetric pixel wave exclusion must beat first-stage matching exclusion"
        );

        let mut w64_sampler_diff = w64_excl.clone();
        w64_sampler_diff.static_samplers = vec![StaticSampler {
            filter: 1,
            address: [0; 3],
            comparison: 0,
            border: 0,
            mip_lod_bias: 0.0,
            min_lod: 0.0,
            max_lod: 0.0,
            max_anisotropy: 1,
        }];
        let mut w32_sampler_diff = w32_excl.clone();
        w32_sampler_diff.static_samplers = vec![StaticSampler {
            filter: 0,
            address: [1; 3],
            comparison: 0,
            border: 0,
            mip_lod_bias: 0.0,
            min_lod: 0.0,
            max_lod: 0.0,
            max_anisotropy: 1,
        }];
        assert!(
            matches!(
                build(&[(by(&w32_sampler_diff, 0), by(&w64_sampler_diff, 0))]),
                Err(PrepError::Failed(ref msg)) if msg.contains("disagree on static samplers")
            ),
            "static sampler mismatch must beat TableIsolationUnproven"
        );

        let mut excl_and_fail = crate::capture::test_vertex();
        excl_and_fail.spirv = sampler_heap_module(None, 1);
        assert!(matches!(admit(&excl_and_fail), Err(PrepError::Excluded { .. })), "the sampler heap alone is an exclusion");
        excl_and_fail.user_data.push(UserData {
            index: 0,
            slot: 9,
            root: RootType::Other(USER_VIEW_ADDRESS),
            dword: 1,
        });
        assert!(
            matches!(admit(&excl_and_fail), Err(PrepError::Failed(_))),
            "an exclusion must not hide invalid user_data"
        );
    }
}
