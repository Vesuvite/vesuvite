#[path = "../../../crates/vesuvite-gpu/src/shader_replace/retired.rs"]
mod retired;

#[path = "../../../crates/vesuvite-gpu/src/shader_replace/interface_decl.rs"]
mod interface_decl;

#[path = "../../../crates/vesuvite-gpu/src/shader_replace/records_decl.rs"]
mod records_decl;

#[path = "../../../crates/vesuvite-gpu/src/shader_replace/caps.rs"]
mod caps;

mod records;
pub use records::RecordsModule;
pub use interface_decl::{Interface, bind_user_data, parse_interface, read_interface, user_data_reads};

use crate::descriptor::{
    expected_sampler_set, is_view_heap_binding, reflect_view_map, views_compatible,
};
use crate::parity::{
    Counts6, FeatureProfile, GateId, GateStatus, Issue, ModuleFacts, Observation, Outcome,
    PARITY_WAVES, ParityBaselineConfig, PinnedReplacement, PinnedReplacementKey,
    ReplacementArtifact, ReplacementInventory, ReplacementVariantSpec,
    ReplacementView, Severity, ShaderId, SubGateReport, ViewMap, parse_hex64_strict,
    parse_replace_stage, repl_abi_key, repl_cmp_key, stage_name, stage_replace_name,
};
use crate::spirv::{MAGIC, ModuleIndex, SpvType, extra_op, result_type_and_id, walk};
use vesuvite_shader::emit::sites::{RTAS_VIEWS, SLOT_RT_COUNTS, SLOT_RTAS, USER_RTAS};
use vesuvite_shader::emit::{
    HostShader, SLOT_FAULTS, SLOT_MEMORY, SLOT_SHIFTS, SLOT_STRIDES, SLOT_TABLES, StaticSampler,
    UserData,
};
use vesuvite_shader::emit_spirv::remap_dxc_spirv;
use vesuvite_shader::emit_spirv::types::{
    GLOBAL_OFF_FAULTS, GLOBAL_OFF_MEMORY, GLOBAL_OFF_POOL, GLOBAL_OFF_RT_COUNTS,
    GLOBAL_OFF_SHIFTS, GLOBAL_OFF_SINK_VA, GLOBAL_OFF_STRIDES, GLOBAL_OFF_TABLES,
    GLOBAL_OFF_ZERO_VA, PC_OFF_GLOBALS_BDA, PC_OFF_PS_ROOT_BDA, PC_OFF_STAGE0_ROOT_BDA,
    PUSH_CONSTANTS_SIZE, ROOT_OFF_INSTANCES, ROOT_OFF_RTAS_SLOTS, ROOT_OFF_USER_DATA,
    SET_SAMPLERS_PS, SET_SAMPLERS_STAGE0, cap, dec, op, storage,
};
use vesuvite_shader::{
    Container, FourCC, HwStage, NativeProgram, ResourceType, RootType, native_programs,
};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};

const SUB_GATE_ABI: &str = "g1_replacement_abi";
const SUB_GATE_VS_NATIVE: &str = "g1_replacement_vs_native";
const PRIMARY_VARIANT: &str = "primary";
const WIDE_VARIANT_NAME: &str = "heap-2097152";
const REPLACEMENT_TARGET_ENV: &str = "vulkan1.3";
const SLOT_POOL: u8 = 254;
const SLOT_INSTANCES: u8 = SLOT_RTAS;
const OP_ATOMIC_COMPARE_EXCHANGE_WEAK: u16 = 231;

fn abi_issue(
    code: impl Into<String>,
    key: Option<String>,
    title_be: Option<u64>,
    stage: Option<HwStage>,
    message: impl Into<String>,
) -> Issue {
    Issue {
        gate: GateId::G1Descriptors,
        sub_gate: Some(SUB_GATE_ABI.to_string()),
        code: code.into(),
        severity: Severity::Error,
        key,
        title_be,
        digest_le: None,
        wave: None,
        stage,
        message: message.into(),
    }
}

fn cmp_issue(
    code: impl Into<String>,
    key: String,
    title_be: u64,
    digest_le: Option<u64>,
    wave: u32,
    stage: HwStage,
    message: impl Into<String>,
) -> Issue {
    Issue {
        gate: GateId::G1Descriptors,
        sub_gate: Some(SUB_GATE_VS_NATIVE.to_string()),
        code: code.into(),
        severity: Severity::Error,
        key: Some(key),
        title_be: Some(title_be),
        digest_le,
        wave: Some(wave),
        stage: Some(stage),
        message: message.into(),
    }
}

fn split_replacement_stem<'a>(name: &'a str, suffix: &str) -> Option<(&'a str, &'a str)> {
    let stem = name.strip_suffix(suffix)?;
    stem.split_once('.')
}

fn parse_replacement_filename(name: &str, suffix: &str) -> Option<(u64, HwStage, String, &'static str)> {
    let (hash_str, stage_str) = split_replacement_stem(name, suffix)?;
    let title_be = parse_hex64_strict(hash_str).ok()?;
    let stage = parse_replace_stage(stage_str)?;
    let canon_stage = stage_replace_name(stage)?;
    Some((title_be, stage, hash_str.to_string(), canon_stage))
}

fn check_retired_name(name: &str) -> Option<(Option<u64>, Option<HwStage>)> {
    for suffix in [".spv", ".views", ".interface", ".hlsl"] {
        if let Some(stem) = name.strip_suffix(suffix)
            && let Some((hash_str, stage_str)) = stem.split_once('.')
            && retired::is_retired(hash_str, stage_str)
        {
            let title_be = u64::from_str_radix(hash_str, 16).ok();
            let stage = parse_replace_stage(&stage_str.to_ascii_lowercase());
            return Some((title_be, stage));
        }
    }
    None
}

pub(crate) fn parse_views_text(text: &str) -> Result<(Vec<ReplacementView>, bool), String> {
    let mut views: Vec<ReplacementView> = Vec::new();
    let mut heap = false;
    for (n, raw_line) in text.lines().enumerate() {
        let line = raw_line.split('#').next().unwrap_or_default().trim();
        if line.is_empty() {
            continue;
        }
        if line == "heap" {
            heap = true;
            continue;
        }
        let bad = |what: &str| {
            format!("line {}: {what} (expected `<k> <root parameter> <dword> [positions]`)", n + 1)
        };
        let mut words: Vec<&str> = line.split_whitespace().collect();
        let positions = words.len() == 4 && words[3] == "positions";
        if positions {
            words.pop();
        }
        let nums: Vec<u32> = words
            .into_iter()
            .map(str::parse)
            .collect::<Result<_, _>>()
            .map_err(|_| bad("not three decimal numbers"))?;
        let &[k, slot, dword] = nums.as_slice() else {
            return Err(bad("not three numbers"));
        };
        if k >= u32::from(RTAS_VIEWS) {
            return Err(bad(&format!("structure view {k} out of range 0..{RTAS_VIEWS}")));
        }
        let slot = u8::try_from(slot).map_err(|_| bad(&format!("root parameter {slot} exceeds u8")))?;
        if dword % 8 != 0 {
            return Err(bad(&format!("dword {dword} is not a multiple of 8")));
        }
        if views.iter().any(|v| u32::from(v.k) == k) {
            return Err(bad(&format!("structure view {k} declared twice")));
        }
        views.push(ReplacementView { k: k as u8, slot, dword, positions });
    }
    if views.is_empty() {
        return Err("declares no structure view".to_string());
    }
    Ok((views, heap))
}

fn build_static_sampler(words: [u32; 4], compare: bool) -> StaticSampler {
    let mut s = StaticSampler::from_words(words);
    if compare {
        s.filter |= 0x80;
    }
    s
}

pub(crate) fn scan_required_static_samplers(words: &[u32], stage: HwStage) -> Vec<u32> {
    let target_set = if stage == HwStage::Ps { SET_SAMPLERS_PS } else { SET_SAMPLERS_STAGE0 };
    if let Ok(idx) = ModuleIndex::build(words) {
        let mut out: Vec<u32> = idx
            .descriptor_sets
            .iter()
            .filter_map(|(&id, &set)| (set == target_set).then(|| idx.binding(id)).flatten())
            .collect();
        out.sort_unstable();
        out.dedup();
        return out;
    }
    if words.len() < 5 || words[0] != MAGIC {
        return Vec::new();
    }
    let mut sets: HashMap<u32, u32> = HashMap::new();
    let mut bindings: HashMap<u32, u32> = HashMap::new();
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let opc = (words[i] & 0xffff) as u16;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        if opc == op::DECORATE && wc >= 4 {
            let target = words[i + 1];
            let d = words[i + 2];
            let val = words[i + 3];
            if d == dec::DESCRIPTOR_SET {
                sets.insert(target, val);
            } else if d == dec::BINDING {
                bindings.insert(target, val);
            }
        }
        i += wc;
    }
    let mut out: Vec<u32> = sets
        .into_iter()
        .filter_map(|(id, set)| (set == target_set).then(|| bindings.get(&id).copied()).flatten())
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

pub(crate) fn formatless_requirements(words: &[u32]) -> Result<(bool, bool), &'static str> {
    if words.len() < 5 || words[0] != MAGIC {
        return Err("malformed SPIR-V header");
    }
    let mut needs_read = false;
    let mut needs_write = false;
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let opc = (words[i] & 0xffff) as u16;
        if wc == 0 || wc > words.len() - i {
            return Err("malformed SPIR-V capability");
        }
        if opc != op::CAPABILITY {
            break;
        }
        if wc != 2 {
            return Err("malformed SPIR-V capability");
        }
        match words[i + 1] {
            cap::STORAGE_IMAGE_READ_WITHOUT_FORMAT => needs_read = true,
            cap::STORAGE_IMAGE_WRITE_WITHOUT_FORMAT => needs_write = true,
            _ => {}
        }
        i += wc;
    }
    Ok((needs_read, needs_write))
}

pub(crate) fn check_formatless_caps(
    words: &[u32],
    profile: &FeatureProfile,
) -> Result<(), (&'static str, &'static str)> {
    let (needs_read, needs_write) =
        formatless_requirements(words).map_err(|e| ("replacement_malformed_spirv", e))?;
    if needs_read && !profile.storage_image_read_without_format {
        return Err((
            "replacement_formatless_read_unsupported",
            "profile lacks storage_image_read_without_format",
        ));
    }
    if needs_write && !profile.storage_image_write_without_format {
        return Err((
            "replacement_formatless_write_unsupported",
            "profile lacks storage_image_write_without_format",
        ));
    }
    Ok(())
}

/// `host` with the structures of `views`, each behind the words the title's layout has.
pub(crate) fn with_views(host: &HostShader, views: &[ReplacementView]) -> HostShader {
    let mut with = host.clone();
    for v in views {
        let root = RootType::Other(USER_RTAS + u32::from(v.k));
        let index = with.user_data.iter().map(|u| u.index + 1).max().unwrap_or(0);
        with.user_data.push(UserData { index, slot: v.slot, root, dword: v.dword });
        let slot = SLOT_RTAS + v.k;
        if !with.root_srvs.contains(&slot) {
            with.root_srvs.push(slot);
        }
        if v.positions {
            for uav_slot in [SLOT_INSTANCES + v.k, SLOT_POOL, SLOT_RT_COUNTS] {
                if !with.root_uavs.contains(&uav_slot) {
                    with.root_uavs.push(uav_slot);
                }
            }
        }
    }
    with
}

pub(crate) fn build_standalone(
    iface: &Interface,
    native: &NativeProgram,
) -> Result<HostShader, (&'static str, String)> {
    if native.is_spilled() {
        return Err((
            "standalone_spilled_user_data",
            "standalone replacement program has a spilled user-data table".to_string(),
        ));
    }
    let mut host = HostShader {
        stage: native.stage,
        user_data: Vec::new(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
        half_accesses: 0,
        lds_meetings: [0; 2],
        constant_reads: Vec::new(),
        slot_views: Vec::new(),
    };
    for p in &native.layout {
        match p.root {
            RootType::Constants | RootType::Table => {
                for dword in 0..p.sgprs.max(1) {
                    let index = u32::from(p.user_data) + dword;
                    if !host.user_data.iter().any(|u| u.index == index) {
                        host.user_data.push(UserData { index, slot: p.slot, root: p.root, dword });
                    }
                }
            }
            RootType::Descriptor => {
                let kinds: Vec<ResourceType> = native
                    .used
                    .iter()
                    .filter(|u| u.slot == p.slot && u.root == p.root)
                    .map(|u| u.kind)
                    .collect();
                let list = match kinds.first() {
                    Some(ResourceType::Cbv) => &mut host.root_cbvs,
                    Some(ResourceType::Srv) => &mut host.root_srvs,
                    Some(ResourceType::Uav) => &mut host.root_uavs,
                    _ => {
                        return Err((
                            "standalone_root_descriptor_unknown_kind",
                            format!("root descriptor parameter {} has kinds {kinds:?}", p.slot),
                        ));
                    }
                };
                if !list.contains(&p.slot) {
                    list.push(p.slot);
                }
            }
            RootType::ImmediateSampler | RootType::ResourceHeap | RootType::SamplerHeap => {}
            RootType::Other(n) => {
                return Err((
                    "standalone_unsupported_root_type",
                    format!("standalone replacement layout contains RootType::Other({n})"),
                ));
            }
        }
    }
    let views_in_tables =
        native.used.iter().any(|u| u.root == RootType::Table && !matches!(u.kind, ResourceType::Sampler));
    if views_in_tables {
        host.root_srvs.push(SLOT_TABLES);
    }
    if iface.strides {
        host.root_srvs.push(SLOT_STRIDES);
    }
    if views_in_tables || iface.strides {
        host.root_srvs.push(SLOT_SHIFTS);
    }
    for &(words, compare) in &iface.samplers {
        host.samplers.push(words);
        host.static_samplers.push(build_static_sampler(words, compare));
    }
    host.user_data.sort_by_key(|u| u.index);
    Ok(host)
}

#[derive(Debug, Default)]
struct BdaRequirements {
    root_srvs: BTreeSet<u8>,
    root_uavs: BTreeSet<u8>,
    unresolved: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum BdaSlot {
    Srv(u8),
    Uav(u8),
    BuiltInScratch,
    UserData,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum BdaPtrOrigin {
    Header { is_globals: bool, offset: u64 },
    BufferData(BdaSlot),
}

#[derive(Debug, Default)]
struct TraceResult {
    origins: BTreeSet<BdaPtrOrigin>,
    unresolved: bool,
    hit_cycle: bool,
}

impl TraceResult {
    fn unresolved() -> Self {
        Self { origins: BTreeSet::new(), unresolved: true, hit_cycle: false }
    }

    fn merge(&mut self, other: Self) {
        self.origins.extend(other.origins);
        self.unresolved |= other.unresolved;
        self.hit_cycle |= other.hit_cycle;
    }
}

fn classify_header_field(is_globals: bool, off: u64) -> Option<(BdaSlot, bool)> {
    if is_globals {
        match off {
            o if o == u64::from(GLOBAL_OFF_TABLES) => Some((BdaSlot::Srv(SLOT_TABLES), true)),
            o if o == u64::from(GLOBAL_OFF_TABLES) + 8 => Some((BdaSlot::Srv(SLOT_TABLES), false)),
            o if o == u64::from(GLOBAL_OFF_SHIFTS) => Some((BdaSlot::Srv(SLOT_SHIFTS), true)),
            o if o == u64::from(GLOBAL_OFF_SHIFTS) + 8 => Some((BdaSlot::Srv(SLOT_SHIFTS), false)),
            o if o == u64::from(GLOBAL_OFF_MEMORY) => Some((BdaSlot::Srv(SLOT_MEMORY), true)),
            o if o == u64::from(GLOBAL_OFF_MEMORY) + 8 => Some((BdaSlot::Srv(SLOT_MEMORY), false)),
            o if o == u64::from(GLOBAL_OFF_STRIDES) => Some((BdaSlot::Srv(SLOT_STRIDES), true)),
            o if o == u64::from(GLOBAL_OFF_STRIDES) + 8 => {
                Some((BdaSlot::Srv(SLOT_STRIDES), false))
            }
            o if o == u64::from(GLOBAL_OFF_RT_COUNTS) => {
                Some((BdaSlot::Uav(SLOT_RT_COUNTS), true))
            }
            o if o == u64::from(GLOBAL_OFF_RT_COUNTS) + 8 => {
                Some((BdaSlot::Uav(SLOT_RT_COUNTS), false))
            }
            o if o == u64::from(GLOBAL_OFF_FAULTS) => Some((BdaSlot::Uav(SLOT_FAULTS), true)),
            o if o == u64::from(GLOBAL_OFF_FAULTS) + 8 => Some((BdaSlot::Uav(SLOT_FAULTS), false)),
            o if o == u64::from(GLOBAL_OFF_POOL) => Some((BdaSlot::Uav(SLOT_POOL), true)),
            o if o == u64::from(GLOBAL_OFF_POOL) + 8 => Some((BdaSlot::Uav(SLOT_POOL), false)),
            o if o == u64::from(GLOBAL_OFF_ZERO_VA) || o == u64::from(GLOBAL_OFF_SINK_VA) => {
                Some((BdaSlot::BuiltInScratch, true))
            }
            _ => None,
        }
    } else {
        let rtas_base = u64::from(ROOT_OFF_RTAS_SLOTS);
        let rtas_end = rtas_base + 4 * u64::from(RTAS_VIEWS);
        let inst_base = u64::from(ROOT_OFF_INSTANCES);
        let inst_end = inst_base + 16 * u64::from(RTAS_VIEWS);
        if (rtas_base..rtas_end).contains(&off) && (off - rtas_base).is_multiple_of(4) {
            let k = ((off - rtas_base) / 4) as u8;
            Some((BdaSlot::Srv(SLOT_RTAS + k), false))
        } else if (inst_base..inst_end).contains(&off) {
            let rem = (off - inst_base) % 16;
            let k = ((off - inst_base) / 16) as u8;
            match rem {
                0 => Some((BdaSlot::Uav(SLOT_INSTANCES + k), true)),
                8 => Some((BdaSlot::Uav(SLOT_INSTANCES + k), false)),
                _ => None,
            }
        } else if off == u64::from(ROOT_OFF_USER_DATA) {
            Some((BdaSlot::UserData, true))
        } else if off == u64::from(ROOT_OFF_USER_DATA) + 8 {
            Some((BdaSlot::UserData, false))
        } else {
            None
        }
    }
}

struct BdaScanner<'a> {
    index: &'a ModuleIndex<'a>,
    pc_var: Option<u32>,
    pc_block_ty: Option<u32>,
    root_bda_off: u32,
    param_call_args: HashMap<u32, Vec<u32>>,
    func_returns: HashMap<u32, Vec<u32>>,
    local_stores: HashMap<u32, Vec<u32>>,
    escaped_locals: HashSet<u32>,
}

impl<'a> BdaScanner<'a> {
    fn new(index: &'a ModuleIndex<'a>, stage: HwStage, reachable: &HashSet<u32>) -> Self {
        let mut pc_var = None;
        let mut pc_block_ty = None;
        for v in index.global_variables() {
            if v.storage_class == storage::PUSH_CONSTANT {
                pc_var = Some(v.id);
                pc_block_ty = index.pointer_type(v.result_type).map(|(_, pt)| pt);
                break;
            }
        }
        let root_bda_off = match stage {
            HwStage::Ps => PC_OFF_PS_ROOT_BDA,
            _ => PC_OFF_STAGE0_ROOT_BDA,
        };

        let mut params_by_func: HashMap<u32, Vec<u32>> = HashMap::new();
        let mut func_returns: HashMap<u32, Vec<u32>> = HashMap::new();
        for func in &index.functions {
            if !reachable.contains(&func.id) {
                continue;
            }
            let mut params = Vec::new();
            for inst in index.function_instructions(func).iter().skip(1) {
                if inst.opcode == op::FUNCTION_PARAMETER && inst.operands.len() >= 2 {
                    params.push(inst.operands[1]);
                } else {
                    break;
                }
            }
            params_by_func.insert(func.id, params);
            for &inst in index.function_instructions(func) {
                if inst.opcode == op::RETURN_VALUE && !inst.operands.is_empty() {
                    func_returns.entry(func.id).or_default().push(inst.operands[0]);
                }
            }
        }

        let mut param_call_args: HashMap<u32, Vec<u32>> = HashMap::new();
        let mut local_vars: HashSet<u32> = HashSet::new();
        let mut local_stores: HashMap<u32, Vec<u32>> = HashMap::new();
        let mut escaped_locals: HashSet<u32> = HashSet::new();
        for var in &index.variables {
            if matches!(var.storage_class, storage::FUNCTION | storage::PRIVATE) {
                local_vars.insert(var.id);
                if let Some(init) = var.initializer {
                    local_stores.entry(var.id).or_default().push(init);
                }
            }
        }
        for func in &index.functions {
            if !reachable.contains(&func.id) {
                continue;
            }
            for &inst in index.function_instructions(func) {
                if inst.opcode == op::FUNCTION_CALL && inst.operands.len() >= 3 {
                    let callee = inst.operands[2];
                    if let Some(params) = params_by_func.get(&callee) {
                        for (&pid, &aid) in params.iter().zip(&inst.operands[3..]) {
                            param_call_args.entry(pid).or_default().push(aid);
                        }
                    }
                }
                match inst.opcode {
                    op::LOAD | extra_op::LIFETIME_START | extra_op::LIFETIME_STOP => {}
                    op::STORE if inst.operands.len() >= 2 => {
                        if local_vars.contains(&inst.operands[0]) {
                            local_stores.entry(inst.operands[0]).or_default().push(inst.operands[1]);
                        }
                        if local_vars.contains(&inst.operands[1]) {
                            escaped_locals.insert(inst.operands[1]);
                        }
                    }
                    op::VARIABLE => {
                        if let Some(&init) = inst.operands.get(3)
                            && local_vars.contains(&init)
                        {
                            escaped_locals.insert(init);
                        }
                    }
                    op::FUNCTION
                    | op::FUNCTION_PARAMETER
                    | op::FUNCTION_END
                    | op::LABEL
                    | op::NOP
                    | op::LINE
                    | extra_op::NO_LINE
                    | op::LOOP_MERGE
                    | op::SELECTION_MERGE
                    | op::BRANCH
                    | op::RETURN
                    | op::KILL
                    | op::UNREACHABLE
                    | extra_op::TERMINATE_INVOCATION => {}
                    op::PHI if inst.operands.len() >= 4 => {
                        for &[val, _] in inst.operands[2..].as_chunks::<2>().0 {
                            if local_vars.contains(&val) {
                                escaped_locals.insert(val);
                            }
                        }
                    }
                    op::EXT_INST if inst.operands.len() >= 4 => {
                        for &op_id in &inst.operands[4..] {
                            if local_vars.contains(&op_id) {
                                escaped_locals.insert(op_id);
                            }
                        }
                    }
                    _ => {
                        let (res_ty, res_id) = result_type_and_id(inst.opcode, inst.operands);
                        let start = match (res_ty, res_id) {
                            (Some(_), Some(_)) => 2,
                            (None, Some(_)) => 1,
                            _ => 0,
                        };
                        if start < inst.operands.len() {
                            for &op_id in &inst.operands[start..] {
                                if local_vars.contains(&op_id) {
                                    escaped_locals.insert(op_id);
                                }
                            }
                        }
                    }
                }
            }
        }

        Self {
            index,
            pc_var,
            pc_block_ty,
            root_bda_off,
            param_call_args,
            func_returns,
            local_stores,
            escaped_locals,
        }
    }

    fn strip_copies(&self, mut id: u32) -> u32 {
        for _ in 0..16 {
            let Some(inst) = self.index.def_inst(id) else {
                break;
            };
            if matches!(inst.opcode, op::COPY_OBJECT | op::BITCAST) && inst.operands.len() >= 3 {
                id = inst.operands[2];
            } else {
                break;
            }
        }
        id
    }

    fn pc_byte_offset(&self, load_id: u32) -> Option<u32> {
        let pc_var = self.pc_var?;
        let block_ty = self.pc_block_ty?;
        let inst = self.index.def_inst(self.strip_copies(load_id))?;
        if inst.opcode != op::LOAD || inst.operands.len() < 3 {
            return None;
        }
        let mut ptr = inst.operands[2];
        let mut segments: Vec<Vec<u32>> = Vec::new();
        for _ in 0..16 {
            if ptr == pc_var {
                break;
            }
            let pinst = self.index.def_inst(ptr)?;
            match pinst.opcode {
                op::COPY_OBJECT | op::BITCAST if pinst.operands.len() >= 3 => {
                    ptr = pinst.operands[2];
                }
                op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN if pinst.operands.len() >= 4 => {
                    let idxs: Option<Vec<u32>> =
                        pinst.operands[3..].iter().map(|&c| self.index.const_u32(c)).collect();
                    segments.push(idxs?);
                    ptr = pinst.operands[2];
                }
                _ => return None,
            }
        }
        if ptr != pc_var {
            return None;
        }
        segments.reverse();
        let mut ty = block_ty;
        let mut byte = 0u32;
        for idx in segments.into_iter().flatten() {
            let step = match self.index.type_of(ty)? {
                SpvType::Struct { fields } => {
                    let off = self.index.member_offset(ty, idx)?;
                    ty = *fields.get(idx as usize)?;
                    off
                }
                SpvType::Array { elem, .. } | SpvType::RuntimeArray { elem } => {
                    let stride = self
                        .index
                        .decoration_literal(ty, dec::ARRAY_STRIDE)
                        .or_else(|| self.index.int_type(*elem).map(|(w, _)| w / 8))?;
                    ty = *elem;
                    stride.checked_mul(idx)?
                }
                SpvType::Vector { elem, .. } => {
                    let elem_bytes = match self.index.type_of(*elem)? {
                        SpvType::Int { width, .. } | SpvType::Float { width } => width / 8,
                        _ => return None,
                    };
                    ty = *elem;
                    elem_bytes.checked_mul(idx)?
                }
                _ => return None,
            };
            byte = byte.checked_add(step)?;
        }
        Some(byte)
    }

    fn is_pc_u64_at(&self, id: u32, byte_offset: u32) -> bool {
        let clean = self.strip_copies(id);
        let width = self.index.value_type(clean).and_then(|ty| self.index.int_type(ty)).map(|(w, _)| w);
        if width == Some(64) && self.pc_byte_offset(clean) == Some(byte_offset) {
            return true;
        }
        let Some(inst) = self.index.def_inst(clean) else {
            return false;
        };
        if inst.opcode != op::BITWISE_OR || inst.operands.len() < 4 {
            return false;
        }
        let pc_word = |val_id: u32| -> Option<u32> {
            let c = self.strip_copies(val_id);
            let w = self.index.value_type(c).and_then(|ty| self.index.int_type(ty)).map(|(bits, _)| bits);
            let byte = self.pc_byte_offset(c)?;
            (byte % 4 == 0 && w != Some(64)).then_some(byte / 4)
        };
        let base_word = byte_offset / 4;
        let matches_pair = |lo_id: u32, hi_id: u32| -> bool {
            let Some(lo_inst) = self.index.def_inst(self.strip_copies(lo_id)) else {
                return false;
            };
            let Some(hi_inst) = self.index.def_inst(self.strip_copies(hi_id)) else {
                return false;
            };
            if lo_inst.opcode != op::U_CONVERT || lo_inst.operands.len() < 3 {
                return false;
            }
            if hi_inst.opcode != op::SHIFT_LEFT_LOGICAL || hi_inst.operands.len() < 4 {
                return false;
            }
            if self.index.const_u64(hi_inst.operands[3]) != Some(32) {
                return false;
            }
            let Some(hi_conv) = self.index.def_inst(self.strip_copies(hi_inst.operands[2])) else {
                return false;
            };
            if hi_conv.opcode != op::U_CONVERT || hi_conv.operands.len() < 3 {
                return false;
            }
            pc_word(lo_inst.operands[2]) == Some(base_word)
                && pc_word(hi_conv.operands[2]) == Some(base_word + 1)
        };
        matches_pair(inst.operands[2], inst.operands[3])
            || matches_pair(inst.operands[3], inst.operands[2])
    }

    fn access_chain_const_byte_delta(&self, inst: crate::spirv::Inst<'_>) -> Option<u64> {
        let base = inst.operands[2];
        let (_, mut ty) = self.index.value_pointer_info(base)?;
        let idx_start = if matches!(
            inst.opcode,
            extra_op::PTR_ACCESS_CHAIN | extra_op::IN_BOUNDS_PTR_ACCESS_CHAIN
        ) {
            if inst.operands.len() < 4 || self.index.const_u64(inst.operands[3]) != Some(0) {
                return None;
            }
            4
        } else {
            3
        };
        let mut delta = 0u64;
        for &idx_id in &inst.operands[idx_start..] {
            let idx = self.index.const_u32(idx_id)?;
            let step = match self.index.type_of(ty)? {
                SpvType::Struct { fields } => {
                    let off = u64::from(self.index.member_offset(ty, idx)?);
                    ty = *fields.get(idx as usize)?;
                    off
                }
                SpvType::Array { elem, .. } | SpvType::RuntimeArray { elem } => {
                    let stride = u64::from(self.index.decoration_literal(ty, dec::ARRAY_STRIDE)?);
                    ty = *elem;
                    stride.checked_mul(u64::from(idx))?
                }
                SpvType::Vector { elem, .. } => {
                    let elem_bytes = match self.index.type_of(*elem)? {
                        SpvType::Int { width, .. } | SpvType::Float { width } => u64::from(width / 8),
                        _ => return None,
                    };
                    ty = *elem;
                    elem_bytes.checked_mul(u64::from(idx))?
                }
                _ => return None,
            };
            delta = delta.checked_add(step)?;
        }
        Some(delta)
    }

    fn trace_ptr(
        &self,
        ptr_id: u32,
        depth: u32,
        vis_ptr: &mut HashSet<u32>,
        vis_addr: &mut HashSet<u32>,
    ) -> TraceResult {
        if depth >= 48 {
            return TraceResult::unresolved();
        }
        if !vis_ptr.insert(ptr_id) {
            return TraceResult { origins: BTreeSet::new(), unresolved: false, hit_cycle: true };
        }
        let Some(inst) = self.index.def_inst(ptr_id) else {
            vis_ptr.remove(&ptr_id);
            return TraceResult::unresolved();
        };
        let res = match inst.opcode {
            op::COPY_OBJECT | op::BITCAST if inst.operands.len() >= 3 => {
                self.trace_ptr(inst.operands[2], depth + 1, vis_ptr, vis_addr)
            }
            op::ACCESS_CHAIN
            | op::IN_BOUNDS_ACCESS_CHAIN
            | extra_op::PTR_ACCESS_CHAIN
            | extra_op::IN_BOUNDS_PTR_ACCESS_CHAIN
                if inst.operands.len() >= 3 =>
            {
                let base_res = self.trace_ptr(inst.operands[2], depth + 1, vis_ptr, vis_addr);
                let mut out = TraceResult {
                    origins: BTreeSet::new(),
                    unresolved: base_res.unresolved,
                    hit_cycle: base_res.hit_cycle,
                };
                for origin in base_res.origins {
                    match origin {
                        BdaPtrOrigin::BufferData(slot) => {
                            out.origins.insert(BdaPtrOrigin::BufferData(slot));
                        }
                        BdaPtrOrigin::Header { is_globals, offset } => {
                            if let Some(delta) = self.access_chain_const_byte_delta(inst)
                                && let Some(new_off) = offset.checked_add(delta)
                            {
                                out.origins.insert(BdaPtrOrigin::Header { is_globals, offset: new_off });
                            } else {
                                out.unresolved = true;
                            }
                        }
                    }
                }
                out
            }
            op::CONVERT_U_TO_PTR if inst.operands.len() >= 3 => {
                self.trace_addr(inst.operands[2], depth + 1, vis_ptr, vis_addr)
            }
            op::SELECT if inst.operands.len() >= 5 => {
                let mut out = self.trace_ptr(inst.operands[3], depth + 1, vis_ptr, vis_addr);
                out.merge(self.trace_ptr(inst.operands[4], depth + 1, vis_ptr, vis_addr));
                out
            }
            op::PHI if inst.operands.len() >= 4 => {
                let mut out = TraceResult::default();
                for &[val, _] in inst.operands[2..].as_chunks::<2>().0 {
                    out.merge(self.trace_ptr(val, depth + 1, vis_ptr, vis_addr));
                }
                if out.hit_cycle
                    && out.origins.iter().any(|o| matches!(o, BdaPtrOrigin::Header { .. }))
                {
                    out.unresolved = true;
                }
                out
            }
            op::FUNCTION_PARAMETER => {
                if let Some(args) = self.param_call_args.get(&ptr_id)
                    && !args.is_empty()
                {
                    let mut out = TraceResult::default();
                    for &arg in args {
                        out.merge(self.trace_ptr(arg, depth + 1, vis_ptr, vis_addr));
                    }
                    out
                } else {
                    TraceResult::unresolved()
                }
            }
            op::FUNCTION_CALL if inst.operands.len() >= 3 => {
                if let Some(rets) = self.func_returns.get(&inst.operands[2])
                    && !rets.is_empty()
                {
                    let mut out = TraceResult::default();
                    for &r in rets {
                        out.merge(self.trace_ptr(r, depth + 1, vis_ptr, vis_addr));
                    }
                    out
                } else {
                    TraceResult::unresolved()
                }
            }
            op::LOAD if inst.operands.len() >= 3 => {
                let src = inst.operands[2];
                if !self.escaped_locals.contains(&src)
                    && let Some(vals) = self.local_stores.get(&src)
                    && !vals.is_empty()
                {
                    let mut out = TraceResult::default();
                    for &v in vals {
                        out.merge(self.trace_ptr(v, depth + 1, vis_ptr, vis_addr));
                    }
                    out
                } else {
                    TraceResult::unresolved()
                }
            }
            _ => TraceResult::unresolved(),
        };
        vis_ptr.remove(&ptr_id);
        res
    }

    fn shift_origins(base: TraceResult, delta: i128) -> TraceResult {
        let mut out = TraceResult {
            origins: BTreeSet::new(),
            unresolved: base.unresolved,
            hit_cycle: base.hit_cycle,
        };
        for origin in base.origins {
            match origin {
                BdaPtrOrigin::BufferData(slot) => {
                    out.origins.insert(BdaPtrOrigin::BufferData(slot));
                }
                BdaPtrOrigin::Header { is_globals, offset } => {
                    let shifted = i128::from(offset) + delta;
                    if let Ok(new_off) = u64::try_from(shifted) {
                        out.origins.insert(BdaPtrOrigin::Header { is_globals, offset: new_off });
                    } else {
                        out.unresolved = true;
                    }
                }
            }
        }
        out
    }

    fn trace_addr(
        &self,
        addr_id: u32,
        depth: u32,
        vis_ptr: &mut HashSet<u32>,
        vis_addr: &mut HashSet<u32>,
    ) -> TraceResult {
        if self.is_pc_u64_at(addr_id, PC_OFF_GLOBALS_BDA) {
            return TraceResult {
                origins: BTreeSet::from([BdaPtrOrigin::Header { is_globals: true, offset: 0 }]),
                unresolved: false,
                hit_cycle: false,
            };
        }
        if self.is_pc_u64_at(addr_id, self.root_bda_off) {
            return TraceResult {
                origins: BTreeSet::from([BdaPtrOrigin::Header { is_globals: false, offset: 0 }]),
                unresolved: false,
                hit_cycle: false,
            };
        }
        if depth >= 48 {
            return TraceResult::unresolved();
        }
        if !vis_addr.insert(addr_id) {
            return TraceResult { origins: BTreeSet::new(), unresolved: false, hit_cycle: true };
        }
        let Some(inst) = self.index.def_inst(addr_id) else {
            vis_addr.remove(&addr_id);
            return TraceResult::unresolved();
        };
        let res = match inst.opcode {
            op::COPY_OBJECT | op::BITCAST if inst.operands.len() >= 3 => {
                self.trace_addr(inst.operands[2], depth + 1, vis_ptr, vis_addr)
            }
            op::CONVERT_PTR_TO_U if inst.operands.len() >= 3 => {
                self.trace_ptr(inst.operands[2], depth + 1, vis_ptr, vis_addr)
            }
            op::SELECT if inst.operands.len() >= 5 => {
                let mut out = self.trace_addr(inst.operands[3], depth + 1, vis_ptr, vis_addr);
                out.merge(self.trace_addr(inst.operands[4], depth + 1, vis_ptr, vis_addr));
                out
            }
            op::PHI if inst.operands.len() >= 4 => {
                let mut out = TraceResult::default();
                for &[val, _] in inst.operands[2..].as_chunks::<2>().0 {
                    out.merge(self.trace_addr(val, depth + 1, vis_ptr, vis_addr));
                }
                if out.hit_cycle
                    && out.origins.iter().any(|o| matches!(o, BdaPtrOrigin::Header { .. }))
                {
                    out.unresolved = true;
                }
                out
            }
            op::FUNCTION_PARAMETER => {
                if let Some(args) = self.param_call_args.get(&addr_id)
                    && !args.is_empty()
                {
                    let mut out = TraceResult::default();
                    for &arg in args {
                        out.merge(self.trace_addr(arg, depth + 1, vis_ptr, vis_addr));
                    }
                    out
                } else {
                    TraceResult::unresolved()
                }
            }
            op::FUNCTION_CALL if inst.operands.len() >= 3 => {
                if let Some(rets) = self.func_returns.get(&inst.operands[2])
                    && !rets.is_empty()
                {
                    let mut out = TraceResult::default();
                    for &r in rets {
                        out.merge(self.trace_addr(r, depth + 1, vis_ptr, vis_addr));
                    }
                    out
                } else {
                    TraceResult::unresolved()
                }
            }
            op::LOAD if inst.operands.len() >= 3 => {
                let src = inst.operands[2];
                if self
                    .index
                    .value_pointer_info(src)
                    .is_some_and(|(sc, _)| sc == storage::PHYSICAL_STORAGE_BUFFER)
                {
                    let ptr_res = self.trace_ptr(src, depth + 1, vis_ptr, vis_addr);
                    let mut out = TraceResult {
                        origins: BTreeSet::new(),
                        unresolved: ptr_res.unresolved || ptr_res.origins.is_empty(),
                        hit_cycle: ptr_res.hit_cycle,
                    };
                    for origin in ptr_res.origins {
                        match origin {
                            BdaPtrOrigin::Header { is_globals, offset } => {
                                if let Some((slot, true)) = classify_header_field(is_globals, offset) {
                                    out.origins.insert(BdaPtrOrigin::BufferData(slot));
                                } else {
                                    out.unresolved = true;
                                }
                            }
                            BdaPtrOrigin::BufferData(_) => {
                                out.unresolved = true;
                            }
                        }
                    }
                    out
                } else if !self.escaped_locals.contains(&src)
                    && let Some(vals) = self.local_stores.get(&src)
                    && !vals.is_empty()
                {
                    let mut out = TraceResult::default();
                    for &v in vals {
                        out.merge(self.trace_addr(v, depth + 1, vis_ptr, vis_addr));
                    }
                    out
                } else {
                    TraceResult::unresolved()
                }
            }
            op::I_ADD if inst.operands.len() >= 4 => {
                let (a, b) = (inst.operands[2], inst.operands[3]);
                if let Some(c) = self.index.const_u64(b) {
                    let base = self.trace_addr(a, depth + 1, vis_ptr, vis_addr);
                    Self::shift_origins(base, i128::from(c))
                } else if let Some(c) = self.index.const_u64(a) {
                    let base = self.trace_addr(b, depth + 1, vis_ptr, vis_addr);
                    Self::shift_origins(base, i128::from(c))
                } else {
                    let ra = self.trace_addr(a, depth + 1, vis_ptr, vis_addr);
                    let rb = self.trace_addr(b, depth + 1, vis_ptr, vis_addr);
                    let only_data = |r: &TraceResult| {
                        !r.unresolved
                            && !r.origins.is_empty()
                            && r.origins.iter().all(|o| matches!(o, BdaPtrOrigin::BufferData(_)))
                    };
                    if only_data(&ra) && rb.origins.is_empty() {
                        ra
                    } else if only_data(&rb) && ra.origins.is_empty() {
                        rb
                    } else {
                        TraceResult::unresolved()
                    }
                }
            }
            op::I_SUB if inst.operands.len() >= 4 => {
                let (a, b) = (inst.operands[2], inst.operands[3]);
                if let Some(c) = self.index.const_u64(b) {
                    let base = self.trace_addr(a, depth + 1, vis_ptr, vis_addr);
                    Self::shift_origins(base, -i128::from(c))
                } else {
                    let ra = self.trace_addr(a, depth + 1, vis_ptr, vis_addr);
                    let rb = self.trace_addr(b, depth + 1, vis_ptr, vis_addr);
                    if !ra.unresolved
                        && !ra.origins.is_empty()
                        && ra.origins.iter().all(|o| matches!(o, BdaPtrOrigin::BufferData(_)))
                        && rb.origins.is_empty()
                    {
                        ra
                    } else {
                        TraceResult::unresolved()
                    }
                }
            }
            _ => TraceResult::unresolved(),
        };
        vis_addr.remove(&addr_id);
        res
    }
}

fn scan_bda_requirements(index: &ModuleIndex<'_>, stage: HwStage) -> BdaRequirements {
    let mut req = BdaRequirements::default();
    let reachable = index.reachable_functions();
    let scanner = BdaScanner::new(index, stage, &reachable);

    for func in &index.functions {
        if !reachable.contains(&func.id) {
            continue;
        }
        for &inst in index.function_instructions(func) {
            let mut ptrs: [(u32, bool); 2] = [(0, false); 2];
            let count = match inst.opcode {
                op::LOAD if inst.operands.len() >= 3 => {
                    ptrs[0] = (inst.operands[2], false);
                    1
                }
                op::STORE if !inst.operands.is_empty() => {
                    ptrs[0] = (inst.operands[0], true);
                    1
                }
                op::COPY_MEMORY | op::COPY_MEMORY_SIZED if inst.operands.len() >= 2 => {
                    ptrs[0] = (inst.operands[0], true);
                    ptrs[1] = (inst.operands[1], false);
                    2
                }
                op::ATOMIC_STORE | op::ATOMIC_FLAG_CLEAR if !inst.operands.is_empty() => {
                    ptrs[0] = (inst.operands[0], true);
                    1
                }
                opc if (op::is_atomic(opc) || opc == OP_ATOMIC_COMPARE_EXCHANGE_WEAK)
                    && inst.operands.len() >= 3 =>
                {
                    ptrs[0] = (inst.operands[2], opc != op::ATOMIC_LOAD);
                    1
                }
                _ => 0,
            };
            for &(ptr, is_write) in &ptrs[..count] {
                if !index
                    .value_pointer_info(ptr)
                    .is_some_and(|(sc, _)| sc == storage::PHYSICAL_STORAGE_BUFFER)
                {
                    continue;
                }
                let mut vis_ptr = HashSet::new();
                let mut vis_addr = HashSet::new();
                let traced = scanner.trace_ptr(ptr, 0, &mut vis_ptr, &mut vis_addr);
                if traced.unresolved || traced.origins.is_empty() {
                    req.unresolved.push(format!(
                        "word {}: unresolved PhysicalStorageBuffer pointer %{ptr} on opcode {}",
                        inst.word_offset, inst.opcode
                    ));
                    continue;
                }
                for origin in traced.origins {
                    match origin {
                        BdaPtrOrigin::Header { is_globals, offset } => {
                            if is_write {
                                req.unresolved.push(format!(
                                    "word {}: write/atomic to read-only BDA header offset {offset} via %{ptr}",
                                    inst.word_offset
                                ));
                                continue;
                            }
                            match classify_header_field(is_globals, offset) {
                                Some((BdaSlot::Srv(s), _)) => {
                                    req.root_srvs.insert(s);
                                }
                                Some((BdaSlot::Uav(u), _)) => {
                                    req.root_uavs.insert(u);
                                }
                                Some((BdaSlot::BuiltInScratch | BdaSlot::UserData, _)) => {}
                                None => {
                                    req.unresolved.push(format!(
                                        "word {}: PhysicalStorageBuffer header load at unknown offset {offset} via %{ptr}",
                                        inst.word_offset
                                    ));
                                }
                            }
                        }
                        BdaPtrOrigin::BufferData(slot) => match slot {
                            BdaSlot::Srv(s) => {
                                req.root_srvs.insert(s);
                            }
                            BdaSlot::Uav(u) => {
                                req.root_uavs.insert(u);
                            }
                            BdaSlot::BuiltInScratch | BdaSlot::UserData => {}
                        },
                    }
                }
            }
        }
    }
    req
}

struct CheckedReplacementAbi {
    view_map: Option<ViewMap>,
    required_static_samplers: Vec<u32>,
    bda_req: BdaRequirements,
    user_reads: BTreeSet<u32>,
}

fn reflect_replacement_abi(
    index: &ModuleIndex<'_>,
    art: &ReplacementArtifact,
    abi_key: &str,
    abi_violations: &mut u64,
    issues: &mut Vec<Issue>,
) -> CheckedReplacementAbi {
    let mut samplers: BTreeSet<u32> = art.required_static_samplers.iter().copied().collect();
    let view_map = match reflect_view_map(index, art.stage) {
        Ok(vm) => {
            if let Some(set_bindings) = vm.static_sampler_sets.get(&expected_sampler_set(art.stage))
            {
                samplers.extend(set_bindings.iter().copied());
            }
            if vm.push_constant_size.is_some_and(|sz| sz > PUSH_CONSTANTS_SIZE) {
                *abi_violations += 1;
                issues.push(abi_issue(
                    "replacement_push_constant_overflow",
                    Some(abi_key.to_string()),
                    Some(art.title_be),
                    Some(art.stage),
                    format!(
                        "{}: push constant block {:?} exceeds {PUSH_CONSTANTS_SIZE} bytes",
                        art.path.display(),
                        vm.push_constant_size
                    ),
                ));
            }
            Some(vm)
        }
        Err(refl_issues) => {
            for mut ri in refl_issues {
                ri.sub_gate = Some(SUB_GATE_ABI.to_string());
                ri.key = Some(abi_key.to_string());
                ri.title_be = Some(art.title_be);
                ri.stage = Some(art.stage);
                *abi_violations += 1;
                issues.push(ri);
            }
            None
        }
    };
    let bda_req = scan_bda_requirements(index, art.stage);
    for msg in &bda_req.unresolved {
        *abi_violations += 1;
        issues.push(abi_issue(
            "unresolved_bda_pointer",
            Some(abi_key.to_string()),
            Some(art.title_be),
            Some(art.stage),
            format!("{}: {msg}", art.path.display()),
        ));
    }
    let user_reads = user_data_reads(&art.raw_words).unwrap_or_else(|why| {
        *abi_violations += 1;
        issues.push(abi_issue(
            "replacement_user_data_reads_unmodelled",
            Some(abi_key.to_string()),
            Some(art.title_be),
            Some(art.stage),
            format!("{}: {why}", art.path.display()),
        ));
        BTreeSet::new()
    });
    CheckedReplacementAbi {
        view_map,
        required_static_samplers: samplers.into_iter().collect(),
        bda_req,
        user_reads,
    }
}

fn check_static_samplers(abi: &CheckedReplacementAbi, declared: usize, mut emit: impl FnMut(&'static str, String)) {
    let missing: Vec<u32> = abi.required_static_samplers.iter().copied().filter(|&b| (b as usize) >= declared).collect();
    if !missing.is_empty() {
        emit(
            "replacement_missing_static_sampler",
            format!("host declares {declared} static samplers, replacement requires missing bindings {missing:?}"),
        );
    }
}

/// The host interface the engine builds of the title's layout and the `.interface` file before it takes any form, records included, and the replacement against it. Whether there was one to check it against.
fn check_host_interface(
    abi: &CheckedReplacementAbi,
    views: &[ReplacementView],
    iface: &Interface,
    native: &NativeProgram,
    mut emit: impl FnMut(&'static str, String),
) -> bool {
    // Only a standalone file may name the strides; for another one the engine takes them from the module.
    let strides = iface.strides || !iface.is_standalone() && abi.bda_req.root_srvs.contains(&SLOT_STRIDES);
    match build_standalone(&Interface { strides, ..iface.clone() }, native) {
        Ok(host) => {
            check_replacement_against_layout(abi, &host, views, iface, emit);
            true
        }
        Err((code, why)) => {
            emit(code, why);
            false
        }
    }
}

/// A replacement of a program that does not translate, against the host its layout and sidecar make.
fn check_replacement_against_layout(
    abi: &CheckedReplacementAbi,
    host: &HostShader,
    views: &[ReplacementView],
    interface: &Interface,
    mut emit: impl FnMut(&'static str, String),
) {
    let mut host = with_views(host, views);
    match bind_user_data(&host.user_data, Some(interface), &abi.user_reads) {
        Ok(bound) => host.user_data = bound,
        Err(why) => emit("replacement_user_data_unbound", why),
    }
    check_static_samplers(abi, host.static_samplers.len(), &mut emit);
    check_bda_subset(&abi.bda_req, &host, emit);
}

/// A replacement against the translated module. Its user words and root views are no part of this: they are of the slot lists, of which a module for records declares none. The same shader for records is held against its plan by [`records::check`].
fn check_replacement_against_module(
    abi: &CheckedReplacementAbi,
    facts: &ModuleFacts,
    interface: Option<&Interface>,
    mut emit: impl FnMut(&'static str, String),
) {
    let declared = interface.map_or(0, |i| i.samplers.len()).max(facts.static_sampler_count);
    check_static_samplers(abi, declared, &mut emit);
    if let Some(replaced) = &abi.view_map {
        check_view_compatibility_vs_native(replaced, &facts.view_map, emit);
    }
}

fn audit_replacement_validator(
    validated: u64,
    in_process: u64,
    cli_fallback: u64,
    cli_explicit: u64,
    abi_violations: &mut u64,
    issues: &mut Vec<Issue>,
) {
    if cli_fallback > 0 || cli_explicit > 0 || in_process != validated {
        *abi_violations += 1;
        issues.push(abi_issue(
            "replacement_validator_fallback",
            None,
            None,
            None,
            format!(
                "replacement spirv-val ({REPLACEMENT_TARGET_ENV}) audit failed: validated={validated}, in_process={in_process}, cli_fallback={cli_fallback}, cli_explicit={cli_explicit}"
            ),
        ));
    }
}

fn check_bda_subset(
    req: &BdaRequirements,
    host: &HostShader,
    mut emit: impl FnMut(&'static str, String),
) {
    for &srv in &req.root_srvs {
        if !host.root_srvs.contains(&srv) {
            emit(
                "replacement_missing_root_srv",
                format!("remapped replacement reads root SRV t{srv} space1 not declared by host interface"),
            );
        }
    }
    for &uav in &req.root_uavs {
        if !host.root_uavs.contains(&uav) {
            emit(
                "replacement_missing_root_uav",
                format!("remapped replacement accesses root UAV u{uav} space1 not declared by host interface"),
            );
        }
    }
}

fn read_dir_sorted(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let entries = std::fs::read_dir(dir)
        .map_err(|e| format!("directory {} cannot be read: {e}", dir.display()))?;
    let mut paths = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| format!("reading entry in {}: {e}", dir.display()))?;
        paths.push(entry.path());
    }
    paths.sort();
    Ok(paths)
}

pub fn discover_tree_files(root: &Path) -> Result<Vec<PathBuf>, String> {
    let mut visited_dirs: BTreeSet<PathBuf> = BTreeSet::new();
    let mut out = Vec::new();
    let canon_root = std::fs::canonicalize(root)
        .map_err(|e| format!("canonicalize {}: {e}", root.display()))?;
    visited_dirs.insert(canon_root);
    collect_tree_files_rec(root, &mut visited_dirs, &mut out)?;
    Ok(out)
}

fn collect_tree_files_rec(
    dir: &Path,
    visited_dirs: &mut BTreeSet<PathBuf>,
    out: &mut Vec<PathBuf>,
) -> Result<(), String> {
    let paths = read_dir_sorted(dir)?;
    for p in paths {
        let meta = std::fs::symlink_metadata(&p)
            .map_err(|e| format!("inspect {}: {e}", p.display()))?;
        if p.is_dir() {
            let canon = std::fs::canonicalize(&p)
                .map_err(|e| format!("canonicalize {}: {e}", p.display()))?;
            if visited_dirs.insert(canon) {
                collect_tree_files_rec(&p, visited_dirs, out)?;
            }
        } else if p.is_file() || meta.file_type().is_symlink() {
            out.push(p);
        }
    }
    Ok(())
}

fn scan_unexpected_dir_for_retired(dir: &Path, issues: &mut Vec<Issue>) {
    let paths = match discover_tree_files(dir) {
        Ok(paths) => paths,
        Err(err) => {
            issues.push(abi_issue("replacement_dir_unreadable", None, None, None, err));
            return;
        }
    };
    for p in paths {
        if !p.is_file() {
            continue;
        }
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or_default();
        if let Some((title_be, stage)) = check_retired_name(name) {
            issues.push(abi_issue(
                "retired_replacement",
                None,
                title_be,
                stage,
                format!("retired Linux replacement present at {}", p.display()),
            ));
        }
    }
}

fn read_and_remap_spv(
    path: &Path,
    stage: HwStage,
) -> Result<(Vec<u32>, Vec<u32>, Vec<u32>, Option<ViewMap>), (&'static str, String)> {
    let raw_bytes =
        std::fs::read(path).map_err(|e| ("replacement_unreadable", format!("{}: {e}", path.display())))?;
    if raw_bytes.len() < 20 || raw_bytes.len() % 4 != 0 {
        return Err((
            "malformed_replacement_spv",
            format!("{}: invalid SPIR-V byte length {}", path.display(), raw_bytes.len()),
        ));
    }
    let raw_words: Vec<u32> = raw_bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    if raw_words[0] != MAGIC {
        return Err((
            "malformed_replacement_spv",
            format!("{}: invalid SPIR-V magic {:#010x}", path.display(), raw_words[0]),
        ));
    }
    walk(&raw_words).map_err(|e| {
        ("malformed_replacement_spv", format!("{}: raw SPIR-V walk failed: {e}", path.display()))
    })?;
    let remapped = remap_dxc_spirv(&raw_words, stage).map_err(|e| {
        ("replacement_remap_failed", format!("{}: remap_dxc_spirv failed: {e}", path.display()))
    })?;
    let required_static_samplers = scan_required_static_samplers(&remapped, stage);
    let view_map = ModuleIndex::build(&remapped)
        .ok()
        .and_then(|idx| reflect_view_map(&idx, stage).ok());
    Ok((raw_words, remapped, required_static_samplers, view_map))
}

fn cross_check_shader_src_dir(
    src_dir: &Path,
    pinned_map: &BTreeMap<(u64, HwStage), &PinnedReplacement>,
    issues: &mut Vec<Issue>,
) -> Result<(), String> {
    let paths = read_dir_sorted(src_dir)?;
    let mut active_src: BTreeMap<(u64, HwStage), PathBuf> = BTreeMap::new();
    for path in paths {
        if !path.is_file() {
            continue;
        }
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
        if !Path::new(name).extension().is_some_and(|e| e.eq_ignore_ascii_case("hlsl")) {
            continue;
        }
        if check_retired_name(name).is_some() {
            continue;
        }
        let Some((title_be, stage, _, _)) = parse_replacement_filename(name, ".hlsl") else {
            issues.push(abi_issue(
                "malformed_replacement_source_name",
                None,
                None,
                None,
                format!("malformed replacement HLSL filename {}", path.display()),
            ));
            continue;
        };
        if let Some(prev) = active_src.insert((title_be, stage), path.clone()) {
            issues.push(abi_issue(
                "duplicate_replacement_source",
                Some(repl_abi_key(PRIMARY_VARIANT, title_be, stage)),
                Some(title_be),
                Some(stage),
                format!("duplicate HLSL source {} and {}", prev.display(), path.display()),
            ));
        }
    }
    for (&(title_be, stage), path) in &active_src {
        if !pinned_map.contains_key(&(title_be, stage)) {
            issues.push(abi_issue(
                "unpinned_replacement_source",
                Some(repl_abi_key(PRIMARY_VARIANT, title_be, stage)),
                Some(title_be),
                Some(stage),
                format!(
                    "active HLSL source {} ({title_be:016x}, {}) is not pinned in config.replacements",
                    path.display(),
                    stage_name(stage)
                ),
            ));
        }
    }
    for &(title_be, stage) in pinned_map.keys() {
        if !active_src.contains_key(&(title_be, stage)) {
            issues.push(abi_issue(
                "missing_replacement_source",
                Some(repl_abi_key(PRIMARY_VARIANT, title_be, stage)),
                Some(title_be),
                Some(stage),
                format!(
                    "pinned replacement ({title_be:016x}, {}) has no active HLSL source in {}",
                    stage_name(stage),
                    src_dir.display()
                ),
            ));
        }
    }
    Ok(())
}

fn load_variant_dir(
    dir: &Path,
    variant_name: &str,
    primary_map: &BTreeMap<(u64, HwStage), ReplacementArtifact>,
    pinned_by_hash: &BTreeMap<u64, BTreeSet<HwStage>>,
    out_artifacts: &mut Vec<ReplacementArtifact>,
    issues: &mut Vec<Issue>,
) -> Result<Vec<PathBuf>, String> {
    let entries = read_dir_sorted(dir)?;
    let mut subdirs = Vec::new();
    let mut seen_keys: HashSet<(u64, HwStage)> = HashSet::new();
    for path in entries {
        if path.is_dir() {
            subdirs.push(path);
            continue;
        }
        if !path.is_file() {
            continue;
        }
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
        if let Some((title_be, stage)) = check_retired_name(name) {
            issues.push(abi_issue(
                "retired_replacement",
                stage.and_then(|st| title_be.map(|h| repl_abi_key(variant_name, h, st))),
                title_be,
                stage,
                format!("retired Linux replacement present in variant {variant_name:?} at {}", path.display()),
            ));
            continue;
        }
        if name.ends_with(".views") || name.ends_with(".interface") {
            issues.push(abi_issue(
                "orphan_sidecar",
                None,
                None,
                None,
                format!("variant directory {variant_name:?} must not contain sidecar {}", path.display()),
            ));
            continue;
        }
        if !name.ends_with(".spv") {
            issues.push(abi_issue(
                "unexpected_replacement_file",
                None,
                None,
                None,
                format!("unexpected file in variant {variant_name:?}: {}", path.display()),
            ));
            continue;
        }
        let Some((title_be, stage, _, _)) = parse_replacement_filename(name, ".spv") else {
            issues.push(abi_issue(
                "malformed_replacement_filename",
                None,
                None,
                None,
                format!("malformed replacement filename in variant {variant_name:?}: {}", path.display()),
            ));
            continue;
        };
        let key_str = repl_abi_key(variant_name, title_be, stage);
        if !seen_keys.insert((title_be, stage)) {
            issues.push(abi_issue(
                "duplicate_replacement_key",
                Some(key_str),
                Some(title_be),
                Some(stage),
                format!("duplicate replacement key in variant {variant_name:?}: {}", path.display()),
            ));
            continue;
        }
        let Some(primary) = primary_map.get(&(title_be, stage)) else {
            let (code, msg) = if let Some(expected_stages) = pinned_by_hash.get(&title_be) {
                (
                    "wrong_replacement_stage",
                    format!(
                        "variant {variant_name:?} replacement {} has stage {}, expected {:?}",
                        path.display(),
                        stage_name(stage),
                        expected_stages
                    ),
                )
            } else {
                (
                    "orphan_variant_replacement",
                    format!("variant {variant_name:?} replacement {} has no installed primary", path.display()),
                )
            };
            issues.push(abi_issue(code, Some(key_str), Some(title_be), Some(stage), msg));
            continue;
        };
        match read_and_remap_spv(&path, stage) {
            Ok((raw_words, remapped_words, required_static_samplers, view_map)) => {
                out_artifacts.push(ReplacementArtifact {
                    variant: variant_name.to_string(),
                    title_be,
                    stage,
                    path,
                    raw_words,
                    remapped_words,
                    heap: primary.heap,
                    views: primary.views.clone(),
                    interface: primary.interface.clone(),
                    required_static_samplers,
                    view_map,
                    records: Vec::new(),
                });
            }
            Err((code, msg)) => {
                issues.push(abi_issue(code, Some(key_str), Some(title_be), Some(stage), msg));
            }
        }
    }
    Ok(subdirs)
}

pub fn load_inventory(
    replacement_dir: &Path,
    shader_src_dir: Option<&Path>,
    config: &ParityBaselineConfig,
) -> Result<ReplacementInventory, String> {
    if !replacement_dir.is_dir() {
        return Err(format!(
            "replacement directory {} does not exist or is not a directory",
            replacement_dir.display()
        ));
    }
    let variant_specs: BTreeMap<&str, &ReplacementVariantSpec> =
        config.replacements.allowed_variants.iter().map(|spec| (spec.name.as_str(), spec)).collect();

    let mut issues = Vec::new();
    if config.replacements.pinned_active.len() != config.replacements.expected_active_count {
        issues.push(abi_issue(
            "replacement_policy_count_mismatch",
            None,
            None,
            None,
            format!(
                "config.replacements.pinned_active has {} entries, expected {}",
                config.replacements.pinned_active.len(),
                config.replacements.expected_active_count
            ),
        ));
    }

    let mut pinned_map: BTreeMap<(u64, HwStage), &PinnedReplacement> = BTreeMap::new();
    let mut pinned_by_hash: BTreeMap<u64, BTreeSet<HwStage>> = BTreeMap::new();
    for pinned in &config.replacements.pinned_active {
        let hex = format!("{:016x}", pinned.title_be);
        if let Some(st_name) = stage_replace_name(pinned.stage)
            && retired::is_retired(&hex, st_name)
        {
            issues.push(abi_issue(
                "retired_pinned_replacement",
                Some(repl_abi_key(PRIMARY_VARIANT, pinned.title_be, pinned.stage)),
                Some(pinned.title_be),
                Some(pinned.stage),
                format!("pinned active replacement {hex}.{st_name} is in retired.rs"),
            ));
        }
        if pinned_map.insert((pinned.title_be, pinned.stage), pinned).is_some() {
            issues.push(abi_issue(
                "duplicate_pinned_replacement",
                Some(repl_abi_key(PRIMARY_VARIANT, pinned.title_be, pinned.stage)),
                Some(pinned.title_be),
                Some(pinned.stage),
                format!(
                    "duplicate pinned replacement ({:016x}, {}) in config",
                    pinned.title_be,
                    stage_name(pinned.stage)
                ),
            ));
        }
        pinned_by_hash.entry(pinned.title_be).or_default().insert(pinned.stage);
    }

    if let Some(src_dir) = shader_src_dir {
        cross_check_shader_src_dir(src_dir, &pinned_map, &mut issues)?;
    }

    let top_entries = read_dir_sorted(replacement_dir)?;
    let mut spv_paths = Vec::new();
    let mut views_paths = Vec::new();
    let mut iface_paths = Vec::new();
    let mut subdirs = Vec::new();
    for path in top_entries {
        if path.is_dir() {
            subdirs.push(path);
            continue;
        }
        if !path.is_file() {
            continue;
        }
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
        if name.ends_with(".spv") {
            spv_paths.push(path);
        } else if name.ends_with(".views") {
            views_paths.push(path);
        } else if name.ends_with(".interface") {
            iface_paths.push(path);
        } else {
            issues.push(abi_issue(
                "unexpected_replacement_file",
                None,
                None,
                None,
                format!("unexpected file in replacement directory: {}", path.display()),
            ));
        }
    }

    let mut primary_map: BTreeMap<(u64, HwStage), ReplacementArtifact> = BTreeMap::new();
    let mut seen_primary: HashSet<(u64, HwStage)> = HashSet::new();
    for path in spv_paths {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
        if let Some((title_be, stage)) = check_retired_name(name) {
            issues.push(abi_issue(
                "retired_replacement",
                stage.and_then(|st| title_be.map(|h| repl_abi_key(PRIMARY_VARIANT, h, st))),
                title_be,
                stage,
                format!("retired Linux replacement present at {}", path.display()),
            ));
            continue;
        }
        let Some((title_be, stage, _, _)) = parse_replacement_filename(name, ".spv") else {
            issues.push(abi_issue(
                "malformed_replacement_filename",
                None,
                None,
                None,
                format!("malformed replacement filename: {}", path.display()),
            ));
            continue;
        };
        let key_str = repl_abi_key(PRIMARY_VARIANT, title_be, stage);
        if !seen_primary.insert((title_be, stage)) {
            issues.push(abi_issue(
                "duplicate_replacement_key",
                Some(key_str),
                Some(title_be),
                Some(stage),
                format!("duplicate primary replacement key: {}", path.display()),
            ));
            continue;
        }
        if !pinned_map.contains_key(&(title_be, stage)) {
            let (code, msg) = if let Some(expected) = pinned_by_hash.get(&title_be) {
                (
                    "wrong_replacement_stage",
                    format!(
                        "primary replacement {} has stage {}, expected {:?}",
                        path.display(),
                        stage_name(stage),
                        expected
                    ),
                )
            } else {
                (
                    "unknown_replacement",
                    format!("unpinned replacement present in primary dir: {}", path.display()),
                )
            };
            issues.push(abi_issue(code, Some(key_str), Some(title_be), Some(stage), msg));
            continue;
        }
        match read_and_remap_spv(&path, stage) {
            Ok((raw_words, remapped_words, required_static_samplers, view_map)) => {
                primary_map.insert(
                    (title_be, stage),
                    ReplacementArtifact {
                        variant: PRIMARY_VARIANT.to_string(),
                        title_be,
                        stage,
                        path,
                        raw_words,
                        remapped_words,
                        heap: false,
                        views: Vec::new(),
                        interface: None,
                        required_static_samplers,
                        view_map,
                        records: Vec::new(),
                    },
                );
            }
            Err((code, msg)) => {
                issues.push(abi_issue(code, Some(key_str), Some(title_be), Some(stage), msg));
            }
        }
    }

    let mut has_views: HashSet<(u64, HwStage)> = HashSet::new();
    for path in views_paths {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
        if let Some((title_be, stage)) = check_retired_name(name) {
            issues.push(abi_issue(
                "retired_replacement",
                stage.and_then(|st| title_be.map(|h| repl_abi_key(PRIMARY_VARIANT, h, st))),
                title_be,
                stage,
                format!("retired Linux replacement sidecar present at {}", path.display()),
            ));
            continue;
        }
        let Some((title_be, stage, _, _)) = parse_replacement_filename(name, ".views") else {
            issues.push(abi_issue(
                "malformed_sidecar_filename",
                None,
                None,
                None,
                format!("malformed .views sidecar filename: {}", path.display()),
            ));
            continue;
        };
        let key_str = repl_abi_key(PRIMARY_VARIANT, title_be, stage);
        let Some(art) = primary_map.get_mut(&(title_be, stage)) else {
            issues.push(abi_issue(
                "orphan_sidecar",
                Some(key_str),
                Some(title_be),
                Some(stage),
                format!("orphan .views sidecar with no installed primary .spv: {}", path.display()),
            ));
            continue;
        };
        has_views.insert((title_be, stage));
        match std::fs::read_to_string(&path)
            .map_err(|e| format!("unreadable: {e}"))
            .and_then(|t| parse_views_text(&t))
        {
            Ok((views, heap)) => {
                art.views = views;
                art.heap = heap;
            }
            Err(why) => {
                issues.push(abi_issue(
                    "malformed_views_sidecar",
                    Some(key_str),
                    Some(title_be),
                    Some(stage),
                    format!("{}: {why}", path.display()),
                ));
            }
        }
    }

    let mut has_interface: HashSet<(u64, HwStage)> = HashSet::new();
    for path in iface_paths {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
        if let Some((title_be, stage)) = check_retired_name(name) {
            issues.push(abi_issue(
                "retired_replacement",
                stage.and_then(|st| title_be.map(|h| repl_abi_key(PRIMARY_VARIANT, h, st))),
                title_be,
                stage,
                format!("retired Linux replacement sidecar present at {}", path.display()),
            ));
            continue;
        }
        let Some((title_be, stage, _, _)) = parse_replacement_filename(name, ".interface") else {
            issues.push(abi_issue(
                "malformed_sidecar_filename",
                None,
                None,
                None,
                format!("malformed .interface sidecar filename: {}", path.display()),
            ));
            continue;
        };
        let key_str = repl_abi_key(PRIMARY_VARIANT, title_be, stage);
        let Some(art) = primary_map.get_mut(&(title_be, stage)) else {
            issues.push(abi_issue(
                "orphan_sidecar",
                Some(key_str),
                Some(title_be),
                Some(stage),
                format!("orphan .interface sidecar with no installed primary .spv: {}", path.display()),
            ));
            continue;
        };
        has_interface.insert((title_be, stage));
        match read_interface(&path) {
            Ok(iface) => {
                art.interface = Some(iface);
            }
            Err(why) => {
                issues.push(abi_issue(
                    "malformed_interface_sidecar",
                    Some(key_str),
                    Some(title_be),
                    Some(stage),
                    format!("{}: {why}", path.display()),
                ));
            }
        }
    }

    for (&(title_be, stage), pinned) in &pinned_map {
        let key_str = repl_abi_key(PRIMARY_VARIANT, title_be, stage);
        if !primary_map.contains_key(&(title_be, stage)) {
            if !seen_primary.contains(&(title_be, stage)) {
                issues.push(abi_issue(
                    "missing_primary_replacement",
                    Some(key_str),
                    Some(title_be),
                    Some(stage),
                    format!(
                        "missing pinned primary replacement {:016x}.{}.spv in {}",
                        title_be,
                        stage_replace_name(stage).unwrap_or("unknown"),
                        replacement_dir.display()
                    ),
                ));
            }
            continue;
        }
        if pinned.expect_views && !has_views.contains(&(title_be, stage)) {
            issues.push(abi_issue(
                "missing_views_sidecar",
                Some(key_str.clone()),
                Some(title_be),
                Some(stage),
                format!("pinned replacement {:016x} ({}) missing expected .views sidecar", title_be, stage_name(stage)),
            ));
        } else if !pinned.expect_views && has_views.contains(&(title_be, stage)) {
            issues.push(abi_issue(
                "unexpected_views_sidecar",
                Some(key_str.clone()),
                Some(title_be),
                Some(stage),
                format!("pinned replacement {:016x} ({}) has unexpected .views sidecar", title_be, stage_name(stage)),
            ));
        }
        if pinned.expect_interface && !has_interface.contains(&(title_be, stage)) {
            issues.push(abi_issue(
                "missing_interface_sidecar",
                Some(key_str),
                Some(title_be),
                Some(stage),
                format!("pinned replacement {:016x} ({}) missing expected .interface sidecar", title_be, stage_name(stage)),
            ));
        } else if !pinned.expect_interface && has_interface.contains(&(title_be, stage)) {
            issues.push(abi_issue(
                "unexpected_interface_sidecar",
                Some(key_str),
                Some(title_be),
                Some(stage),
                format!("pinned replacement {:016x} ({}) has unexpected .interface sidecar", title_be, stage_name(stage)),
            ));
        }
    }

    records::load(replacement_dir, &mut primary_map, &mut issues)?;
    let mut variant_artifacts = Vec::new();
    for subdir in subdirs {
        let dir_name = subdir.file_name().and_then(|n| n.to_str()).unwrap_or_default();
        if dir_name == records::FOLDER {
            continue;
        }
        let Some(&spec) = variant_specs.get(dir_name) else {
            issues.push(abi_issue(
                "unexpected_variant_dir",
                None,
                None,
                None,
                format!("unexpected variant subdirectory: {}", subdir.display()),
            ));
            scan_unexpected_dir_for_retired(&subdir, &mut issues);
            continue;
        };
        let nested = load_variant_dir(
            &subdir,
            dir_name,
            &primary_map,
            &pinned_by_hash,
            &mut variant_artifacts,
            &mut issues,
        )?;
        for nested_dir in nested {
            let nested_name = nested_dir.file_name().and_then(|n| n.to_str()).unwrap_or_default();
            if nested_name == WIDE_VARIANT_NAME && spec.allow_nested_wide {
                let full_variant = format!("{dir_name}/{WIDE_VARIANT_NAME}");
                let deeper = load_variant_dir(
                    &nested_dir,
                    &full_variant,
                    &primary_map,
                    &pinned_by_hash,
                    &mut variant_artifacts,
                    &mut issues,
                )?;
                for extra in deeper {
                    issues.push(abi_issue(
                        "unexpected_variant_dir",
                        None,
                        None,
                        None,
                        format!("unexpected nested directory: {}", extra.display()),
                    ));
                    scan_unexpected_dir_for_retired(&extra, &mut issues);
                }
            } else {
                issues.push(abi_issue(
                    "unexpected_variant_dir",
                    None,
                    None,
                    None,
                    format!("unexpected nested directory: {}", nested_dir.display()),
                ));
                scan_unexpected_dir_for_retired(&nested_dir, &mut issues);
            }
        }
    }

    let mut artifacts: Vec<ReplacementArtifact> = primary_map.into_values().collect();
    artifacts.extend(variant_artifacts);
    artifacts.sort_by(|a, b| {
        let ord_a = u8::from(a.variant != PRIMARY_VARIANT);
        let ord_b = u8::from(b.variant != PRIMARY_VARIANT);
        ord_a
            .cmp(&ord_b)
            .then_with(|| a.variant.cmp(&b.variant))
            .then_with(|| a.title_be.cmp(&b.title_be))
            .then_with(|| stage_name(a.stage).cmp(stage_name(b.stage)))
    });

    Ok(ReplacementInventory { artifacts, issues })
}

fn parse_native_from_container(bytes: &[u8]) -> Result<NativeProgram, String> {
    let container = Container::parse(bytes).map_err(|e| format!("DXBC parse failed: {e}"))?;
    let dxil = container.part(FourCC::DXIL).ok_or_else(|| "container missing DXIL part".to_string())?;
    let progs = native_programs(dxil.data).map_err(|e| format!("native_programs failed: {e}"))?;
    progs
        .into_iter()
        .find(|p| matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms))
        .ok_or_else(|| "container has no Vs/Ps/Cs/Ms native program".to_string())
}

fn check_view_compatibility_vs_native(
    repl_vm: &ViewMap,
    native_vm: &ViewMap,
    mut emit: impl FnMut(&'static str, String),
) {
    for (&binding, repl_views) in &repl_vm.image_views_by_binding {
        if !is_view_heap_binding(binding) {
            continue;
        }
        let Some(native_views) = native_vm.image_views_by_binding.get(&binding) else {
            continue;
        };
        if native_views.is_empty() {
            continue;
        }
        for rv in repl_views {
            if !native_views.iter().any(|nv| views_compatible(nv, rv, binding, binding)) {
                emit(
                    "replacement_view_incompatible",
                    format!(
                        "set 0 binding {binding}: replacement view {rv:?} is incompatible with native views {native_views:?}"
                    ),
                );
            }
        }
    }
}

fn verify_replacements_with_resolver<F>(
    inventory: &ReplacementInventory,
    config: &ParityBaselineConfig,
    observations: &[Observation],
    corpus_records: &[(ShaderId, &[u8])],
    resolve_native: F,
) -> (SubGateReport, SubGateReport, Vec<Issue>)
where
    F: Fn(ShaderId, &[u8]) -> Result<NativeProgram, String>,
{
    let validator_available = vesuvite_shader::spirv_val::selected_backend_for(REPLACEMENT_TARGET_ENV)
        == vesuvite_shader::spirv_val::Backend::InProcess
        && vesuvite_shader::spirv_val::is_available_for(REPLACEMENT_TARGET_ENV);
    verify_replacements_with_resolver_and_validator(
        inventory,
        config,
        observations,
        corpus_records,
        validator_available,
        resolve_native,
    )
}

fn verify_replacements_with_resolver_and_validator<F>(
    inventory: &ReplacementInventory,
    config: &ParityBaselineConfig,
    observations: &[Observation],
    corpus_records: &[(ShaderId, &[u8])],
    validator_available: bool,
    resolve_native: F,
) -> (SubGateReport, SubGateReport, Vec<Issue>)
where
    F: Fn(ShaderId, &[u8]) -> Result<NativeProgram, String>,
{
    let mut issues: Vec<Issue> = inventory.issues.clone();
    let mut abi_violations = issues.len() as u64;
    let mut cmp_violations = 0u64;

    let mut corpus_by_title: HashMap<u64, (ShaderId, &[u8])> = HashMap::with_capacity(corpus_records.len());
    let mut seen_digests: HashSet<u64> = HashSet::with_capacity(corpus_records.len());
    for &(id, bytes) in corpus_records {
        if let Some((prev, _)) = corpus_by_title.insert(id.title_be, (id, bytes)) {
            abi_violations += 1;
            issues.push(abi_issue(
                "corpus_identity_collision",
                None,
                Some(id.title_be),
                None,
                format!("duplicate corpus title_be {:016x} (digests {:016x} vs {:016x})", id.title_be, prev.digest_le, id.digest_le),
            ));
        }
        if !seen_digests.insert(id.digest_le) {
            abi_violations += 1;
            issues.push(abi_issue(
                "corpus_identity_collision",
                None,
                Some(id.title_be),
                None,
                format!("duplicate corpus digest_le {:016x}", id.digest_le),
            ));
        }
    }

    let mut obs_map: HashMap<(u64, u32), &Observation> = HashMap::with_capacity(observations.len());
    for obs in observations {
        obs_map.insert((obs.key.id.title_be, obs.key.wave), obs);
    }

    let mut waves: Vec<u32> = config.profiles.iter().map(|p| p.host_wave).collect();
    if waves.is_empty() {
        waves.extend_from_slice(&PARITY_WAVES);
    }
    waves.sort_unstable();
    waves.dedup();

    let rt_refusals: BTreeSet<PinnedReplacementKey> =
        config.replacements.rt_refusal_keys().into_iter().collect();
    let validate_spirv = validator_available;
    if !validate_spirv {
        abi_violations += 1;
        issues.push(abi_issue(
            "replacement_validator_unavailable",
            None,
            None,
            None,
            format!(
                "in-process spirv-val backend unavailable for required target {REPLACEMENT_TARGET_ENV}"
            ),
        ));
    }
    for profile in &config.profiles {
        if profile.target_spirv_env != REPLACEMENT_TARGET_ENV {
            abi_violations += 1;
            issues.push(abi_issue(
                "replacement_validator_target_env_mismatch",
                None,
                None,
                None,
                format!(
                    "profile {} declares target_spirv_env {:?}, replacement validation requires {:?}",
                    profile.id, profile.target_spirv_env, REPLACEMENT_TARGET_ENV
                ),
            ));
        }
    }

    let mut abi_counts = Counts6::default();
    let mut cmp_counts = Counts6::default();
    let mut cmp_known_exclusions: Vec<String> = Vec::new();
    let mut cmp_skipped_keys: Vec<String> = Vec::new();
    let mut interfaces_checked = 0u64;
    let mut records_checked = records::Checked::default();
    let mut spirv_validated = 0u64;
    let mut validator_in_process = 0u64;
    let mut validator_cli_fallback = 0u64;
    let mut validator_cli_explicit = 0u64;
    let mut validator_failures = 0u64;

    for art in &inventory.artifacts {
        let abi_key = repl_abi_key(&art.variant, art.title_be, art.stage);
        let pkey = PinnedReplacementKey { title_be: art.title_be, stage: art.stage };
        let is_rt_refusal = rt_refusals.contains(&pkey);
        abi_counts.expected += 1;
        abi_counts.executed += 1;

        let index = match ModuleIndex::build(&art.remapped_words) {
            Ok(idx) => idx,
            Err(err) => {
                abi_counts.faulted += 1;
                abi_violations += 1;
                issues.push(abi_issue(
                    "replacement_malformed_spirv",
                    Some(abi_key),
                    Some(art.title_be),
                    Some(art.stage),
                    format!("{}: remapped SPIR-V invalid: {err}", art.path.display()),
                ));
                for &wave in &waves {
                    let ckey = repl_cmp_key(&art.variant, art.title_be, art.stage, wave);
                    cmp_counts.expected += 1;
                    cmp_counts.skipped += 1;
                    cmp_skipped_keys.push(ckey.clone());
                    if is_rt_refusal {
                        cmp_known_exclusions.push(ckey);
                    } else {
                        cmp_violations += 1;
                        issues.push(cmp_issue(
                            "replacement_abi_fault_blocked_cmp",
                            ckey,
                            art.title_be,
                            corpus_by_title.get(&art.title_be).map(|(id, _)| id.digest_le),
                            wave,
                            art.stage,
                            format!("{}: skipped native comparison due to remapped SPIR-V fault", art.path.display()),
                        ));
                    }
                }
                continue;
            }
        };

        abi_counts.compared += 1;

        if validate_spirv {
            spirv_validated += 1;
            let (val_res, val_delta) = {
                let _val_guard =
                    crate::run::PARITY_EXEC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
                let before = vesuvite_shader::spirv_val::stats_snapshot();
                let res = vesuvite_shader::spirv_val::validate_words(
                    &art.remapped_words,
                    REPLACEMENT_TARGET_ENV,
                );
                let delta = vesuvite_shader::spirv_val::stats_snapshot().delta_since(before);
                (res, delta)
            };
            validator_in_process += val_delta.in_process;
            validator_cli_fallback += val_delta.cli_fallback;
            validator_cli_explicit += val_delta.cli_explicit;
            if let Err(err) = val_res {
                validator_failures += 1;
                abi_violations += 1;
                issues.push(abi_issue(
                    "replacement_spirv_invalid",
                    Some(abi_key.clone()),
                    Some(art.title_be),
                    Some(art.stage),
                    format!(
                        "{}: spirv-val ({REPLACEMENT_TARGET_ENV}) failed: {err}",
                        art.path.display()
                    ),
                ));
            }
        }

        let checked_abi = reflect_replacement_abi(
            &index,
            art,
            &abi_key,
            &mut abi_violations,
            &mut issues,
        );

        for profile in &config.profiles {
            if let Err((code, why)) = check_formatless_caps(&art.remapped_words, profile) {
                abi_violations += 1;
                issues.push(abi_issue(
                    code,
                    Some(abi_key.clone()),
                    Some(art.title_be),
                    Some(art.stage),
                    format!("{}: profile {}: {why}", art.path.display(), profile.id),
                ));
            }
        }

        let corpus_entry = corpus_by_title.get(&art.title_be).copied();
        let native_prog = match corpus_entry {
            Some((id, bytes)) => match resolve_native(id, bytes) {
                Ok(nat) => {
                    if nat.stage != art.stage {
                        abi_violations += 1;
                        issues.push(abi_issue(
                            "replacement_stage_mismatch",
                            Some(abi_key.clone()),
                            Some(art.title_be),
                            Some(art.stage),
                            format!(
                                "{}: replacement stage {} disagrees with corpus native stage {}",
                                art.path.display(),
                                stage_name(art.stage),
                                stage_name(nat.stage)
                            ),
                        ));
                    }
                    Some(nat)
                }
                Err(why) => {
                    abi_violations += 1;
                    issues.push(abi_issue(
                        "replacement_corpus_decode_failed",
                        Some(abi_key.clone()),
                        Some(art.title_be),
                        Some(art.stage),
                        format!("{}: corpus decode failed: {why}", art.path.display()),
                    ));
                    None
                }
            },
            None => {
                abi_violations += 1;
                issues.push(abi_issue(
                    "replacement_missing_from_corpus",
                    Some(abi_key.clone()),
                    Some(art.title_be),
                    Some(art.stage),
                    format!("{}: title_be {:016x} not found in corpus", art.path.display(), art.title_be),
                ));
                None
            }
        };

        records::check(art, native_prog.as_ref(), &mut records_checked, |code, why| {
            abi_violations += 1;
            issues.push(abi_issue(code, Some(abi_key.clone()), Some(art.title_be), Some(art.stage), why));
        });

        if is_rt_refusal {
            let Some(iface) = art.interface.as_ref() else {
                abi_violations += 1;
                issues.push(abi_issue(
                    "rt_replacement_missing_interface",
                    Some(abi_key.clone()),
                    Some(art.title_be),
                    Some(art.stage),
                    format!("{}: pinned RT refusal key lacks an .interface", art.path.display()),
                ));
                for &wave in &waves {
                    let ckey = repl_cmp_key(&art.variant, art.title_be, art.stage, wave);
                    cmp_counts.expected += 1;
                    cmp_counts.skipped += 1;
                    cmp_known_exclusions.push(ckey.clone());
                    cmp_skipped_keys.push(ckey);
                }
                continue;
            };
            if let Some(nat) = &native_prog {
                let checked = check_host_interface(&checked_abi, &art.views, iface, nat, |code, msg| {
                    abi_violations += 1;
                    issues.push(abi_issue(
                        code,
                        Some(abi_key.clone()),
                        Some(art.title_be),
                        Some(art.stage),
                        format!("{}: {msg}", art.path.display()),
                    ));
                });
                interfaces_checked += u64::from(checked);
            }
            for &wave in &waves {
                let ckey = repl_cmp_key(&art.variant, art.title_be, art.stage, wave);
                cmp_counts.expected += 1;
                cmp_counts.skipped += 1;
                cmp_known_exclusions.push(ckey.clone());
                cmp_skipped_keys.push(ckey.clone());
                if let Some(obs) = obs_map.get(&(art.title_be, wave))
                    && matches!(obs.outcome, Outcome::Emitted(_))
                {
                    cmp_violations += 1;
                    issues.push(cmp_issue(
                        "stale_rt_refusal_exclusion",
                        ckey,
                        art.title_be,
                        Some(obs.key.id.digest_le),
                        wave,
                        art.stage,
                        format!(
                            "pinned RT refusal key {:016x} unexpectedly translated on wave {wave}",
                            art.title_be
                        ),
                    ));
                }
            }
            continue;
        }

        for &wave in &waves {
            let ckey = repl_cmp_key(&art.variant, art.title_be, art.stage, wave);
            cmp_counts.expected += 1;
            let Some(obs) = obs_map.get(&(art.title_be, wave)) else {
                cmp_counts.skipped += 1;
                cmp_skipped_keys.push(ckey.clone());
                cmp_violations += 1;
                issues.push(cmp_issue(
                    "replacement_native_unavailable",
                    ckey,
                    art.title_be,
                    corpus_entry.map(|(id, _)| id.digest_le),
                    wave,
                    art.stage,
                    format!("no native observation for replacement {:016x} on wave {wave}", art.title_be),
                ));
                continue;
            };
            let Outcome::Emitted(ref facts) = obs.outcome else {
                cmp_counts.skipped += 1;
                cmp_skipped_keys.push(ckey.clone());
                cmp_violations += 1;
                issues.push(cmp_issue(
                    "replacement_native_unavailable",
                    ckey,
                    art.title_be,
                    Some(obs.key.id.digest_le),
                    wave,
                    art.stage,
                    format!(
                        "native translation unavailable for replacement {:016x} on wave {wave}",
                        art.title_be
                    ),
                ));
                continue;
            };
            cmp_counts.executed += 1;
            cmp_counts.compared += 1;

            if facts.stage != art.stage {
                cmp_violations += 1;
                issues.push(cmp_issue(
                    "replacement_stage_mismatch",
                    ckey.clone(),
                    art.title_be,
                    Some(obs.key.id.digest_le),
                    wave,
                    art.stage,
                    format!(
                        "replacement stage {} disagrees with translated stage {}",
                        stage_name(art.stage),
                        stage_name(facts.stage)
                    ),
                ));
            }
            check_replacement_against_module(
                &checked_abi,
                facts,
                art.interface.as_ref(),
                |code, msg| {
                    cmp_violations += 1;
                    issues.push(cmp_issue(
                        code,
                        ckey.clone(),
                        art.title_be,
                        Some(obs.key.id.digest_le),
                        wave,
                        art.stage,
                        msg,
                    ));
                },
            );
        }
    }

    if validate_spirv {
        audit_replacement_validator(
            spirv_validated,
            validator_in_process,
            validator_cli_fallback,
            validator_cli_explicit,
            &mut abi_violations,
            &mut issues,
        );
    }

    cmp_known_exclusions.sort();
    cmp_skipped_keys.sort();

    let mut abi_metrics = BTreeMap::new();
    abi_metrics.insert("artifacts_checked".into(), serde_json::json!(inventory.artifacts.len()));
    abi_metrics.insert("rt_interfaces_checked".into(), serde_json::json!(interfaces_checked));
    abi_metrics.insert("records_programs_checked".into(), serde_json::json!(records_checked.programs));
    abi_metrics.insert("records_modules_checked".into(), serde_json::json!(records_checked.modules));
    let only_with_position_fetch: Vec<String> = records_checked.only_with_position_fetch.iter().map(|hash| format!("{hash:016x}")).collect();
    abi_metrics.insert("records_only_with_position_fetch".into(), serde_json::json!(only_with_position_fetch));
    abi_metrics.insert("validator_available".into(), serde_json::json!(validate_spirv));
    abi_metrics.insert("spirv_validated".into(), serde_json::json!(spirv_validated));
    abi_metrics.insert("validator_in_process".into(), serde_json::json!(validator_in_process));
    abi_metrics.insert("validator_cli_fallback".into(), serde_json::json!(validator_cli_fallback));
    abi_metrics.insert("validator_failures".into(), serde_json::json!(validator_failures));

    let abi_status = if abi_counts.balanced()
        && abi_counts.faulted == 0
        && abi_counts.refused == 0
        && abi_counts.skipped == 0
        && abi_violations == 0
    {
        GateStatus::Pass
    } else {
        GateStatus::Fail
    };

    let abi_report = SubGateReport {
        name: SUB_GATE_ABI.to_string(),
        status: abi_status,
        counts: abi_counts,
        violations: abi_violations,
        known_refused: 0,
        known_exclusions: Vec::new(),
        skipped_keys: Vec::new(),
        metrics: abi_metrics,
    };

    let skipped_set: BTreeSet<&str> = cmp_skipped_keys.iter().map(String::as_str).collect();
    let excl_set: BTreeSet<&str> = cmp_known_exclusions.iter().map(String::as_str).collect();
    let cmp_status = if cmp_counts.balanced()
        && cmp_counts.faulted == 0
        && cmp_counts.refused == 0
        && cmp_violations == 0
        && skipped_set == excl_set
    {
        GateStatus::Pass
    } else {
        GateStatus::Fail
    };

    let mut cmp_metrics = BTreeMap::new();
    cmp_metrics.insert("waves".into(), serde_json::json!(waves));
    cmp_metrics.insert("pinned_rt_exclusions".into(), serde_json::json!(cmp_known_exclusions.len()));
    cmp_metrics.insert("list_words_not_compared".into(), serde_json::json!(cmp_counts.compared));

    let cmp_report = SubGateReport {
        name: SUB_GATE_VS_NATIVE.to_string(),
        status: cmp_status,
        counts: cmp_counts,
        violations: cmp_violations,
        known_refused: 0,
        known_exclusions: cmp_known_exclusions,
        skipped_keys: cmp_skipped_keys,
        metrics: cmp_metrics,
    };

    (abi_report, cmp_report, issues)
}

pub fn verify_replacements(
    inventory: &ReplacementInventory,
    config: &ParityBaselineConfig,
    observations: &[Observation],
    corpus_records: &[(ShaderId, &[u8])],
) -> (SubGateReport, SubGateReport, Vec<Issue>) {
    verify_replacements_with_resolver(
        inventory,
        config,
        observations,
        corpus_records,
        |_id, bytes| parse_native_from_container(bytes),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parity::{
        CorpusExpectation, ModuleFacts, ModuleKey, NumericClass, RefusalInfo, ReplacementPolicy,
        SubgroupOps, ViewTuple,
    };
    use crate::scan::Counts;
    use crate::spirv::MAX_VERSION;
    use vesuvite_shader::emit_spirv::types::{
        BIND_SAMPLED_IMAGE, BIND_STORAGE_IMAGE, dim, exec_mode, exec_model, img_fmt,
    };
    use vesuvite_shader::emit::USER_GROUP_BASE;
    use vesuvite_shader::emit_spirv::{FormBase, LocalWaves, SpirvForm};
    use vesuvite_shader::native::{ComputeIo, RootParam, StageIo, UsedResource};
    use std::sync::atomic::{AtomicU64, Ordering};

    fn standalone_iface() -> Interface {
        Interface { standalone: true, ..Interface::default() }
    }

    pub(super) fn temp_dir(tag: &str) -> PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("vesuvite-cg-repl-{tag}-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        dir
    }

    fn inst(opcode: u16, operands: &[u32]) -> Vec<u32> {
        let mut out = Vec::with_capacity(1 + operands.len());
        out.push((((1 + operands.len()) as u32) << 16) | u32::from(opcode));
        out.extend_from_slice(operands);
        out
    }

    fn encode_str(s: &str) -> Vec<u32> {
        let bytes = s.as_bytes();
        let mut words = vec![0u32; (bytes.len() + 1).div_ceil(4)];
        for (i, &b) in bytes.iter().enumerate() {
            words[i / 4] |= u32::from(b) << ((i % 4) * 8);
        }
        words
    }

    /// A compute shader for records that reads `words` of push data.
    pub(super) fn push_module(words: &[u32]) -> Vec<u32> {
        let mut ep = vec![exec_model::GL_COMPUTE, 10];
        ep.extend(encode_str("main"));
        let mut insts = vec![
            inst(op::CAPABILITY, &[cap::SHADER]),
            inst(op::MEMORY_MODEL, &[0, 1]),
            inst(op::ENTRY_POINT, &ep),
            inst(op::EXECUTION_MODE, &[10, exec_mode::LOCAL_SIZE, 64, 1, 1]),
            inst(op::DECORATE, &[7, dec::BLOCK]),
            inst(op::MEMBER_DECORATE, &[7, 0, dec::OFFSET, 0]),
            inst(op::DECORATE, &[6, dec::ARRAY_STRIDE, 4]),
            inst(op::TYPE_VOID, &[1]),
            inst(op::TYPE_FUNCTION, &[2, 1]),
            inst(op::TYPE_INT, &[4, 32, 0]),
            inst(op::CONSTANT, &[4, 5, 64]),
            inst(op::TYPE_ARRAY, &[6, 4, 5]),
            inst(op::TYPE_STRUCT, &[7, 6]),
            inst(op::TYPE_POINTER, &[8, storage::PUSH_CONSTANT, 7]),
            inst(op::TYPE_POINTER, &[9, storage::PUSH_CONSTANT, 4]),
            inst(op::CONSTANT, &[4, 11, 0]),
            inst(op::VARIABLE, &[8, 20, storage::PUSH_CONSTANT]),
        ];
        let mut body = vec![inst(op::FUNCTION, &[1, 10, 0, 2]), inst(op::LABEL, &[40])];
        for (at, &word) in (100u32..).step_by(3).zip(words) {
            insts.push(inst(op::CONSTANT, &[4, at, word]));
            body.extend([inst(op::ACCESS_CHAIN, &[9, at + 1, 20, 11, at]), inst(op::LOAD, &[4, at + 2, at + 1])]);
        }
        body.extend([inst(op::RETURN, &[]), inst(op::FUNCTION_END, &[])]);
        let mut out = vec![MAGIC, MAX_VERSION, 0, 100 + 3 * words.len() as u32, 0];
        out.extend(insts.into_iter().chain(body).flatten());
        out
    }

    /// Made-up modules stand on no list of proven ones.
    pub(super) fn as_proven(inv: &mut ReplacementInventory) {
        inv.artifacts.iter_mut().flat_map(|art| &mut art.records).for_each(|module| module.proven = true);
    }

    /// The form for records of the program `hash`: `words`, and a plan that names what `lines` say.
    pub(super) fn write_records(dir: &Path, hash: u64, words: &[u32], lines: &str) {
        let dir = dir.join(records::FOLDER);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let module = words_to_bytes(words);
        let head = format!("module {:016x}\nside Compute\npersistent none\nleft-in-memory 0\nfar-root-reads 0\n", records_decl::fnv1(&module));
        std::fs::write(dir.join(format!("{hash:016x}.compute.spv")), &module).expect("module");
        std::fs::write(dir.join(format!("{hash:016x}.compute.plan")), format!("{head}{lines}")).expect("plan");
    }

    fn words_to_bytes(words: &[u32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(words.len() * 4);
        for &w in words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }

    fn minimal_dxc_compute_spv(
        with_static_sampler: bool,
        with_formatless_read: bool,
        with_rtas0: bool,
        img_scalar: Option<u32>,
    ) -> Vec<u32> {
        let mut ep = vec![exec_model::GL_COMPUTE, 10];
        ep.extend(encode_str("main"));
        if img_scalar.is_some() {
            ep.push(32);
        }
        let mut insts = vec![inst(op::CAPABILITY, &[cap::SHADER])];
        if with_formatless_read {
            insts.push(inst(op::CAPABILITY, &[cap::STORAGE_IMAGE_READ_WITHOUT_FORMAT]));
        }
        if img_scalar.is_some() {
            insts.push(inst(op::CAPABILITY, &[cap::RUNTIME_DESCRIPTOR_ARRAY]));
        }
        if with_rtas0 {
            insts.push(inst(op::CAPABILITY, &[cap::RAY_QUERY_KHR]));
            insts.push(inst(op::EXTENSION, &encode_str("SPV_KHR_ray_query")));
        }
        insts.push(inst(op::MEMORY_MODEL, &[0, 1]));
        insts.push(inst(op::ENTRY_POINT, &ep));
        insts.push(inst(op::EXECUTION_MODE, &[10, exec_mode::LOCAL_SIZE, 64, 1, 1]));
        if with_static_sampler {
            insts.push(inst(op::DECORATE, &[30, dec::DESCRIPTOR_SET, 0]));
            insts.push(inst(op::DECORATE, &[30, dec::BINDING, 200]));
        }
        if with_rtas0 {
            insts.push(inst(op::DECORATE, &[31, dec::DESCRIPTOR_SET, 1]));
            insts.push(inst(op::DECORATE, &[31, dec::BINDING, 248]));
        }
        if img_scalar.is_some() {
            insts.push(inst(op::DECORATE, &[32, dec::DESCRIPTOR_SET, 0]));
            insts.push(inst(op::DECORATE, &[32, dec::BINDING, 0]));
        }
        insts.extend([
            inst(op::TYPE_VOID, &[1]),
            inst(op::TYPE_FUNCTION, &[2, 1]),
            inst(op::TYPE_FLOAT, &[3, 32]),
            inst(op::TYPE_INT, &[4, 32, 0]),
            inst(op::TYPE_VECTOR, &[5, 3, 4]),
            inst(op::TYPE_VECTOR, &[6, 4, 2]),
            inst(op::CONSTANT, &[4, 7, 999_999]),
            inst(op::CONSTANT, &[4, 8, 0]),
            inst(op::CONSTANT_NULL, &[6, 9]),
        ]);
        if with_static_sampler {
            insts.extend([
                inst(op::TYPE_SAMPLER, &[20]),
                inst(op::TYPE_POINTER, &[21, storage::UNIFORM_CONSTANT, 20]),
                inst(op::VARIABLE, &[21, 30, storage::UNIFORM_CONSTANT]),
            ]);
        }
        if with_rtas0 {
            insts.extend([
                inst(op::TYPE_ACCELERATION_STRUCTURE_KHR, &[22]),
                inst(op::TYPE_POINTER, &[23, storage::UNIFORM_CONSTANT, 22]),
                inst(op::VARIABLE, &[23, 31, storage::UNIFORM_CONSTANT]),
            ]);
        }
        if let Some(sc_id) = img_scalar {
            let vec_ty = if sc_id == 3 { 5 } else { 29 };
            if sc_id != 3 {
                insts.push(inst(op::TYPE_VECTOR, &[29, sc_id, 4]));
            }
            insts.extend([
                inst(op::TYPE_IMAGE, &[24, sc_id, dim::DIM_2D, 0, 0, 0, 1, img_fmt::UNKNOWN]),
                inst(op::TYPE_RUNTIME_ARRAY, &[25, 24]),
                inst(op::TYPE_POINTER, &[26, storage::UNIFORM_CONSTANT, 25]),
                inst(op::TYPE_POINTER, &[27, storage::UNIFORM_CONSTANT, 24]),
                inst(op::VARIABLE, &[26, 32, storage::UNIFORM_CONSTANT]),
            ]);
            insts.extend([
                inst(op::FUNCTION, &[1, 10, 0, 2]),
                inst(op::LABEL, &[40]),
                inst(op::ACCESS_CHAIN, &[27, 41, 32, 8]),
                inst(op::LOAD, &[24, 42, 41]),
                inst(op::IMAGE_FETCH, &[vec_ty, 43, 42, 9]),
                inst(op::RETURN, &[]),
                inst(op::FUNCTION_END, &[]),
            ]);
        } else {
            insts.extend([
                inst(op::FUNCTION, &[1, 10, 0, 2]),
                inst(op::LABEL, &[40]),
                inst(op::RETURN, &[]),
                inst(op::FUNCTION_END, &[]),
            ]);
        }
        let mut words = vec![MAGIC, MAX_VERSION, 0, 64, 0];
        for i in insts {
            words.extend_from_slice(&i);
        }
        words
    }

    fn base_profile(wave: u32, formatless_read: bool) -> FeatureProfile {
        FeatureProfile {
            id: format!("linux-w{wave}-v1"),
            kind: "static_offline_profile".into(),
            host_wave: wave,
            target_spirv_env: "vulkan1.3".into(),
            geometry_shader: true,
            tessellation_point_size: false,
            geometry_point_size: false,
            shader_int64: true,
            shader_int16: true,
            shader_int8: true,
            shader_float16: true,
            shader_float64: false,
            shader_image_gather_extended: true,
            shader_storage_image_multisample: true,
            shader_uniform_buffer_array_dynamic_indexing: false,
            shader_sampled_image_array_dynamic_indexing: true,
            shader_storage_buffer_array_dynamic_indexing: true,
            shader_storage_image_array_dynamic_indexing: true,
            shader_clip_distance: true,
            shader_cull_distance: true,
            image_cube_array: true,
            sample_rate_shading: true,
            shader_resource_min_lod: true,
            shader_storage_image_extended_formats: true,
            interpolation_function: true,
            storage_buffer_16bit: true,
            uniform_and_storage_buffer_16bit: true,
            storage_buffer_8bit: true,
            uniform_and_storage_buffer_8bit: true,
            multi_viewport: true,
            shader_output_layer: true,
            shader_output_viewport_index: true,
            shader_draw_parameters: true,
            shader_signed_zero_inf_nan_preserve_float32: true,
            shader_rounding_mode_rte_float32: true,
            shader_buffer_int64_atomics: true,
            shader_shared_int64_atomics: true,
            shader_image_int64_atomics: true,
            storage_image_read_without_format: formatless_read,
            storage_image_write_without_format: true,
            subgroup_stages: vec![HwStage::Vs, HwStage::Ps, HwStage::Ms, HwStage::Cs],
            subgroup_ops: SubgroupOps {
                basic: true,
                vote: true,
                arithmetic: true,
                ballot: true,
                shuffle: true,
                shuffle_relative: true,
                quad: true,
                clustered: true,
            },
            subgroup_size_control: true,
            compute_full_subgroups: true,
            min_subgroup_size: 32,
            max_subgroup_size: 64,
            max_compute_workgroup_subgroups: 32,
            required_subgroup_size_stages: vec![HwStage::Ps, HwStage::Ms, HwStage::Cs],
            descriptor_indexing: true,
            runtime_descriptor_array: true,
            shader_uniform_texel_buffer_array_dynamic_indexing: true,
            shader_storage_texel_buffer_array_dynamic_indexing: true,
            shader_uniform_buffer_array_non_uniform_indexing: false,
            shader_sampled_image_array_non_uniform_indexing: true,
            shader_storage_buffer_array_non_uniform_indexing: true,
            shader_storage_image_array_non_uniform_indexing: true,
            shader_uniform_texel_buffer_array_non_uniform_indexing: true,
            shader_storage_texel_buffer_array_non_uniform_indexing: true,
            vulkan_memory_model: true,
            vulkan_memory_model_device_scope: true,
            buffer_device_address: true,
            maintenance4: true,
            ray_query: true,
            mesh_shader: true,
            fragment_shader_barycentric: true,
            fragment_shader_pixel_interlock: true,
            fragment_shader_sample_interlock: false,
            shader_demote_to_helper_invocation: true,
            shader_stencil_export: false,
            shader_maximal_reconvergence: true,
            shader_quad_control: true,
            shader_subgroup_uniform_control_flow: false,
            compute_derivative_group_quads: true,
            compute_derivative_group_linear: true,
        }
    }

    fn base_config(pinned: Vec<PinnedReplacement>, formatless_read: bool) -> ParityBaselineConfig {
        ParityBaselineConfig {
            schema: crate::parity::PARITY_BASELINE_SCHEMA_VERSION.into(),
            corpus: CorpusExpectation {
                sha256: "0".repeat(64),
                byte_len: 0,
                unique_shaders: pinned.len() as u64,
                stage_counts: BTreeMap::new(),
                console_wave32: 0,
                console_wave64: pinned.len() as u64,
            },
            profiles: vec![base_profile(32, formatless_read), base_profile(64, formatless_read)],
            replacements: ReplacementPolicy {
                expected_active_count: pinned.len(),
                allowed_variants: vec![
                    ReplacementVariantSpec {
                        name: WIDE_VARIANT_NAME.into(),
                        allow_nested_wide: false,
                    },
                    ReplacementVariantSpec {
                        name: "nvidia-od".into(),
                        allow_nested_wide: true,
                    },
                ],
                pinned_active: pinned,
            },
        }
    }

    pub(super) fn root_param(user_data: u8, sgprs: u32, root: RootType, slot: u8) -> RootParam {
        RootParam { root, table_offset_dwords: 0, sgprs, base_register: 0, user_data, slot }
    }

    pub(super) fn clean_cs_native(layout: Vec<RootParam>, used: Vec<UsedResource>, user_sgprs: u32) -> NativeProgram {
        NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 8,
            layout,
            used,
            io: StageIo::Cs(ComputeIo {
                threads: [64, 1, 1],
                rsrc2: (user_sgprs & 0x1f) << 1,
            }),
            code: Vec::new(),
        }
    }

    #[test]
    fn load_inventory_rejects_retired_primary_and_nested_variants_with_exact_paths() {
        let dir = temp_dir("retired");
        let active_hash = 0x0273_7aba_304c_298au64;
        let retired_primary = "136986812880cead";
        let retired_nested = "191ecaed66eea3b1";
        let spv = words_to_bytes(&minimal_dxc_compute_spv(false, false, false, None));
        std::fs::write(dir.join(format!("{active_hash:016x}.compute.spv")), &spv).unwrap();
        let p_ret = dir.join(format!("{retired_primary}.compute.spv"));
        std::fs::write(&p_ret, &spv).unwrap();
        let nested_dir = dir.join("nvidia-od").join(WIDE_VARIANT_NAME);
        std::fs::create_dir_all(&nested_dir).unwrap();
        let n_ret = nested_dir.join(format!("{retired_nested}.compute.spv"));
        std::fs::write(&n_ret, &spv).unwrap();

        let cfg = base_config(
            vec![PinnedReplacement {
                title_be: active_hash,
                stage: HwStage::Cs,
                expect_views: false,
                expect_interface: false,
                is_rt_refusal: false,
            }],
            true,
        );
        let inv = load_inventory(&dir, None, &cfg).expect("readable dir");
        let _ = std::fs::remove_dir_all(&dir);
        let retired_msgs: Vec<&str> = inv
            .issues
            .iter()
            .filter(|i| i.code == "retired_replacement")
            .map(|i| i.message.as_str())
            .collect();
        assert_eq!(retired_msgs.len(), 2, "issues: {:?}", inv.issues);
        assert!(retired_msgs.iter().any(|m| m.contains(&p_ret.display().to_string())));
        assert!(retired_msgs.iter().any(|m| m.contains(&n_ret.display().to_string())));
    }

    #[test]
    fn load_inventory_rejects_orphan_sidecar_orphan_variant_and_src_dir_drift() {
        let dir = temp_dir("orphans");
        let src_dir = temp_dir("src-drift");
        let active_hash = 0x0273_7aba_304c_298au64;
        let orphan_hash = 0xdead_beef_cafe_babeu64;
        let spv = words_to_bytes(&minimal_dxc_compute_spv(false, false, false, None));

        std::fs::write(dir.join(format!("{active_hash:016x}.compute.spv")), &spv).unwrap();
        std::fs::write(dir.join(format!("{orphan_hash:016x}.compute.views")), "0 1 24\n").unwrap();
        let wide_dir = dir.join(WIDE_VARIANT_NAME);
        std::fs::create_dir_all(&wide_dir).unwrap();
        std::fs::write(wide_dir.join(format!("{orphan_hash:016x}.compute.spv")), &spv).unwrap();

        std::fs::write(src_dir.join(format!("{active_hash:016x}.compute.hlsl")), "// active\n").unwrap();
        std::fs::write(src_dir.join("136986812880cead.compute.hlsl"), "// retired, ignored\n").unwrap();
        std::fs::write(src_dir.join(format!("{orphan_hash:016x}.compute.hlsl")), "// unpinned\n").unwrap();

        let cfg = base_config(
            vec![PinnedReplacement {
                title_be: active_hash,
                stage: HwStage::Cs,
                expect_views: false,
                expect_interface: false,
                is_rt_refusal: false,
            }],
            true,
        );
        let inv = load_inventory(&dir, Some(&src_dir), &cfg).expect("readable");
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&src_dir);
        assert!(inv.issues.iter().any(|i| i.code == "orphan_sidecar"));
        assert!(inv.issues.iter().any(|i| i.code == "orphan_variant_replacement"));
        assert!(inv.issues.iter().any(|i| i.code == "unpinned_replacement_source"));
    }

    #[test]
    fn standalone_rt_abi_passes_and_records_exact_pinned_rt_refusal_exclusion() {
        let dir = temp_dir("rt-pass");
        let rt_hash = 0x002e_93a6_cc2a_a355u64;
        let spv = words_to_bytes(&minimal_dxc_compute_spv(true, false, true, None));
        std::fs::write(dir.join(format!("{rt_hash:016x}.compute.spv")), &spv).unwrap();
        std::fs::write(dir.join(format!("{rt_hash:016x}.compute.views")), "0 1 24\nheap\n").unwrap();
        std::fs::write(
            dir.join(format!("{rt_hash:016x}.compute.interface")),
            "standalone\nuser 7 group-base\nstrides\nsampler 0 00000000 00c00000 18500000 00000000\n",
        )
        .unwrap();

        write_records(&dir, rt_hash, &push_module(&[6]), "root 0 Table 1 4\nroot 1 Table 1 5\nword 1 3 Slot 0 6\n");
        let cfg = base_config(
            vec![PinnedReplacement {
                title_be: rt_hash,
                stage: HwStage::Cs,
                expect_views: true,
                expect_interface: true,
                is_rt_refusal: true,
            }],
            true,
        );
        let mut inv = load_inventory(&dir, None, &cfg).expect("load");
        as_proven(&mut inv);
        let _ = std::fs::remove_dir_all(&dir);
        assert!(inv.issues.is_empty(), "load issues: {:?}", inv.issues);
        assert_eq!(inv.artifacts.len(), 1);

        let sid = ShaderId { title_be: rt_hash, digest_le: 0xaaaa_bbbb_cccc_dddd };
        let obs = vec![
            Observation {
                key: ModuleKey { id: sid, wave: 32 },
                stage: Some(HwStage::Cs),
                outcome: Outcome::Refused(RefusalInfo {
                    profile_id: "linux-w32-v1".into(),
                    variant: "Unsupported".into(),
                    reason: "rt".into(),
                    offset: 0,
                }),
                descriptor_issues: Vec::new(),
                feature_issues: Vec::new(),
            },
            Observation {
                key: ModuleKey { id: sid, wave: 64 },
                stage: Some(HwStage::Cs),
                outcome: Outcome::Refused(RefusalInfo {
                    profile_id: "linux-w64-v1".into(),
                    variant: "Unsupported".into(),
                    reason: "rt".into(),
                    offset: 0,
                }),
                descriptor_issues: Vec::new(),
                feature_issues: Vec::new(),
            },
        ];
        let native = clean_cs_native(
            vec![
                root_param(4, 1, RootType::Table, 0),
                root_param(5, 1, RootType::Table, 1),
            ],
            vec![UsedResource {
                kind: ResourceType::Srv,
                root: RootType::Table,
                slot: 0,
                user_data: 4,
                table_offset_dwords: 0,
                lower_bound: 0,
                dwords: 8,
                stride: 0,
            }],
            8,
        );
        let (abi, cmp, issues) = verify_replacements_with_resolver(
            &inv,
            &cfg,
            &obs,
            &[(sid, &[])],
            |_, _| Ok(native.clone()),
        );
        assert!(issues.is_empty(), "unexpected issues: {issues:?}");
        assert_eq!(abi.status, GateStatus::Pass);
        assert_eq!(abi.counts, Counts6 { expected: 1, executed: 1, compared: 1, refused: 0, faulted: 0, skipped: 0 });
        assert!(abi.known_exclusions.is_empty());
        assert_eq!(cmp.status, GateStatus::Pass);
        assert_eq!(cmp.counts, Counts6 { expected: 2, executed: 0, compared: 0, refused: 0, faulted: 0, skipped: 2 });
        let want_excl = vec![
            repl_cmp_key(PRIMARY_VARIANT, rt_hash, HwStage::Cs, 32),
            repl_cmp_key(PRIMARY_VARIANT, rt_hash, HwStage::Cs, 64),
        ];
        assert_eq!(cmp.known_exclusions, want_excl);
        assert_eq!(cmp.skipped_keys, want_excl);
    }

    #[test]
    fn standalone_rt_abi_rejects_group_base_collision_missing_sampler_spilled_and_other_root() {
        let dir = temp_dir("rt-fail");
        let rt_hash = 0x002e_93a6_cc2a_a355u64;
        let spv = words_to_bytes(&minimal_dxc_compute_spv(true, false, false, None));
        std::fs::write(dir.join(format!("{rt_hash:016x}.compute.spv")), &spv).unwrap();
        std::fs::write(dir.join(format!("{rt_hash:016x}.compute.views")), "0 1 24\n").unwrap();
        std::fs::write(
            dir.join(format!("{rt_hash:016x}.compute.interface")),
            "standalone\nuser 4 group-base\nstrides\n",
        )
        .unwrap();

        let cfg = base_config(
            vec![PinnedReplacement {
                title_be: rt_hash,
                stage: HwStage::Cs,
                expect_views: true,
                expect_interface: true,
                is_rt_refusal: true,
            }],
            true,
        );
        let inv = load_inventory(&dir, None, &cfg).expect("load");
        let _ = std::fs::remove_dir_all(&dir);
        let sid = ShaderId { title_be: rt_hash, digest_le: 0x1111_2222_3333_4444 };

        let collision_native = clean_cs_native(
            vec![root_param(4, 1, RootType::Table, 0)],
            Vec::new(),
            8,
        );
        let (abi_col, _, issues_col) = verify_replacements_with_resolver(
            &inv,
            &cfg,
            &[],
            &[(sid, &[])],
            |_, _| Ok(collision_native.clone()),
        );
        assert_eq!(abi_col.status, GateStatus::Fail);
        assert!(issues_col.iter().any(|i| i.code == "replacement_user_data_unbound"));

        let no_collision_native = clean_cs_native(
            vec![root_param(0, 1, RootType::Table, 0)],
            Vec::new(),
            8,
        );
        let (abi_samp, _, issues_samp) = verify_replacements_with_resolver(
            &inv,
            &cfg,
            &[],
            &[(sid, &[])],
            |_, _| Ok(no_collision_native.clone()),
        );
        assert_eq!(abi_samp.status, GateStatus::Fail);
        assert!(issues_samp.iter().any(|i| i.code == "replacement_missing_static_sampler"));

        let spilled_native = clean_cs_native(
            vec![root_param(16, 1, RootType::Table, 0)],
            Vec::new(),
            2,
        );
        assert!(spilled_native.is_spilled());
        let (abi_spill, _, issues_spill) = verify_replacements_with_resolver(
            &inv,
            &cfg,
            &[],
            &[(sid, &[])],
            |_, _| Ok(spilled_native.clone()),
        );
        assert_eq!(abi_spill.status, GateStatus::Fail);
        assert!(issues_spill.iter().any(|i| i.code == "standalone_spilled_user_data"));

        let other_native = clean_cs_native(
            vec![root_param(0, 1, RootType::Other(99), 0)],
            Vec::new(),
            8,
        );
        let (abi_other, _, issues_other) = verify_replacements_with_resolver(
            &inv,
            &cfg,
            &[],
            &[(sid, &[])],
            |_, _| Ok(other_native.clone()),
        );
        assert_eq!(abi_other.status, GateStatus::Fail);
        assert!(issues_other.iter().any(|i| i.code == "standalone_unsupported_root_type"));
    }

    /// The engine binds every replacement by the interface its file and the layout make: a host word the module reads and the file does not name leaves the program without one, whatever its form for records says.
    #[test]
    fn a_host_word_taken_out_of_a_real_interface_is_found() {
        let text = include_str!("../../../shaders/replace/02737aba304c298a.compute.interface");
        let native = clean_cs_native(vec![root_param(4, 1, RootType::Table, 0), root_param(5, 1, RootType::Table, 1)], Vec::new(), 8);
        let whole = parse_interface(text).expect("the file");
        assert!(!whole.is_standalone() && whole.user.len() > 1);
        let abi = CheckedReplacementAbi {
            view_map: None,
            required_static_samplers: Vec::new(),
            bda_req: BdaRequirements::default(),
            user_reads: [4, 5].into_iter().chain(whole.user.iter().map(|word| word.index)).collect(),
        };
        let told = |iface: &Interface| {
            let mut codes = Vec::new();
            assert!(check_host_interface(&abi, &[], iface, &native, |code, _| codes.push(code)));
            codes
        };
        assert!(told(&whole).is_empty());
        for at in 0..whole.user.len() {
            let mut less = whole.clone();
            less.user.remove(at);
            assert_eq!(told(&less), ["replacement_user_data_unbound"], "without word {at}");
        }
    }

    #[test]
    fn translated_replacement_comparison_passes_and_catches_view_and_formatless_violations() {
        let dir = temp_dir("translated-cmp");
        let h = 0x0273_7aba_304c_298au64;
        let spv = words_to_bytes(&minimal_dxc_compute_spv(true, true, false, Some(3)));
        std::fs::write(dir.join(format!("{h:016x}.compute.spv")), &spv).unwrap();
        std::fs::write(dir.join(format!("{h:016x}.compute.views")), "0 1 24\n").unwrap();
        std::fs::write(
            dir.join(format!("{h:016x}.compute.interface")),
            "sampler 0 00000092 00c00000 14500000 00000000\n",
        )
        .unwrap();

        write_records(&dir, h, &push_module(&[5]), "root 1 Table 1 4\nword 1 3 Slot 0 5\n");
        let cfg = base_config(
            vec![PinnedReplacement {
                title_be: h,
                stage: HwStage::Cs,
                expect_views: true,
                expect_interface: true,
                is_rt_refusal: false,
            }],
            true,
        );
        let mut inv = load_inventory(&dir, None, &cfg).expect("load");
        as_proven(&mut inv);
        let _ = std::fs::remove_dir_all(&dir);
        assert!(inv.issues.is_empty(), "load issues: {:?}", inv.issues);

        let sid = ShaderId { title_be: h, digest_le: 0x2222_3333_4444_5555 };
        let native = clean_cs_native(vec![root_param(0, 1, RootType::Table, 1)], Vec::new(), 4);
        let make_obs = |native_numeric: NumericClass| {
            let mut vm = ViewMap::default();
            vm.image_views_by_binding.insert(
                BIND_SAMPLED_IMAGE,
                BTreeSet::from([ViewTuple {
                    dim: dim::DIM_2D,
                    depth: 0,
                    arrayed: false,
                    multisampled: false,
                    sampled_role: 1,
                    numeric_class: native_numeric,
                    width: 32,
                    format: img_fmt::UNKNOWN,
                }]),
            );
            let form = SpirvForm {
                base: FormBase::Plain,
                local: LocalWaves::Off,
                lane_pairs: false,
                wave_wide: false,
                console_branches: false,
                stall_guard_off: false,
            };
            let facts = ModuleFacts {
                compiler: vesuvite_shader::CompilerProvenance::V2,
                stage: HwStage::Cs,
                word_count: 100,
                dead_latches: 0,
                counts: Counts::default(),
                form,
                workgroup_size: Some([64, 1, 1]),
                required_subgroup_size: None,
                mesh_info: None,
                static_sampler_count: 0,
                half_views: Vec::new(),
                push_plan: None,
                view_map: vm,
                distinct_table_cross_type_pairs: 0,
            };
            vec![
                Observation {
                    key: ModuleKey { id: sid, wave: 32 },
                    stage: Some(HwStage::Cs),
                    outcome: Outcome::Emitted(Box::new(facts.clone())),
                    descriptor_issues: Vec::new(),
                    feature_issues: Vec::new(),
                },
                Observation {
                    key: ModuleKey { id: sid, wave: 64 },
                    stage: Some(HwStage::Cs),
                    outcome: Outcome::Emitted(Box::new(facts)),
                    descriptor_issues: Vec::new(),
                    feature_issues: Vec::new(),
                },
            ]
        };

        let obs_ok = make_obs(NumericClass::Float);
        let (abi_ok, cmp_ok, issues_ok) = verify_replacements_with_resolver(
            &inv,
            &cfg,
            &obs_ok,
            &[(sid, &[])],
            |_, _| Ok(native.clone()),
        );
        assert!(issues_ok.is_empty(), "expected clean pass, got: {issues_ok:?}");
        assert_eq!(abi_ok.status, GateStatus::Pass);
        assert_eq!(cmp_ok.status, GateStatus::Pass);
        assert_eq!(cmp_ok.counts.compared, 2);
        assert!(cmp_ok.known_exclusions.is_empty());

        let obs_bad_view = make_obs(NumericClass::Uint);
        let (_, cmp_bad, issues_bad) = verify_replacements_with_resolver(
            &inv,
            &cfg,
            &obs_bad_view,
            &[(sid, &[])],
            |_, _| Ok(native.clone()),
        );
        assert_eq!(cmp_bad.status, GateStatus::Fail);
        assert!(issues_bad.iter().any(|i| i.code == "replacement_view_incompatible"));

        let cfg_no_formatless = base_config(cfg.replacements.pinned_active.clone(), false);
        let (abi_nf, _, issues_nf) = verify_replacements_with_resolver(
            &inv,
            &cfg_no_formatless,
            &obs_ok,
            &[(sid, &[])],
            |_, _| Ok(native.clone()),
        );
        assert_eq!(abi_nf.status, GateStatus::Fail);
        assert!(issues_nf.iter().any(|i| i.code == "replacement_formatless_read_unsupported"));

        let (_, cmp_unavail, issues_unavail) = verify_replacements_with_resolver(
            &inv,
            &cfg,
            &[],
            &[(sid, &[])],
            |_, _| Ok(native.clone()),
        );
        assert_eq!(cmp_unavail.status, GateStatus::Fail);
        assert_eq!(cmp_unavail.counts.skipped, 2);
        assert!(cmp_unavail.known_exclusions.is_empty());
        assert_eq!(cmp_unavail.skipped_keys.len(), 2);
        assert!(issues_unavail.iter().any(|i| i.code == "replacement_native_unavailable"));
        let _ = BIND_STORAGE_IMAGE;
    }

    #[test]
    fn load_inventory_reports_missing_primary_wrong_stage_and_malformed_files() {
        let dir = temp_dir("malformed");
        let h_missing = 0x1234_5678_9abc_def0u64;
        let h_bad = 0x0273_7aba_304c_298au64;
        let spv = words_to_bytes(&minimal_dxc_compute_spv(false, false, false, None));
        std::fs::write(dir.join(format!("{h_missing:016x}.pixel.spv")), &spv).unwrap();
        std::fs::write(dir.join(format!("{h_bad:016x}.compute.spv")), &spv).unwrap();
        std::fs::write(dir.join(format!("{h_bad:016x}.compute.views")), "99 1 24\n").unwrap();
        std::fs::write(dir.join(format!("{h_bad:016x}.compute.interface")), "bogus line\n").unwrap();

        let cfg = base_config(
            vec![
                PinnedReplacement {
                    title_be: h_missing,
                    stage: HwStage::Cs,
                    expect_views: false,
                    expect_interface: false,
                    is_rt_refusal: false,
                },
                PinnedReplacement {
                    title_be: h_bad,
                    stage: HwStage::Cs,
                    expect_views: true,
                    expect_interface: true,
                    is_rt_refusal: false,
                },
            ],
            true,
        );
        let inv = load_inventory(&dir, None, &cfg).expect("load");
        let _ = std::fs::remove_dir_all(&dir);
        assert!(inv.issues.iter().any(|i| i.code == "wrong_replacement_stage"));
        assert!(inv.issues.iter().any(|i| i.code == "missing_primary_replacement"));
        assert!(inv.issues.iter().any(|i| i.code == "malformed_views_sidecar"));
        assert!(inv.issues.iter().any(|i| i.code == "malformed_interface_sidecar"));
    }

    #[test]
    fn rt_refusal_wide_variant_is_verified_in_abi_and_excluded_in_vs_native() {
        let dir = temp_dir("rt-wide");
        let rt_hash = 0x002e_93a6_cc2a_a355u64;
        let spv = words_to_bytes(&minimal_dxc_compute_spv(true, false, true, None));
        std::fs::write(dir.join(format!("{rt_hash:016x}.compute.spv")), &spv).unwrap();
        std::fs::write(dir.join(format!("{rt_hash:016x}.compute.views")), "0 1 24 positions\n").unwrap();
        std::fs::write(
            dir.join(format!("{rt_hash:016x}.compute.interface")),
            "standalone\nuser 7 group-base\nstrides\nsampler 0 00000000 00c00000 18500000 00000000\n",
        )
        .unwrap();
        let wide_dir = dir.join(WIDE_VARIANT_NAME);
        std::fs::create_dir_all(&wide_dir).unwrap();
        std::fs::write(wide_dir.join(format!("{rt_hash:016x}.compute.spv")), &spv).unwrap();

        write_records(&dir, rt_hash, &push_module(&[5]), "root 1 Table 1 4\nword 1 3 Slot 0 5\n");
        let cfg = base_config(
            vec![PinnedReplacement {
                title_be: rt_hash,
                stage: HwStage::Cs,
                expect_views: true,
                expect_interface: true,
                is_rt_refusal: true,
            }],
            true,
        );
        let mut inv = load_inventory(&dir, None, &cfg).expect("load");
        as_proven(&mut inv);
        let _ = std::fs::remove_dir_all(&dir);
        assert!(inv.issues.is_empty(), "issues: {:?}", inv.issues);
        assert_eq!(inv.artifacts.len(), 2);

        let sid = ShaderId { title_be: rt_hash, digest_le: 0xaaaa_1111_bbbb_2222 };
        let native = clean_cs_native(
            vec![root_param(4, 1, RootType::Table, 1)],
            Vec::new(),
            8,
        );
        let host = build_standalone(inv.artifacts[0].interface.as_ref().unwrap(), &native).unwrap();
        let with = with_views(&host, &inv.artifacts[0].views);
        assert!(with.root_uavs.contains(&SLOT_INSTANCES));
        assert!(with.root_uavs.contains(&SLOT_POOL));
        assert!(with.root_uavs.contains(&SLOT_RT_COUNTS));

        let (abi, cmp, issues) = verify_replacements_with_resolver(
            &inv,
            &cfg,
            &[],
            &[(sid, &[])],
            |_, _| Ok(native.clone()),
        );
        assert!(issues.is_empty(), "issues: {issues:?}");
        assert_eq!(abi.status, GateStatus::Pass);
        assert_eq!(abi.counts.compared, 2);
        assert!(abi.known_exclusions.is_empty());
        assert_eq!(cmp.status, GateStatus::Pass);
        assert_eq!(cmp.counts.skipped, 4);
        assert_eq!(cmp.counts.compared, 0);
        assert_eq!(cmp.known_exclusions.len(), 4);
        assert_eq!(cmp.skipped_keys, cmp.known_exclusions);
    }

    #[test]
    fn repo_replace_sidecars_and_active_hlsl_count_parse_cleanly() {
        let src_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../shaders/replace");
        let entries = read_dir_sorted(&src_dir).expect("read shaders/replace");
        let mut active_hlsl = 0usize;
        let mut retired_hlsl = 0usize;
        let mut views_count = 0usize;
        let mut iface_count = 0usize;
        let mut standalone_count = 0usize;
        for path in entries {
            if !path.is_file() {
                continue;
            }
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
            if name.ends_with(".hlsl") {
                if check_retired_name(name).is_some() {
                    retired_hlsl += 1;
                } else {
                    assert!(
                        parse_replacement_filename(name, ".hlsl").is_some(),
                        "bad active hlsl name {name}"
                    );
                    active_hlsl += 1;
                }
            } else if name.ends_with(".views") {
                let text = std::fs::read_to_string(&path).expect("read .views");
                parse_views_text(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
                views_count += 1;
            } else if name.ends_with(".interface") {
                let iface = read_interface(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
                standalone_count += usize::from(iface.is_standalone());
                iface_count += 1;
            }
        }
        assert_eq!(retired_hlsl, 15);
        assert_eq!(active_hlsl, 71);
        assert_eq!(views_count, 64);
        assert_eq!(iface_count, 73);
        assert_eq!(standalone_count, 5);
    }

    #[test]
    fn interface_binding_keeps_console_words_replaces_host_words_and_fails_closed_on_unbound_reads() {
        let console = |index, root, dword| UserData { index, slot: 0, root, dword };
        let translated = [
            console(0, RootType::Constants, 0),
            console(4, RootType::Table, 0),
            console(7, RootType::Other(USER_GROUP_BASE), 0),
        ];
        let iface = parse_interface("user 9 memory-base\nuser 10 group-base\n").unwrap();
        assert!(!iface.is_standalone());
        let bound = bind_user_data(&translated, Some(&iface), &BTreeSet::from([0, 4, 9, 10])).unwrap();
        assert_eq!(bound.iter().map(|u| u.index).collect::<Vec<_>>(), [0, 4, 9, 10]);
        let err = bind_user_data(&translated, Some(&iface), &BTreeSet::from([7])).unwrap_err();
        assert!(err.contains("[7]"), "{err}");
        let err = bind_user_data(&translated, None, &BTreeSet::from([9])).unwrap_err();
        assert!(err.contains("[9]"), "{err}");
        let clash = parse_interface("user 4 group-base\n").unwrap();
        assert!(bind_user_data(&translated, Some(&clash), &BTreeSet::new()).is_err());
    }

    #[test]
    fn interface_grammar_marks_standalone_and_refuses_the_old_grammar_gaps() {
        let iface = parse_interface("standalone\nuser 3 view-address 1 8\nuser 4 view-address-hi 1 8\nstrides\n").unwrap();
        assert!(iface.is_standalone() && iface.strides && iface.user.len() == 2);
        assert!(!parse_interface("sampler 0 0 0 0 0\n").unwrap().is_standalone());
        assert!(parse_interface("strides\n").is_err());
        assert!(parse_interface("user 1 group-base\nuser 1 memory-base\n").is_err());
    }

    #[test]
    #[ignore = "exercises local compiled replacement dir outside repo"]
    fn local_compiled_replacements_reflect_all_active_and_reject_ten_retired() {
        let spv_dir = Path::new("/opt/vesuvite-lab/target/shader-replace-spv");
        let src_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../shaders/replace");
        if !spv_dir.is_dir() {
            return;
        }
        let entries = read_dir_sorted(&src_dir).expect("read shaders/replace");
        let mut views_set = HashSet::new();
        let mut iface_set = HashSet::new();
        let mut pinned = Vec::new();
        for p in &entries {
            let name = p.file_name().and_then(|n| n.to_str()).unwrap_or_default();
            if let Some((h, st, _, _)) = parse_replacement_filename(name, ".views") {
                views_set.insert((h, st));
            } else if let Some((h, st, _, _)) = parse_replacement_filename(name, ".interface") {
                iface_set.insert((h, st));
            }
        }
        for p in &entries {
            let name = p.file_name().and_then(|n| n.to_str()).unwrap_or_default();
            if name.ends_with(".hlsl")
                && check_retired_name(name).is_none()
                && let Some((h, st, _, _)) = parse_replacement_filename(name, ".hlsl")
            {
                pinned.push(PinnedReplacement {
                    title_be: h,
                    stage: st,
                    expect_views: views_set.contains(&(h, st)),
                    expect_interface: iface_set.contains(&(h, st)),
                    is_rt_refusal: false,
                });
            }
        }
        let cfg = base_config(pinned, true);
        let inv = load_inventory(spv_dir, Some(&src_dir), &cfg).expect("load");
        let retired: Vec<&Issue> = inv.issues.iter().filter(|i| i.code == "retired_replacement").collect();
        let other: Vec<&Issue> = inv.issues.iter().filter(|i| i.code != "retired_replacement").collect();
        assert_eq!(retired.len(), 10, "expected 10 retired binaries, got {retired:?}");
        assert!(other.is_empty(), "unexpected inventory issues: {other:?}");
        assert_eq!(inv.artifacts.len(), 76);
        for art in &inv.artifacts {
            let idx = ModuleIndex::build(&art.remapped_words)
                .unwrap_or_else(|e| panic!("{}: {e}", art.path.display()));
            reflect_view_map(&idx, art.stage)
                .unwrap_or_else(|e| panic!("{}: reflect failed: {e:?}", art.path.display()));
            let bda = scan_bda_requirements(&idx, art.stage);
            assert!(
                bda.unresolved.is_empty(),
                "{}: unresolved BDA pointers: {:?}",
                art.path.display(),
                bda.unresolved
            );
            if vesuvite_shader::spirv_val::is_available_for("vulkan1.3") {
                let _val_guard = crate::run::PARITY_EXEC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
                vesuvite_shader::spirv_val::validate_words(&art.remapped_words, "vulkan1.3")
                    .unwrap_or_else(|e| panic!("{}: spirv-val failed: {e}", art.path.display()));
            }
        }
        let corpus_path = crate::run::default_corpus();
        if !corpus_path.is_file() {
            return;
        }
        let data = std::fs::read(corpus_path).expect("read corpus");
        assert_eq!(&data[0..8], b"VICPSHD1");
        let rt_hashes: [u64; 4] = [
            0x002e_93a6_cc2a_a355,
            0x0e64_f14f_ae06_0d04,
            0x96cc_b14e_f981_fd85,
            0xdbdb_f362_9872_7135,
        ];
        let sample_translated: [u64; 2] = [
            0x0273_7aba_304c_298a,
            0xe4a9_f58e_3acf_cf7b,
        ];
        let want: HashSet<u64> = rt_hashes.into_iter().chain(sample_translated).collect();
        let mut records: Vec<(ShaderId, &[u8])> = Vec::new();
        let mut off = 8usize;
        while off < data.len() {
            let len = u32::from_le_bytes(data[off..off + 4].try_into().unwrap()) as usize;
            off += 4;
            let rec = &data[off..off + len];
            off += len;
            let id = ShaderId::from_container_bytes(rec).expect("id");
            if want.contains(&id.title_be) {
                records.push((id, rec));
            }
        }
        assert_eq!(records.len(), want.len());
        let mut selected_arts = Vec::new();
        let mut selected_pinned = Vec::new();
        for art in inv.artifacts {
            if want.contains(&art.title_be) {
                selected_pinned.push(PinnedReplacement {
                    title_be: art.title_be,
                    stage: art.stage,
                    expect_views: !art.views.is_empty(),
                    expect_interface: art.interface.is_some(),
                    is_rt_refusal: rt_hashes.contains(&art.title_be),
                });
                selected_arts.push(art);
            }
        }
        let sub_cfg = base_config(selected_pinned, true);
        let sub_inv = ReplacementInventory { artifacts: selected_arts, issues: Vec::new() };
        let mut observations = Vec::new();
        for &(id, rec) in &records {
            for &wave in &[32u32, 64u32] {
                let profile = sub_cfg.profile_for_wave(wave).unwrap();
                if rt_hashes.contains(&id.title_be) {
                    observations.push(Observation {
                        key: ModuleKey { id, wave },
                        stage: Some(HwStage::Cs),
                        outcome: Outcome::Refused(RefusalInfo {
                            profile_id: profile.id.clone(),
                            variant: "Unsupported".into(),
                            reason: "rt".into(),
                            offset: 0,
                        }),
                        descriptor_issues: Vec::new(),
                        feature_issues: Vec::new(),
                    });
                    continue;
                }
                let opts = vesuvite_shader::emit_spirv::SpirvOptions {
                    compiler: vesuvite_shader::CompilerProvenance::V2,
                    host_wave: Some(if wave == 32 { vesuvite_shader::v2::ir::Width::W32 } else { vesuvite_shader::v2::ir::Width::W64 }),
                    ..profile.spirv_options()
                };
                let tr = vesuvite_shader::translate_selected(rec, &opts)
                    .unwrap_or_else(|e| panic!("translate {:016x} w{wave}: {e:?}", id.title_be))
                    .translated;
                let idx = ModuleIndex::build(&tr.shader.spirv).expect("index translated");
                let bm = crate::parity::BorrowedModule {
                    key: ModuleKey { id, wave },
                    stage: tr.shader.stage,
                    profile,
                    options: &opts,
                    shader: &tr.shader,
                    index: &idx,
                    is_replacement: false,
                };
                let desc_res = crate::descriptor::inspect_module(&bm);
                let facts = ModuleFacts {
                    compiler: vesuvite_shader::CompilerProvenance::V2,
                    stage: tr.shader.stage,
                    word_count: tr.shader.spirv.len() as u32,
                    dead_latches: 0,
                    counts: Counts::default(),
                    form: tr.form,
                    workgroup_size: tr.shader.workgroup_size,
                    required_subgroup_size: tr.shader.required_subgroup_size,
                    mesh_info: tr.shader.mesh_info,
                    static_sampler_count: tr.shader.static_samplers.len(),
                    half_views: tr.shader.half_views.clone(),
                    push_plan: tr.shader.push_plan.clone(),
                    view_map: desc_res.view_map,
                    distinct_table_cross_type_pairs: desc_res.distinct_table_cross_type_pairs,
                };
                observations.push(Observation {
                    key: ModuleKey { id, wave },
                    stage: Some(tr.shader.stage),
                    outcome: Outcome::Emitted(Box::new(facts)),
                    descriptor_issues: Vec::new(),
                    feature_issues: Vec::new(),
                });
            }
        }
        let (abi, cmp, issues) = verify_replacements(&sub_inv, &sub_cfg, &observations, &records);
        assert_eq!(abi.status, GateStatus::Pass, "real ABI issues: {issues:?}");
        assert_eq!(abi.counts.compared, 6);
        assert_eq!(cmp.counts.compared, 4);
        assert_eq!(cmp.counts.skipped, 8);
        assert_eq!(cmp.known_exclusions.len(), 8);
        assert_eq!(cmp.skipped_keys, cmp.known_exclusions);
        for issue in &issues {
            assert_eq!(
                issue.code, "replacement_view_incompatible",
                "only known Float-vs-Uint Buffer<float4> view mismatches expected, got: {issue:?}"
            );
        }
    }

    #[test]
    fn bda_copy_object_pointer_detects_missing_root_srv_and_unresolved_bda_fails_closed() {
        let mut ep = vec![exec_model::GL_COMPUTE, 10];
        ep.extend(encode_str("main"));
        ep.push(20);
        let build_psb_module = |use_unknown_ptr: bool| {
            let mut insts = vec![
                inst(op::CAPABILITY, &[cap::SHADER]),
                inst(op::CAPABILITY, &[cap::INT64]),
                inst(op::CAPABILITY, &[cap::PHYSICAL_STORAGE_BUFFER_ADDRESSES]),
                inst(op::EXTENSION, &encode_str("SPV_KHR_physical_storage_buffer")),
                inst(op::MEMORY_MODEL, &[vesuvite_shader::emit_spirv::types::ADDR_MODEL_PHYSICAL_STORAGE_BUFFER_64, 1]),
                inst(op::ENTRY_POINT, &ep),
                inst(op::EXECUTION_MODE, &[10, exec_mode::LOCAL_SIZE, 64, 1, 1]),
                inst(op::DECORATE, &[15, dec::BLOCK]),
                inst(op::MEMBER_DECORATE, &[15, 0, dec::OFFSET, 0]),
                inst(op::MEMBER_DECORATE, &[15, 1, dec::OFFSET, 8]),
                inst(op::TYPE_VOID, &[1]),
                inst(op::TYPE_FUNCTION, &[2, 1]),
                inst(op::TYPE_INT, &[3, 64, 0]),
                inst(op::TYPE_INT, &[4, 32, 0]),
                inst(op::TYPE_STRUCT, &[15, 3, 3]),
                inst(op::TYPE_POINTER, &[16, storage::PUSH_CONSTANT, 15]),
                inst(op::TYPE_POINTER, &[17, storage::PUSH_CONSTANT, 3]),
                inst(op::TYPE_POINTER, &[18, storage::PHYSICAL_STORAGE_BUFFER, 3]),
                inst(op::CONSTANT, &[4, 21, 0]),
                inst(op::CONSTANT, &[3, 22, 0x1000, 0]),
                inst(op::VARIABLE, &[16, 20, storage::PUSH_CONSTANT]),
                inst(op::FUNCTION, &[1, 10, 0, 2]),
                inst(op::LABEL, &[30]),
            ];
            if use_unknown_ptr {
                insts.extend([
                    inst(op::CONVERT_U_TO_PTR, &[18, 31, 22]),
                    inst(op::COPY_OBJECT, &[18, 32, 31]),
                    inst(op::LOAD, &[3, 33, 32, vesuvite_shader::emit_spirv::types::mem_op::ALIGNED, 8]),
                ]);
            } else {
                insts.extend([
                    inst(op::ACCESS_CHAIN, &[17, 31, 20, 21]),
                    inst(op::LOAD, &[3, 32, 31]),
                    inst(op::CONVERT_U_TO_PTR, &[18, 33, 32]),
                    inst(op::COPY_OBJECT, &[18, 34, 33]),
                    inst(op::LOAD, &[3, 35, 34, vesuvite_shader::emit_spirv::types::mem_op::ALIGNED, 8]),
                ]);
            }
            insts.extend([inst(op::RETURN, &[]), inst(op::FUNCTION_END, &[])]);
            let mut words = vec![MAGIC, MAX_VERSION, 0, 64, 0];
            for i in insts {
                words.extend_from_slice(&i);
            }
            words
        };

        let h = 0x0273_7aba_304c_298au64;
        let sid = ShaderId { title_be: h, digest_le: 0x3333_4444_5555_6666 };
        let native = clean_cs_native(Vec::new(), Vec::new(), 4);
        let copy_words = build_psb_module(false);
        let inv_copy = ReplacementInventory {
            artifacts: vec![ReplacementArtifact {
                variant: PRIMARY_VARIANT.into(),
                title_be: h,
                stage: HwStage::Cs,
                path: PathBuf::from("copy_bda.spv"),
                raw_words: copy_words.clone(),
                remapped_words: copy_words,
                heap: false,
                views: Vec::new(),
                interface: Some(standalone_iface()),
                required_static_samplers: Vec::new(),
                view_map: None,
                records: Vec::new(),
            }],
            issues: Vec::new(),
        };

        let cfg_rt = base_config(
            vec![PinnedReplacement {
                title_be: h,
                stage: HwStage::Cs,
                expect_views: false,
                expect_interface: true,
                is_rt_refusal: true,
            }],
            true,
        );
        let (abi_rt, _, issues_rt) = verify_replacements_with_resolver(
            &inv_copy,
            &cfg_rt,
            &[],
            &[(sid, &[])],
            |_, _| Ok(native.clone()),
        );
        assert_eq!(abi_rt.status, GateStatus::Fail);
        assert!(
            issues_rt.iter().any(|i| i.code == "replacement_missing_root_srv"),
            "OpCopyObject on BDA pointer must still detect missing SLOT_TABLES SRV on standalone path: {issues_rt:?}"
        );
        assert!(!issues_rt.iter().any(|i| i.code == "unresolved_bda_pointer"));

        let unres_words = build_psb_module(true);
        let inv_unres = ReplacementInventory {
            artifacts: vec![ReplacementArtifact {
                variant: PRIMARY_VARIANT.into(),
                title_be: h,
                stage: HwStage::Cs,
                path: PathBuf::from("unresolved_bda.spv"),
                raw_words: unres_words.clone(),
                remapped_words: unres_words,
                heap: false,
                views: Vec::new(),
                interface: Some(standalone_iface()),
                required_static_samplers: Vec::new(),
                view_map: None,
                records: Vec::new(),
            }],
            issues: Vec::new(),
        };
        let (abi_unres, _, issues_unres) = verify_replacements_with_resolver(
            &inv_unres,
            &cfg_rt,
            &[],
            &[(sid, &[])],
            |_, _| Ok(native.clone()),
        );
        assert_eq!(abi_unres.status, GateStatus::Fail);
        assert!(
            issues_unres.iter().any(|i| i.code == "unresolved_bda_pointer"),
            "unresolved PhysicalStorageBuffer pointer must fail closed: {issues_unres:?}"
        );
    }

    #[test]
    fn replacement_push_constant_strided_matrix_overflow_and_unhandled_type_fail_closed() {
        let mut ep = vec![exec_model::GL_COMPUTE, 10];
        ep.extend(encode_str("main"));
        ep.push(20);
        let make_pc_spv = |extra_insts: &[Vec<u32>]| {
            let mut insts = vec![
                inst(op::CAPABILITY, &[cap::SHADER]),
                inst(op::MEMORY_MODEL, &[0, 1]),
                inst(op::ENTRY_POINT, &ep),
                inst(op::EXECUTION_MODE, &[10, exec_mode::LOCAL_SIZE, 64, 1, 1]),
            ];
            insts.extend_from_slice(extra_insts);
            insts.extend([
                inst(op::FUNCTION, &[1, 10, 0, 2]),
                inst(op::LABEL, &[30]),
                inst(op::RETURN, &[]),
                inst(op::FUNCTION_END, &[]),
            ]);
            let mut words = vec![MAGIC, MAX_VERSION, 0, 64, 0];
            for i in insts {
                words.extend_from_slice(&i);
            }
            words
        };

        let mat_overflow = make_pc_spv(&[
            inst(op::DECORATE, &[15, dec::BLOCK]),
            inst(op::MEMBER_DECORATE, &[15, 0, dec::OFFSET, 0]),
            inst(op::MEMBER_DECORATE, &[15, 0, dec::ROW_MAJOR]),
            inst(op::MEMBER_DECORATE, &[15, 0, dec::MATRIX_STRIDE, 48]),
            inst(op::TYPE_VOID, &[1]),
            inst(op::TYPE_FUNCTION, &[2, 1]),
            inst(op::TYPE_FLOAT, &[3, 32]),
            inst(op::TYPE_VECTOR, &[4, 3, 4]),
            inst(op::TYPE_MATRIX, &[5, 4, 3]),
            inst(op::TYPE_STRUCT, &[15, 5]),
            inst(op::TYPE_POINTER, &[16, storage::PUSH_CONSTANT, 15]),
            inst(op::VARIABLE, &[16, 20, storage::PUSH_CONSTANT]),
        ]);

        let unhandled_pc = make_pc_spv(&[
            inst(op::DECORATE, &[15, dec::BLOCK]),
            inst(op::MEMBER_DECORATE, &[15, 0, dec::OFFSET, 0]),
            inst(op::TYPE_VOID, &[1]),
            inst(op::TYPE_FUNCTION, &[2, 1]),
            inst(op::TYPE_BOOL, &[3]),
            inst(op::TYPE_STRUCT, &[15, 3]),
            inst(op::TYPE_POINTER, &[16, storage::PUSH_CONSTANT, 15]),
            inst(op::VARIABLE, &[16, 20, storage::PUSH_CONSTANT]),
        ]);

        let h = 0x0273_7aba_304c_298au64;
        let sid = ShaderId { title_be: h, digest_le: 0x7777_8888_9999_aaaa };
        let native = clean_cs_native(Vec::new(), Vec::new(), 4);
        let cfg = base_config(
            vec![PinnedReplacement {
                title_be: h,
                stage: HwStage::Cs,
                expect_views: false,
                expect_interface: true,
                is_rt_refusal: true,
            }],
            true,
        );

        let inv_mat = ReplacementInventory {
            artifacts: vec![ReplacementArtifact {
                variant: PRIMARY_VARIANT.into(),
                title_be: h,
                stage: HwStage::Cs,
                path: PathBuf::from("strided_mat.spv"),
                raw_words: mat_overflow.clone(),
                remapped_words: mat_overflow,
                heap: false,
                views: Vec::new(),
                interface: Some(standalone_iface()),
                required_static_samplers: Vec::new(),
                view_map: None,
                records: Vec::new(),
            }],
            issues: Vec::new(),
        };
        let (abi_mat, _, issues_mat) = verify_replacements_with_resolver(
            &inv_mat,
            &cfg,
            &[],
            &[(sid, &[])],
            |_, _| Ok(native.clone()),
        );
        assert_eq!(abi_mat.status, GateStatus::Fail);
        assert!(
            issues_mat.iter().any(|i| i.code == "replacement_push_constant_overflow"),
            "strided matrix exceeding 128 bytes must fail push constant check: {issues_mat:?}"
        );

        let inv_unh = ReplacementInventory {
            artifacts: vec![ReplacementArtifact {
                variant: PRIMARY_VARIANT.into(),
                title_be: h,
                stage: HwStage::Cs,
                path: PathBuf::from("unhandled_pc.spv"),
                raw_words: unhandled_pc.clone(),
                remapped_words: unhandled_pc,
                heap: false,
                views: Vec::new(),
                interface: Some(standalone_iface()),
                required_static_samplers: Vec::new(),
                view_map: None,
                records: Vec::new(),
            }],
            issues: Vec::new(),
        };
        let (abi_unh, _, issues_unh) = verify_replacements_with_resolver(
            &inv_unh,
            &cfg,
            &[],
            &[(sid, &[])],
            |_, _| Ok(native.clone()),
        );
        assert_eq!(abi_unh.status, GateStatus::Fail);
        assert!(
            issues_unh.iter().any(|i| i.code == "push_constant_layout_error"),
            "unhandled type inside push constant block must fail closed: {issues_unh:?}"
        );
    }

    #[test]
    fn replacement_validator_enforces_vulkan13_audits_fallbacks_and_records_metrics() {
        let mut violations = 0u64;
        let mut issues = Vec::new();
        audit_replacement_validator(3, 3, 0, 0, &mut violations, &mut issues);
        assert_eq!(violations, 0);
        assert!(issues.is_empty());

        audit_replacement_validator(3, 2, 1, 0, &mut violations, &mut issues);
        assert_eq!(violations, 1);
        assert!(issues.iter().any(|i| i.code == "replacement_validator_fallback"));

        let mut v2 = 0u64;
        let mut i2 = Vec::new();
        audit_replacement_validator(2, 2, 0, 1, &mut v2, &mut i2);
        assert_eq!(v2, 1);
        assert!(i2.iter().any(|i| i.code == "replacement_validator_fallback"));

        let h = 0x0273_7aba_304c_298au64;
        let sid = ShaderId { title_be: h, digest_le: 0xbbbb_cccc_dddd_eeee };
        let spv = minimal_dxc_compute_spv(false, false, false, None);
        let inv = ReplacementInventory {
            artifacts: vec![ReplacementArtifact {
                variant: PRIMARY_VARIANT.into(),
                title_be: h,
                stage: HwStage::Cs,
                path: PathBuf::from("clean.spv"),
                raw_words: spv.clone(),
                remapped_words: spv,
                heap: false,
                views: Vec::new(),
                interface: Some(standalone_iface()),
                required_static_samplers: Vec::new(),
                view_map: None,
                records: Vec::new(),
            }],
            issues: Vec::new(),
        };
        let native = clean_cs_native(Vec::new(), Vec::new(), 4);
        let mut cfg_bad_env = base_config(
            vec![PinnedReplacement {
                title_be: h,
                stage: HwStage::Cs,
                expect_views: false,
                expect_interface: true,
                is_rt_refusal: true,
            }],
            true,
        );
        cfg_bad_env.profiles[0].target_spirv_env = "vulkan1.4".into();
        let (abi_bad, _, issues_bad) = verify_replacements_with_resolver(
            &inv,
            &cfg_bad_env,
            &[],
            &[(sid, &[])],
            |_, _| Ok(native.clone()),
        );
        if vesuvite_shader::spirv_val::is_available_for(REPLACEMENT_TARGET_ENV) {
            assert_eq!(abi_bad.status, GateStatus::Fail);
            assert!(
                issues_bad.iter().any(|i| i.code == "replacement_validator_target_env_mismatch"),
                "non-vulkan1.3 profile target_spirv_env must be rejected: {issues_bad:?}"
            );
            assert_eq!(abi_bad.metrics.get("validator_in_process"), Some(&serde_json::json!(1)));
            assert_eq!(abi_bad.metrics.get("validator_cli_fallback"), Some(&serde_json::json!(0)));
            assert_eq!(abi_bad.metrics.get("validator_failures"), Some(&serde_json::json!(0)));
        }

        let cfg_ok = base_config(cfg_bad_env.replacements.pinned_active.clone(), true);
        let (abi_ok, _, issues_ok) = verify_replacements_with_resolver(
            &inv,
            &cfg_ok,
            &[],
            &[(sid, &[])],
            |_, _| Ok(native.clone()),
        );
        assert_eq!(abi_ok.status, GateStatus::Pass, "issues: {issues_ok:?}");
        assert_eq!(abi_ok.metrics.get("validator_available"), Some(&serde_json::json!(true)));
        assert!(abi_ok.metrics.contains_key("validator_in_process"));
        assert!(abi_ok.metrics.contains_key("validator_cli_fallback"));
        assert!(abi_ok.metrics.contains_key("validator_failures"));

        let (abi_unavail, _, issues_unavail) = verify_replacements_with_resolver_and_validator(
            &inv,
            &cfg_ok,
            &[],
            &[(sid, &[])],
            false,
            |_, _| Ok(native.clone()),
        );
        assert_eq!(abi_unavail.status, GateStatus::Fail);
        assert_eq!(abi_unavail.metrics.get("validator_available"), Some(&serde_json::json!(false)));
        assert_eq!(abi_unavail.metrics.get("spirv_validated"), Some(&serde_json::json!(0)));
        assert!(
            issues_unavail.iter().any(|i| i.code == "replacement_validator_unavailable"),
            "unavailable validator must fail closed: {issues_unavail:?}"
        );
    }
}
